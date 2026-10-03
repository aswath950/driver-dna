"""Per-client rate limit and daily spend cap for the OpenAI-backed /ai routes.

Two independent guards, applied as a router-level dependency so they run
before any OpenAI call (and before an SSE stream starts), inside CORS, so a
429/503 still reaches browser code:

1. **Rate limit** — ``RATE_LIMIT_PER_MIN`` requests per client per minute,
   sliding window. Keyed on the client IP, never the session cookie:
   anonymous sessions are free to mint, so a cookie key is bypassed by simply
   not sending one. In memory and per process, so with N uvicorn workers a
   client can get up to N× the limit — fine for a single small deployment,
   and there is no shared store (Redis) to do better with.
2. **Spend cap** — ``AI_DAILY_BUDGET_USD`` over the last 24h of ``llm_audit``.
   A soft cap: calls in flight and the short cache below can overshoot it a
   little, but it bounds what a scripted client can spend.
"""

from __future__ import annotations

import ipaddress
import math
import time
from collections import deque
from decimal import Decimal

from fastapi import Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.deps import DB
from app.core.errors import BudgetExhaustedError, RateLimitedError

_WINDOW_S = 60.0
_MAX_KEYS = 10_000
_SPEND_CACHE_TTL_S = 10.0


def client_ip(request: Request) -> str:
    """Rate-limit key for the caller.

    Behind a proxy every request arrives from the proxy's address, so
    ``TRUSTED_PROXY_IP_HEADER`` names a header the proxy sets to the real
    client IP (Railway: ``X-Real-IP``). Only a single address is accepted: a
    comma-separated list (``X-Forwarded-For`` style) contains hops the client
    controls, so it falls back to the peer address instead. IPv6 is bucketed
    by /64, since one subscriber typically holds a whole /64.
    """
    raw = ""
    if settings.TRUSTED_PROXY_IP_HEADER:
        value = request.headers.get(settings.TRUSTED_PROXY_IP_HEADER, "").strip()
        if value and "," not in value:
            raw = value
    if not raw:
        raw = request.client.host if request.client else "unknown"
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return raw
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


class SlidingWindowLimiter:
    """Recent hit timestamps per key within a fixed window.

    ``hit`` contains no ``await``, so each check-and-record is atomic on the
    event loop without a lock.
    """

    def __init__(self, window_s: float = _WINDOW_S, max_keys: int = _MAX_KEYS) -> None:
        self._window = window_s
        self._max_keys = max_keys
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str, limit: int) -> float | None:
        """Record a hit for ``key``. Returns None when allowed, otherwise the
        seconds until the oldest hit leaves the window (nothing is recorded)."""
        now = time.monotonic()
        hits = self._hits.get(key)
        if hits is None:
            if len(self._hits) >= self._max_keys:
                self._prune(now)
            hits = self._hits[key] = deque()
        cutoff = now - self._window
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if len(hits) >= limit:
            return max(hits[0] + self._window - now, 0.0)
        hits.append(now)
        return None

    def _prune(self, now: float) -> None:
        cutoff = now - self._window
        for key in [k for k, hits in self._hits.items() if not hits or hits[-1] <= cutoff]:
            del self._hits[key]

    def reset(self) -> None:
        self._hits.clear()


class _SpendCache:
    """Last-24h spend, cached briefly so the cap costs one indexed query per
    few seconds per process rather than one per request."""

    _SQL = text(
        "SELECT COALESCE(SUM(cost_usd), 0) FROM llm_audit "
        "WHERE created_at > now() - interval '24 hours'"
    )

    def __init__(self) -> None:
        self._value: Decimal | None = None
        self._fetched_at = 0.0

    async def get(self, db: AsyncSession) -> Decimal:
        now = time.monotonic()
        if self._value is None or now - self._fetched_at > _SPEND_CACHE_TTL_S:
            self._value = Decimal((await db.execute(self._SQL)).scalar_one())
            self._fetched_at = now
        return self._value

    def reset(self) -> None:
        self._value = None
        self._fetched_at = 0.0


ai_limiter = SlidingWindowLimiter()
spend_cache = _SpendCache()


async def enforce_ai_limits(request: Request, db: DB) -> None:
    """Router dependency for /ai/*. Settings are read per call so they can be
    changed at runtime (and in tests); a value <= 0 disables that guard."""
    limit = settings.RATE_LIMIT_PER_MIN
    if limit > 0:
        retry_after = ai_limiter.hit(client_ip(request), limit)
        if retry_after is not None:
            seconds = max(1, math.ceil(retry_after))
            raise RateLimitedError(
                f"AI requests are limited to {limit} per minute; retry in {seconds}s.",
                headers={"Retry-After": str(seconds)},
            )

    budget = settings.AI_DAILY_BUDGET_USD
    if budget > 0 and await spend_cache.get(db) >= Decimal(str(budget)):
        raise BudgetExhaustedError(
            "The daily AI budget has been used up; AI features are paused until it resets.",
            headers={"Retry-After": "3600"},
        )
