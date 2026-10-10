"""Pipeline management endpoints — stats, hydrate (SSE), train (SSE), model metrics.

The read-only routes (stats, model-metrics, gp-schedule, telemetry-status) are
public. The job routes (hydrate, fetch-telemetry, train) spawn subprocesses
that write to the DB and call OpenF1, so they are POST-only, require the
X-Admin-Token header, run one at a time, and are disabled entirely (404) until
PIPELINE_ADMIN_TOKEN is configured.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import secrets
import signal
import sys
import tempfile
import weakref
from collections.abc import AsyncIterator
from pathlib import Path
from typing import IO, Any

import anyio
import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from app.core.config import settings
from app.core.deps import DB
from app.core.errors import ConflictError, ErrorEnvelope, UnauthorizedError
from app.db.models import LapTime, Session, SessionDriver, SessionType

router = APIRouter(prefix="/pipeline", tags=["pipeline"])

# backend/ directory — cwd for `python -m app.etl ...`
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
# project root — cwd for model training (one above backend/)
_PROJECT_ROOT = _BACKEND_DIR.parent


@router.get("/stats", summary="Dataset and training stats from the DB.")
async def pipeline_stats(db: DB) -> dict:
    dataset_rows = (
        await db.execute(select(func.count()).select_from(LapTime))
    ).scalar_one()

    drivers = (
        await db.execute(
            select(func.count(SessionDriver.driver_id.distinct())).select_from(SessionDriver)
        )
    ).scalar_one()

    laps = (
        await db.execute(
            select(func.count(LapTime.session_id.distinct())).select_from(LapTime)
        )
    ).scalar_one()

    last_updated_row = (
        await db.execute(
            select(func.max(Session.date_start)).join(LapTime, LapTime.session_id == Session.id)
        )
    ).scalar_one_or_none()

    last_updated = last_updated_row.isoformat() if last_updated_row else None

    return {
        "dataset_rows": dataset_rows,
        "drivers": drivers,
        "laps": laps,
        "last_updated": last_updated,
    }


# ---------------------------------------------------------------------------
# Job guard: admin token, single-job lock, subprocess lifecycle
# ---------------------------------------------------------------------------

_JOB_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorEnvelope, "description": "Missing or wrong X-Admin-Token header."},
    404: {
        "model": ErrorEnvelope,
        "description": "Pipeline jobs are disabled (PIPELINE_ADMIN_TOKEN is not set).",
    },
    409: {"model": ErrorEnvelope, "description": "Another pipeline job is already running."},
}

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_KEEPALIVE_S = 15.0   # comment frame while the job is quiet, so proxies keep the stream open
_TERM_GRACE_S = 5.0   # SIGTERM -> SIGKILL grace period
_READ_CHUNK = 64 * 1024
_MAX_LINE = 1024 * 1024  # flush a newline-less run of output past this size
_LINE_SPLIT = re.compile(rb"\r\n|\r|\n")  # fastf1/tqdm progress bars use bare \r


def require_pipeline_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Gate the job routes. Unconfigured -> 404, so they look like they don't
    exist; configured but wrong/missing header -> 401."""
    expected = settings.PIPELINE_ADMIN_TOKEN
    if not expected:
        raise HTTPException(status_code=404)
    # Compare bytes: compare_digest on str raises TypeError for non-ASCII input.
    if not x_admin_token or not secrets.compare_digest(
        x_admin_token.encode(), expected.encode()
    ):
        raise UnauthorizedError("missing or invalid X-Admin-Token header")


class _PipelineLock:
    """Exclusive non-blocking flock on a lock file: one job at a time across
    every uvicorn worker in the container (not across containers).

    Closing the file releases the lock. ``release()`` is idempotent, and the
    same close is registered as a finalizer, so a response whose generator
    never starts (client gone before the first chunk) still frees the lock
    when it is garbage-collected.
    """

    def __init__(self, fh: IO[bytes]) -> None:
        self._release = weakref.finalize(self, fh.close)

    @classmethod
    def try_acquire(cls, path: Path) -> _PipelineLock | None:
        fh = open(path, "a+b")  # noqa: SIM115 — lifetime is owned by the lock object
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            return None
        return cls(fh)

    def release(self) -> None:
        self._release()


def _lock_path() -> Path:
    if settings.PIPELINE_LOCK_PATH:
        return Path(settings.PIPELINE_LOCK_PATH)
    return Path(tempfile.gettempdir()) / "driver-dna-pipeline.lock"


async def _spawn(args: list[str], cwd: Path) -> asyncio.subprocess.Process:
    """Start the job in its own process group so cleanup can signal any
    children it spawns too. Separate function so tests can substitute it."""
    return await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=str(cwd),
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )


def _signal_group(proc: asyncio.subprocess.Process, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def _data(text: str) -> str:
    return f"data: {text}\n\n"


async def _stream_subprocess(
    args: list[str], cwd: Path, lock: _PipelineLock
) -> AsyncIterator[str]:
    """Stream the job's output as SSE ``data:`` lines, ending with
    ``[done] exit_code=N`` (-1 when the job could not start or timed out).

    The process group is always terminated in ``finally`` — including when the
    client disconnects. Starlette delivers a disconnect by cancelling this
    generator's scope; that cancellation is level-triggered, so every await in
    the cleanup is shielded or the kill would never run.
    """
    loop = asyncio.get_running_loop()
    proc: asyncio.subprocess.Process | None = None
    try:
        try:
            proc = await _spawn(args, cwd)
        except OSError as exc:
            yield _data(f"[error] could not start the job: {exc}")
            yield _data("[done] exit_code=-1")
            return
        assert proc.stdout is not None

        deadline = loop.time() + settings.PIPELINE_JOB_TIMEOUT_S
        pending = b""
        timed_out = False
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                timed_out = True
                break
            try:
                chunk = await asyncio.wait_for(
                    proc.stdout.read(_READ_CHUNK), timeout=min(_KEEPALIVE_S, remaining)
                )
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if not chunk:
                break
            *lines, pending = _LINE_SPLIT.split(pending + chunk)
            if len(pending) > _MAX_LINE:
                lines.append(pending)
                pending = b""
            for line in lines:
                if line:
                    yield _data(line.decode(errors="replace"))
        if pending:
            yield _data(pending.decode(errors="replace"))

        if timed_out:
            yield _data(
                f"[error] job exceeded {settings.PIPELINE_JOB_TIMEOUT_S}s and was stopped"
            )
            yield _data("[done] exit_code=-1")
        else:
            yield _data(f"[done] exit_code={await proc.wait()}")
    finally:
        if proc is not None and proc.returncode is None:
            _signal_group(proc, signal.SIGTERM)
            with anyio.CancelScope(shield=True):
                with anyio.move_on_after(_TERM_GRACE_S):
                    await proc.wait()
                if proc.returncode is None:
                    _signal_group(proc, signal.SIGKILL)
                    await proc.wait()
        lock.release()


def _start_job(args: list[str], cwd: Path) -> StreamingResponse:
    lock = _PipelineLock.try_acquire(_lock_path())
    if lock is None:
        raise ConflictError("another pipeline job is already running; try again when it finishes")
    try:
        return StreamingResponse(
            _stream_subprocess(args, cwd, lock),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )
    except BaseException:
        lock.release()
        raise


@router.get("/model-metrics", summary="Latest model accuracy metrics from models/metrics.json.")
async def model_metrics() -> dict:
    metrics_path = _PROJECT_ROOT / "models" / "metrics.json"
    if not metrics_path.exists():
        return {"cv_accuracy": None, "train_accuracy": None}
    with open(metrics_path) as f:
        data = json.load(f)
    return {
        "cv_accuracy": data.get("cv_mean") or data.get("cv_accuracy"),
        "train_accuracy": data.get("train_accuracy"),
    }


@router.get("/gp-schedule", summary="List Grand Prix names for a year from OpenF1.")
async def gp_schedule(year: int = Query(..., description="Season year, e.g. 2024.")) -> list[dict]:
    url = f"{settings.OPENF1_BASE_URL}/meetings?year={year}"
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(url)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                reason = None
                try:
                    body = exc.response.json()
                    if isinstance(body, dict) and body.get("detail"):
                        reason = str(body["detail"]).strip()
                except ValueError:
                    pass
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"OpenF1 API returned 401 Unauthorized: {reason}"
                        if reason
                        else "OpenF1 API returned 401 Unauthorized. The API may now require authentication."
                    ),
                ) from exc
            raise
        meetings = resp.json()
    races = [
        {"name": m["meeting_name"], "date": m.get("date_start", "")[:10]}
        for m in meetings
        if not m.get("is_cancelled") and "testing" not in m.get("meeting_name", "").lower()
    ]
    races.sort(key=lambda m: m["date"])
    for i, r in enumerate(races, start=1):
        r["round"] = i
    return races


@router.get(
    "/verify-token",
    summary="Check an admin token without starting a job. 204 if it matches.",
    status_code=204,
    response_class=Response,
    dependencies=[Depends(require_pipeline_admin)],
    responses={k: v for k, v in _JOB_ERRORS.items() if k != 409},
)
async def verify_token() -> Response:
    return Response(status_code=204)


@router.post(
    "/hydrate",
    summary="Hydrate one session from OpenF1 (SSE stream). Admin only.",
    dependencies=[Depends(require_pipeline_admin)],
    responses=_JOB_ERRORS,
)
async def hydrate(
    year: int = Query(..., ge=2018, le=2100, description="Season year, e.g. 2026."),
    gp: str = Query(
        ..., min_length=1, max_length=100,
        description="Grand Prix name, e.g. 'Italian Grand Prix'.",
    ),
    session: SessionType | None = Query(
        None, description="Session type. Omit to hydrate every session in the weekend."
    ),
) -> StreamingResponse:
    # `--gp=<value>` so a name starting with "-" can't be read as a flag.
    args = [sys.executable, "-m", "app.etl", "hydrate", "--year", str(year), f"--gp={gp}"]
    if session is not None:
        args += ["--session", session.value]
    return _start_job(args, _BACKEND_DIR)


@router.post(
    "/fetch-telemetry",
    summary="Download and cache all car telemetry for a session (SSE stream). Admin only.",
    dependencies=[Depends(require_pipeline_admin)],
    responses=_JOB_ERRORS,
)
async def fetch_telemetry(
    session_id: int = Query(..., ge=1, le=2**31 - 1, description="Database session ID, e.g. 73."),
) -> StreamingResponse:
    args = [sys.executable, "-m", "app.etl", "fetch-telemetry", "--session-id", str(session_id)]
    return _start_job(args, _BACKEND_DIR)


@router.get("/telemetry-status", summary="Check whether a session's telemetry is cached.")
async def telemetry_status(
    db: DB,
    session_id: int = Query(..., description="Database session ID."),
) -> dict:
    session = await db.get(Session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    fetched_at = session.telemetry_fetched_at
    return {
        "session_id": session_id,
        "fetched_at": fetched_at.isoformat() if fetched_at else None,
    }


@router.post(
    "/train",
    summary="Run model training (SSE stream). Admin only.",
    dependencies=[Depends(require_pipeline_admin)],
    responses=_JOB_ERRORS,
)
async def train() -> StreamingResponse:
    venv_python = _PROJECT_ROOT / ".venv" / "bin" / "python"
    python_exec = str(venv_python) if venv_python.exists() else sys.executable
    model_script = _PROJECT_ROOT / "src" / "model.py"
    return _start_job([python_exec, str(model_script)], _PROJECT_ROOT)
