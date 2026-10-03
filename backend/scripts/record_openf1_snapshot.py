"""Record the OpenF1 responses the backend test suite replays to seed its DB.

Manual and occasional — CI never runs this. Re-run it when the ETL starts
calling a new OpenF1 endpoint (the replay fails with "not in the recorded
snapshot" when that happens), then commit the updated fixture.

    cd backend && .venv/bin/python scripts/record_openf1_snapshot.py

It drives a real OpenF1Client through exactly the calls ``hydrate_session``
makes for a full weekend, capturing every response via a requests hook.
OpenF1 refuses all unauthenticated requests while an F1 session is live; the
script says so and exits non-zero — run it again once the session is over.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # backend/ — for app, tests

import requests  # noqa: E402

import app  # noqa: E402,F401  — puts the shared src/ library on sys.path
from app.etl.hydrate_session import _CLASSIFIED_TYPES, _to_session_type  # noqa: E402
from src.openf1 import OpenF1AuthError, OpenF1Client, OpenF1UnavailableError  # noqa: E402
from tests.openf1_snapshot import (  # noqa: E402
    SNAPSHOT_GRAND_PRIX,
    SNAPSHOT_PATH,
    SNAPSHOT_YEAR,
    canonical_key,
    save_snapshot,
    snapshot_digest,
)


class _Recorder:
    def __init__(self, delay_s: float) -> None:
        self.responses: dict[str, Any] = {}
        self.delay_s = delay_s
        self.last_error_body = ""

    def hook(self, resp: requests.Response, *args: Any, **kwargs: Any) -> requests.Response:
        key = canonical_key(resp.request.url or "")
        if resp.status_code == 404:
            # OpenF1's "no such data"; the client reads it exactly like [].
            self.responses[key] = []
        elif resp.ok:
            self.responses[key] = resp.json()
        else:
            self.last_error_body = resp.text[:300]
        time.sleep(self.delay_s)  # stay under OpenF1's unauthenticated rate limit
        return resp


def record(year: int, grand_prix: str, delay_s: float) -> dict[str, Any]:
    recorder = _Recorder(delay_s)
    client = OpenF1Client(strict=True)
    client._session.hooks["response"].append(recorder.hook)
    try:
        sessions = client.get_sessions(year, grand_prix)
        if sessions.empty:
            raise SystemExit(f"OpenF1 has no sessions for {grand_prix!r} {year}.")
        for _, row in sessions.iterrows():
            sk = int(row["session_key"])
            stype = _to_session_type(row.get("session_name")) or _to_session_type(
                row.get("session_type")
            )
            print(f"  session {sk} ({row.get('session_name')})", flush=True)
            client.get_drivers(sk)
            client.get_laps(sk)
            client.get_stints(sk)
            client.get_position(sk)
            if stype in _CLASSIFIED_TYPES:
                client.get_session_result(sk)
    except OpenF1AuthError:
        if "Live F1 session" in recorder.last_error_body:
            raise SystemExit(
                "OpenF1 is locked while an F1 session is live (it refuses all "
                "unauthenticated requests, historical ones included). Run this "
                "again after the session ends."
            ) from None
        raise SystemExit(f"OpenF1 returned 401: {recorder.last_error_body}") from None
    except OpenF1UnavailableError as exc:
        raise SystemExit(f"OpenF1 kept failing (rate limited?): {exc}") from None
    return recorder.responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=SNAPSHOT_YEAR)
    parser.add_argument("--gp", default=SNAPSHOT_GRAND_PRIX)
    parser.add_argument("--out", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument("--delay", type=float, default=2.5, help="seconds between requests")
    args = parser.parse_args()

    print(f"Recording OpenF1 responses for {args.gp} {args.year} ...", flush=True)
    responses = record(args.year, args.gp, args.delay)
    save_snapshot(responses, year=args.year, grand_prix=args.gp, path=args.out)
    size_kb = args.out.stat().st_size / 1024
    print(
        f"Wrote {len(responses)} responses to {args.out} ({size_kb:.0f} KB, "
        f"sha256 {snapshot_digest(args.out)[:12]})"
    )


if __name__ == "__main__":
    main()
