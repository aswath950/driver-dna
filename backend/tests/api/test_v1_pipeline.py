"""Pipeline job routes — admin gating, single-job lock, subprocess lifecycle.

hydrate / fetch-telemetry / train spawn subprocesses that write to the DB and
call OpenF1, so they must never be reachable anonymously. Tests cover:
  - GET is gone (405), so <img src> / crawlers can't trigger a job.
  - Token unset -> 404 (disabled); missing or wrong X-Admin-Token -> 401.
  - Correct token -> streamed output ending in ``[done] exit_code=N``.
  - A second job while one holds the lock -> 409; the lock is freed afterwards.
  - A cancelled stream (client disconnect) kills the child and frees the lock,
    even when the child ignores SIGTERM.

No real ETL runs: ``pipeline._spawn`` is swapped for a tiny Python one-liner.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anyio
import pytest
from fastapi.testclient import TestClient

from app.api.v1.routers import pipeline
from app.core.config import settings

TOKEN = "test-admin-token"
JOB_ROUTES = [
    "/api/v1/pipeline/hydrate?year=2026&gp=Australian%20Grand%20Prix",
    "/api/v1/pipeline/fetch-telemetry?session_id=1",
    "/api/v1/pipeline/train",
]


@pytest.fixture()
def lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A per-test lock file, so a dev server running locally can't cause 409s.
    path = tmp_path / "pipeline.lock"
    monkeypatch.setattr(settings, "PIPELINE_LOCK_PATH", str(path))
    return path


@pytest.fixture()
def admin(monkeypatch: pytest.MonkeyPatch, lock_path: Path) -> dict[str, str]:
    monkeypatch.setattr(settings, "PIPELINE_ADMIN_TOKEN", TOKEN)
    return {"X-Admin-Token": TOKEN}


@pytest.fixture()
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the real job with a one-liner; record the args it was given."""
    calls: list[list[str]] = []
    real_spawn = pipeline._spawn
    script = "import sys; sys.stdout.write('one\\rtwo\\r\\nthree\\n')"

    async def fake_spawn(args: list[str], cwd: Path):
        calls.append(args)
        return await real_spawn([sys.executable, "-c", script], cwd)

    monkeypatch.setattr(pipeline, "_spawn", fake_spawn)
    return calls


def _data_lines(body: str) -> list[str]:
    return [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("path", JOB_ROUTES)
def test_get_is_not_allowed(client: TestClient, admin: dict[str, str], path: str) -> None:
    r = client.get(path, headers=admin)
    assert r.status_code == 405
    assert "POST" in r.headers["allow"]


@pytest.mark.parametrize("path", JOB_ROUTES)
def test_disabled_when_token_unset(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, lock_path: Path, path: str
) -> None:
    monkeypatch.setattr(settings, "PIPELINE_ADMIN_TOKEN", "")
    r = client.post(path, headers={"X-Admin-Token": "anything"})
    assert r.status_code == 404
    assert r.json()["type"].endswith("/not_found")


@pytest.mark.parametrize("path", JOB_ROUTES)
@pytest.mark.parametrize(
    "headers",
    # Non-ASCII bytes: compare_digest on str would raise TypeError -> 500.
    [{}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": "tëst".encode("latin-1")}],
    ids=["missing", "wrong", "non-ascii"],
)
def test_missing_or_wrong_token_is_401(
    client: TestClient, admin: dict[str, str], spawned: list, path: str, headers: dict
) -> None:
    r = client.post(path, headers=headers)
    assert r.status_code == 401
    assert r.json()["type"].endswith("/unauthorized")
    assert spawned == []  # nothing started


def test_verify_token_matches_without_starting_a_job(
    client: TestClient, admin: dict[str, str], spawned: list, lock_path: Path
) -> None:
    r = client.get("/api/v1/pipeline/verify-token", headers=admin)
    assert r.status_code == 204
    assert r.content == b""
    assert spawned == []
    assert not lock_path.exists()  # never touched the job lock


def test_verify_token_rejects_wrong_token(client: TestClient, admin: dict[str, str]) -> None:
    r = client.get("/api/v1/pipeline/verify-token", headers={"X-Admin-Token": "wrong"})
    assert r.status_code == 401
    assert r.json()["type"].endswith("/unauthorized")


def test_verify_token_when_unset_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "PIPELINE_ADMIN_TOKEN", "")
    r = client.get("/api/v1/pipeline/verify-token", headers={"X-Admin-Token": "anything"})
    assert r.status_code == 404


def test_hydrate_streams_job_output(
    client: TestClient, admin: dict[str, str], spawned: list[list[str]]
) -> None:
    r = client.post(
        "/api/v1/pipeline/hydrate?year=2026&gp=Australian%20Grand%20Prix&session=R",
        headers=admin,
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    # Bare \r (progress bars) and \r\n both split into separate SSE events.
    assert _data_lines(r.text) == ["one", "two", "three", "[done] exit_code=0"]
    [args] = spawned
    assert args[-5:] == ["--year", "2026", "--gp=Australian Grand Prix", "--session", "R"]


def test_invalid_session_type_is_rejected(
    client: TestClient, admin: dict[str, str], spawned: list
) -> None:
    r = client.post("/api/v1/pipeline/hydrate?year=2026&gp=X&session=XX", headers=admin)
    assert r.status_code == 422
    assert spawned == []


def test_second_job_while_locked_is_409(
    client: TestClient, admin: dict[str, str], spawned: list, lock_path: Path
) -> None:
    held = pipeline._PipelineLock.try_acquire(lock_path)
    assert held is not None
    try:
        r = client.post("/api/v1/pipeline/train", headers=admin)
        assert r.status_code == 409
        assert r.json()["type"].endswith("/conflict")
        assert spawned == []
    finally:
        held.release()


def test_lock_is_released_after_job(
    client: TestClient, admin: dict[str, str], spawned: list, lock_path: Path
) -> None:
    assert client.post("/api/v1/pipeline/train", headers=admin).status_code == 200
    again = pipeline._PipelineLock.try_acquire(lock_path)
    assert again is not None, "lock still held after the job finished"
    again.release()


def test_spawn_failure_reports_and_releases(
    client: TestClient, admin: dict[str, str], monkeypatch: pytest.MonkeyPatch, lock_path: Path
) -> None:
    async def broken_spawn(args: list[str], cwd: Path):
        raise FileNotFoundError("no such interpreter")

    monkeypatch.setattr(pipeline, "_spawn", broken_spawn)
    r = client.post("/api/v1/pipeline/train", headers=admin)
    lines = _data_lines(r.text)
    assert lines[0].startswith("[error] could not start the job")
    assert lines[-1] == "[done] exit_code=-1"
    again = pipeline._PipelineLock.try_acquire(lock_path)
    assert again is not None
    again.release()


async def test_cancelled_stream_kills_child_and_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate a client disconnect: Starlette cancels the generator's scope.
    The child ignores SIGTERM, so cleanup must escalate to SIGKILL — under a
    shielded scope, or the cancellation would abort the cleanup itself."""
    monkeypatch.setattr(pipeline, "_TERM_GRACE_S", 0.2)
    pids: list[int] = []
    real_spawn = pipeline._spawn

    async def spy_spawn(args: list[str], cwd: Path):
        proc = await real_spawn(args, cwd)
        pids.append(proc.pid)
        return proc

    monkeypatch.setattr(pipeline, "_spawn", spy_spawn)
    lock_file = tmp_path / "pipeline.lock"
    lock = pipeline._PipelineLock.try_acquire(lock_file)
    assert lock is not None
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(60)"
    )
    gen = pipeline._stream_subprocess([sys.executable, "-c", script], tmp_path, lock)

    with anyio.CancelScope() as scope:
        async for chunk in gen:
            if "ready" in chunk:
                scope.cancel()
    assert scope.cancelled_caught

    [pid] = pids
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # reaped, not just signalled
    again = pipeline._PipelineLock.try_acquire(lock_file)
    assert again is not None, "lock leaked after a cancelled stream"
    again.release()
