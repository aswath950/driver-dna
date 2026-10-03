"""The snapshot key + replay helpers that seed the suite without network."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.openf1 import BASE_URL, OpenF1Client
from tests.openf1_replay import SnapshotMiss, replay_openf1
from tests.openf1_snapshot import canonical_key, load_snapshot, save_snapshot, snapshot_digest


def test_canonical_key_ignores_param_order_and_encoding() -> None:
    a = canonical_key(f"{BASE_URL}/meetings?year=2026&meeting_name=Australian%20Grand%20Prix")
    b = canonical_key(f"{BASE_URL}/meetings?meeting_name=Australian+Grand+Prix&year=2026")
    assert a == b == "meetings?meeting_name=Australian+Grand+Prix&year=2026"
    assert canonical_key(f"{BASE_URL}/laps") == "laps"


def test_snapshot_round_trip_is_deterministic(tmp_path: Path) -> None:
    data = {"laps?session_key=1": [{"lap_number": 1}], "drivers?session_key=1": []}
    first, second = tmp_path / "a.json.gz", tmp_path / "b.json.gz"
    save_snapshot(data, year=2026, grand_prix="X", path=first)
    save_snapshot(dict(reversed(data.items())), year=2026, grand_prix="X", path=second)
    assert load_snapshot(first) == data
    assert snapshot_digest(first) == snapshot_digest(second)  # stable bytes -> no churn


def test_replay_serves_recorded_responses_to_the_real_client() -> None:
    recorded = {
        "meetings?meeting_name=Australian+Grand+Prix&year=2026": [{"meeting_key": 7}],
        "sessions?meeting_key=7": [{"session_key": 70, "session_name": "Race"}],
        "laps?session_key=70": [{"driver_number": 1, "lap_number": 1, "lap_duration": 80.0}],
    }
    client = OpenF1Client(strict=True)
    with replay_openf1(recorded) as served:
        sessions = client.get_sessions(2026, "Australian Grand Prix")
        laps = client.get_laps(70)
    assert list(sessions["session_key"]) == [70]
    assert list(laps["lap_number"]) == [1]
    assert served == [
        "meetings?meeting_name=Australian+Grand+Prix&year=2026",
        "sessions?meeting_key=7",
        "laps?session_key=70",
    ]


def test_replay_miss_fails_immediately_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.openf1 as openf1

    def no_sleep(_s: float) -> None:
        raise AssertionError("a snapshot miss must not go through retry backoff")

    monkeypatch.setattr(openf1.time, "sleep", no_sleep)
    with replay_openf1({}), pytest.raises(SnapshotMiss, match="stints\\?session_key=1"):
        OpenF1Client(strict=True).get_stints(1)
