"""Check the Rust backend against the Python backend, request by request.

Seeds a Postgres database with a made-up race, starts both backends on it
(the Python one with uvicorn, the Rust one from a built binary, forwarding to
the Python one), sends the same requests to each and compares the answers:
status, JSON body (parsed, so key order and float spelling don't matter, but
every value must be equal) and the contract headers. A third Rust instance
runs without a Python backend to check what it does on its own.

    cd rust
    cargo build -p backend
    python scripts/backend_parity.py --rust-bin target/debug/driver-dna-backend

Needs the Python backend's dependencies and an empty database the Python
migrations have been applied to (``alembic upgrade head`` in backend/).
DATABASE_URL_SYNC (psycopg) points at it; DATABASE_URL (asyncpg) is derived.
THE SCRIPT DELETES ALL ROWS in the tables it seeds.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

REPO = Path(__file__).resolve().parents[2]
SYNC_URL = os.environ.get("DATABASE_URL_SYNC", "postgresql+psycopg://dna:dna@localhost:5432/driver_dna")
PG_URL = SYNC_URL.replace("+psycopg", "")
ASYNC_URL = PG_URL.replace("postgresql://", "postgresql+asyncpg://")

PY_PORT, RUST_PORT, RUST_ALONE_PORT = 8000, 8001, 8002

# Session ids in the seeded data.
RACE, EMPTY, NO_KEY, MISSING = 1, 2, 3, 9999
T0 = datetime(2024, 3, 2, 15, 3, 0, tzinfo=UTC)
LAPS = 30
CIRCUIT_M = 5278.0

# driver id -> (code, team id, car number, pit lap or None, first compound)
DRIVERS = {
    1: ("VER", 1, 1, 12, "SOFT"),
    2: ("PER", 1, 11, 13, "SOFT"),   # same team colour as VER
    3: ("NOR", 2, 4, 11, "MEDIUM"),
    4: ("PIA", 3, 81, 14, "MEDIUM"),  # team with no colour: fallback palette
    5: ("LEC", 2, 16, 12, None),     # first laps with no compound recorded
    6: ("SAI", 3, 55, None, "HARD"),  # retires after lap 18, never pits
}
CACHED = (1, 2, 3, 4)  # drivers whose fastest lap is in car_telemetry


# ---------------------------------------------------------------------------
# Seed data
# ---------------------------------------------------------------------------


def make_laps(rng: random.Random) -> dict[int, list[dict]]:
    """Each driver's laps, with real line crossings and OpenF1-style late starts."""
    out: dict[int, list[dict]] = {}
    for drv, (_code, _team, _car, pit, compound) in DRIVERS.items():
        crossing = T0 + timedelta(seconds=0.3 * drv)
        tyre, laps = 1, []
        last = 18 if drv == 6 else LAPS
        for n in range(1, last + 1):
            pit_out = pit is not None and n == pit + 1
            if pit_out:
                compound, tyre = "HARD", 1
            seconds = 90.0 + 0.15 * drv - 0.05 * n + 0.04 * tyre + rng.uniform(-0.3, 0.3)
            if pit is not None and n == pit:
                seconds += 20.0
            if pit_out:
                seconds += 18.0
            ms = round(seconds * 1000)
            s1 = round(ms * 0.31 + rng.uniform(-80, 80))
            s2 = round(ms * 0.35 + rng.uniform(-80, 80))
            laps.append({
                "lap_number": n,
                "lap_time_ms": None if (drv == 3 and n == 7) else ms,
                "sector1_ms": s1, "sector2_ms": s2, "sector3_ms": ms - s1 - s2,
                "compound": None if (drv == 5 and n <= 2) else compound,
                "tyre_life": tyre,
                "is_pit_out": pit_out,
                "is_pit_in": pit is not None and n == pit,
                "crossing": crossing,
                # OpenF1's date_start runs up to ~0.24 s after the real crossing.
                "date_start": crossing + timedelta(microseconds=rng.randrange(0, 240_000)),
            })
            crossing += timedelta(milliseconds=ms)
            tyre += 1
        out[drv] = laps
    return out


def fastest(laps: list[dict]) -> dict:
    timed = [lap for lap in laps if not lap["is_pit_out"] and lap["lap_time_ms"] is not None]
    return min(timed, key=lambda lap: lap["lap_time_ms"])


def make_samples(rng: random.Random, lap: dict, drv: int) -> dict:
    """car_data for one lap at ~3.7 Hz, from just before the line to 0.6 s after."""
    duration = lap["lap_time_ms"] / 1000.0
    mean_kmh = CIRCUIT_M / duration * 3.6
    t, out = -0.2, {k: [] for k in ("dates", "speed", "throttle", "brake", "rpm", "n_gear", "drs")}
    while t < duration + 0.6:
        phase = 2 * math.pi * 7 * t / duration
        speed = mean_kmh * (1 + 0.35 * math.sin(phase))
        slope = math.cos(phase)
        out["dates"].append((lap["crossing"] + timedelta(seconds=t)).isoformat())
        out["speed"].append(round(speed, 1) if rng.random() > 0.3 else int(speed))
        out["throttle"].append(100 if slope > 0 else max(0, round(60 + 40 * slope)))
        out["brake"].append(100 if slope < -0.7 else 0)
        out["rpm"].append(round(9000 + 30 * speed))
        out["n_gear"].append(min(8, 1 + int(speed // 45)))
        out["drs"].append(12 if speed > 300 else 0)
        t += 0.27 + rng.uniform(-0.03, 0.03)
    if drv == 2:
        out["throttle"][5] = None  # a dropped sample
    return out


def seed(conn: psycopg.Connection) -> None:
    rng = random.Random(42)
    laps = make_laps(rng)
    cur = conn.cursor()
    cur.execute(
        "TRUNCATE car_telemetry, lap_times, race_results, session_drivers, sessions, events, "
        "drivers, teams, circuits, seasons RESTART IDENTITY CASCADE"
    )
    cur.execute("INSERT INTO seasons (id, year) VALUES (1, 2024)")
    corners = [
        {"number": i + 1, "letter": "A" if i == 3 else None, "distance_m": 180.0 + 361.3 * i}
        for i in range(14)
    ]
    outline = [math.cos(2 * math.pi * i / 50) * 800 for i in range(50)]
    cur.execute(
        "INSERT INTO circuits (id, name, country, length_km, sector_fractions, x, y, corners) "
        "VALUES (1, 'Test Circuit', 'XX', 5.278, %s, %s, %s, %s)",
        (Jsonb([0.31, 0.66]), Jsonb(outline), Jsonb(outline[::-1]), Jsonb(corners)),
    )
    cur.execute("INSERT INTO events (id, season_id, circuit_id, round, name) VALUES (1, 1, 1, 1, 'Test GP')")
    for sid, key in ((RACE, 9001), (EMPTY, 9002), (NO_KEY, None)):
        cur.execute(
            "INSERT INTO sessions (id, event_id, type, date_start, openf1_session_key) VALUES (%s, 1, 'R', %s, %s)",
            (sid, T0, key),
        )
    for tid, name, color in ((1, "Red", "#3671C6"), (2, "Orange", "#FF8000"), (3, "Grey", None)):
        cur.execute("INSERT INTO teams (id, name, color_hex) VALUES (%s, %s, %s)", (tid, name, color))
    for drv, (code, team, car, _pit, _c) in DRIVERS.items():
        cur.execute(
            "INSERT INTO drivers (id, code, full_name, current_team_id) VALUES (%s, %s, %s, %s)",
            (drv, code, f"Driver {code}", team),
        )
        for sid in (RACE, EMPTY, NO_KEY):
            cur.execute(
                "INSERT INTO session_drivers (session_id, driver_id, team_id, car_number) VALUES (%s, %s, %s, %s)",
                (sid, drv, team, car),
            )
        for lap in laps[drv]:
            cur.execute(
                "INSERT INTO lap_times (session_id, driver_id, lap_number, lap_time_ms, sector1_ms, sector2_ms, "
                "sector3_ms, compound, tyre_life, is_pit_out, is_pit_in, date_start) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (RACE, drv, lap["lap_number"], lap["lap_time_ms"], lap["sector1_ms"], lap["sector2_ms"],
                 lap["sector3_ms"], lap["compound"], lap["tyre_life"], lap["is_pit_out"], lap["is_pit_in"],
                 lap["date_start"]),
            )
        if drv in CACHED:
            best = fastest(laps[drv])
            cur.execute(
                "INSERT INTO car_telemetry (session_id, driver_id, lap_number, lap_duration, samples) "
                "VALUES (%s, %s, %s, %s, %s)",
                (RACE, drv, best["lap_number"], None if drv == 3 else best["lap_time_ms"] / 1000.0,
                 Jsonb(make_samples(rng, best, drv))),
            )
    conn.commit()


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def cases() -> list[str]:
    s = f"/api/v1/sessions/{RACE}"
    out = ["/healthz", "/", "/api/v1/_ping"]
    for sid in (RACE, EMPTY, MISSING):
        for name in ("rolling-pace", "gap-to-leader", "undercuts", "tyre-degradation"):
            out.append(f"/api/v1/sessions/{sid}/analytics/{name}")
    out += [f"{s}/analytics/rolling-pace?window={w}" for w in (1, 3, 50, 0, 51, "abc")]
    out.append("/api/v1/sessions/abc/analytics/undercuts")
    for channel in ("Speed", "Throttle", "Brake", "RPM", "nGear", "DRS"):
        for a, b in ((1, 3), (2, 1), (3, 4)):
            out.append(f"{s}/compare?driver_a={a}&driver_b={b}&channel={channel}")
    out += [
        f"{s}/compare?driver_a=1&driver_b=2",  # default channel
        f"{s}/compare?driver_a=1&driver_b=1",  # same driver
        f"{s}/compare?driver_a=1&driver_b=77",  # not in the session
        f"/api/v1/sessions/{MISSING}/compare?driver_a=1&driver_b=2",
        f"/api/v1/sessions/{NO_KEY}/compare?driver_a=1&driver_b=2",
        f"{s}/compare?driver_a=1&driver_b=2&channel=Foo",
        f"{s}/compare?driver_a=1",
        # Forwarded to Python by the Rust backend:
        f"{s}/compare?driver_a=1&driver_b=3&channel=TimeDelta",
        f"{s}/compare?driver_a=1&driver_b=5&channel=Speed",  # driver 5 not cached
        f"{s}/compare/sectors?driver_a=1&driver_b=3",
        f"{s}/sector-times?driver_a=1&driver_b=3",
        f"{s}",
        f"{s}/laps?limit=3",
        f"{s}/results",
        "/api/v1/seasons",
        "/api/v1/_ping/raise/not_found",
        "/no/such/path",
    ]
    return out


def get(port: int, path: str) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"X-Request-ID": "parity-check", "Origin": "http://localhost:3000"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def decode_typed(value):
    """Plotly typed arrays -> lists, so a list and its encoding compare equal."""
    if isinstance(value, dict):
        if set(value) == {"dtype", "bdata"}:
            code = {"f8": "d", "f4": "f", "i1": "b", "i2": "h", "i4": "i", "u1": "B", "u2": "H", "u4": "I"}
            import array

            arr = array.array(code[value["dtype"]])
            arr.frombytes(base64.b64decode(value["bdata"]))
            return [float(v) for v in arr]
        return {k: decode_typed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_typed(v) for v in value]
    return value


def diff(a, b, path="$") -> list[str]:
    """Differences between two parsed JSON values (NaN equals NaN)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}.{k}: only in python" for k in a.keys() - b.keys()]
        out += [f"{path}.{k}: only in rust" for k in b.keys() - a.keys()]
        for k in a.keys() & b.keys():
            out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if a == b else [f"{path}: {a!r} vs {b!r}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def normalise(path: str, status: int, body: bytes):
    try:
        data = json.loads(body)
    except ValueError:
        return body  # HTML (docs) etc.: compare bytes
    if isinstance(data, dict) and "type" in data and "title" in data and "status" in data:
        data.pop("request_id", None)
        if status == 422:
            data.pop("detail", None)  # FastAPI prints its own validation report
    if isinstance(data, dict) and "figure_json" in data:
        data["figure_json"] = decode_typed(json.loads(data["figure_json"]))
    return data


def compare_all() -> tuple[int, int, list[str]]:
    report, same = [], 0
    paths = cases()
    for path in paths:
        ps, ph, pb = get(PY_PORT, path)
        rs, rh, rb = get(RUST_PORT, path)
        problems = []
        if ps != rs:
            problems.append(f"status {ps} vs {rs}")
        problems += diff(normalise(path, ps, pb), normalise(path, rs, rb))
        for header in ("x-request-id", "api-version", "access-control-allow-origin", "content-type"):
            if ph.get(header) != rh.get(header):
                problems.append(f"header {header}: {ph.get(header)!r} vs {rh.get(header)!r}")
        served = rh.get("x-backend", "?")
        exact = "figure_json" in pb.decode(errors="ignore") and json.loads(pb).get("figure_json") == json.loads(rb).get(
            "figure_json"
        )
        line = f"{ps} {served:12} {path}" + ("  (figure JSON byte-identical)" if exact else "")
        if problems:
            report.append("DIFF " + line + "\n    " + "\n    ".join(problems[:10]))
        else:
            same += 1
            report.append("same " + line)
    return same, len(paths), report


def check_alone() -> list[str]:
    """The Rust backend with no Python backend to forward to."""
    expect = {
        "/api/v1/seasons": 404,
        f"/api/v1/sessions/{RACE}/compare?driver_a=1&driver_b=3&channel=TimeDelta": 503,
        f"/api/v1/sessions/{RACE}/compare?driver_a=1&driver_b=5": 503,
        f"/api/v1/sessions/{RACE}/compare?driver_a=1&driver_b=3": 200,
        f"/api/v1/sessions/{RACE}/analytics/undercuts": 200,
    }
    out = []
    for path, status in expect.items():
        got, headers, _ = get(RUST_ALONE_PORT, path)
        mark = "ok  " if got == status else "FAIL"
        out.append(f"{mark} {got} (want {status}) {headers.get('x-backend')} {path}")
    return out


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------


def wait_ready(port: int) -> None:
    for _ in range(120):
        try:
            if get(port, "/healthz")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit(f"backend on port {port} did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-bin", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable, help="interpreter with the backend's dependencies")
    args = parser.parse_args()

    with psycopg.connect(PG_URL) as conn:
        seed(conn)

    env = {**os.environ, "DATABASE_URL": ASYNC_URL, "DATABASE_URL_SYNC": SYNC_URL, "CORS_ORIGINS": "http://localhost:3000"}
    # OpenF1 is made unreachable for the Python backend (its client honours
    # HTTPS_PROXY), so a cache miss fails the same way on every run instead of
    # depending on the network, and never writes to the cache mid-check.
    py_env = {**env, "HTTPS_PROXY": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9", "NO_PROXY": "", "no_proxy": ""}
    procs = [
        subprocess.Popen([args.python, "-m", "uvicorn", "app.main:app", "--port", str(PY_PORT), "--log-level", "warning"],
                         cwd=REPO / "backend", env=py_env, stdout=subprocess.DEVNULL),
        subprocess.Popen([str(args.rust_bin)], stdout=subprocess.DEVNULL,
                         env={**env, "PORT": str(RUST_PORT), "PYTHON_BACKEND_URL": f"http://127.0.0.1:{PY_PORT}"}),
        subprocess.Popen([str(args.rust_bin)], stdout=subprocess.DEVNULL,
                         env={**env, "PORT": str(RUST_ALONE_PORT), "PYTHON_BACKEND_URL": ""}),
    ]
    try:
        for port in (PY_PORT, RUST_PORT, RUST_ALONE_PORT):
            wait_ready(port)
        same, total, report = compare_all()
        alone = check_alone()
    finally:
        for p in procs:
            p.terminate()
            p.wait(timeout=10)

    print("\n".join(report))
    print(f"\n{same} of {total} requests answered the same by both backends.")
    print("\nRust backend without a Python backend:")
    print("\n".join(alone))
    return 0 if same == total and all(line.startswith("ok") for line in alone) else 1


if __name__ == "__main__":
    sys.exit(main())
