# Telemetry ingestion & DB-cache tickets (Oct 2026)

## Background

Reported symptom: while downloading session data and telemetry, an error like
"session key doesn't match" stopped data from being inserted into Postgres, so
the app kept retrieving from OpenF1 directly (slow).

Findings (three independent analyses: write-path audit, read-path audit, live
reproduction against the dev DB):

- **No code path raises a "session key mismatch" error today.** The error you
  remember was most likely the old stale-key failure ("OpenF1 returned no laps
  for session_key=960"), already patched by d720c7c, 70beffa, baeb6a67, a73a9ae.
- **But the symptom is real, and silent:** the request-time write-through
  cache in `compare_service` never commits, so every compare / sectors /
  track-map / corner request on a session the ETL did not pre-fetch goes live
  to OpenF1. It never gets cached, however many times it is requested. Only
  `python -m app.etl fetch-telemetry` ever fills `car_telemetry`.
- Secondary write-path defects make the ETL itself lossy (partial commits
  marked as "fetched") and let a changed OpenF1 key silently duplicate a
  session row instead of repairing it.
- Live cache-miss calls block the asyncio event loop, so a slow OpenF1 stalls
  even pure-DB requests.

Dev DB at time of analysis: Australian GP 2026 sessions 1–5 have laps but
**0** telemetry rows (and 2,770 laps with NULL `date_start`, hydrated before
migration 0009). Azerbaijan Q (id 9) has 299 telemetry rows, which is correct:
one per usable lap, at full resolution.

Priorities: P0 = root cause of the reported symptom, P1 = data-loss / integrity,
P2 = latency & correctness polish.

## Status (2026-10-10)

| Ticket | Status | Branch | Merge commit |
|---|---|---|---|
| DNA-1 | Done | `fix/telemetry-cache-commit` | 772e6ec |
| DNA-2 | Done | `fix/fetch-telemetry-failure-safety` | 1660c43 |
| DNA-3 | Done | `fix/hydrate-session-key-self-heal` | 9a3df39 |
| DNA-4 | Done | `fix/openf1-non-blocking` | bc5afbc |
| DNA-5 | Done | `fix/cached-trace-parity` | 2290770 |
| DNA-7 | Done | `fix/empty-car-data-not-fetched` | 5b6c45d |
| DNA-8 | Done | `fix/openf1-auth-detail` | 8d15d16 |
| DNA-6 | Done: backfilled and swapped into `driver_dna` | — | — |

Backend suite: 273 → 297 passed; legacy suite 190 → 194; ruff clean. Notes from implementation:
- DNA-1 also fixed a latent crash on every cache hit: `samples_to_jsonb`
  writes mixed-precision ISO timestamps, which `pd.to_datetime` rejected. It
  now uses `format="ISO8601"` in compare_service and `CarTelemetry`. The cache
  write uses its own short-lived session, so a failed write never touches the
  request session or its loaded ORM objects.
- DNA-3: the self-heal covers a changed `session_key` under a stable
  `meeting_key`. If OpenF1 ever renumbers `meeting_key`, `_upsert_event`
  creates a new event and the old event + sessions remain as stale rows (not
  addressed; no evidence it happens today).
- DNA-5 measured on real FastF1 car data (Miami 2026 Q): cached traces were up
  to 0.8–1.0 s off mid-lap in cumtime and up to 0.35 s off in TimeDelta vs
  live, before the fix.

---

## DNA-1 (P0): Persist the request-time telemetry write-through cache

**Problem.** `get_db` (`backend/app/db/session.py:23`) never commits.
`_fetch_fastest_lap_data` (`backend/app/services/compare_service.py` ~L307-337)
writes the cache row inside `db.begin_nested()`. That is only a SAVEPOINT in the
request's auto-begun transaction, which is rolled back when the session closes.
This has been broken since f0dbbd1 (the original version only `flush()`ed).
`test_compare_caches_null_bearing_car_data` asserts only HTTP 200, so the bug
went unnoticed. README §8 ("next request: cache hit") is wrong as a result.

Secondary risk to verify: the write-through stores the row under OpenF1's
fastest lap number, but the cache lookup keys on `_fastest_lap_from_db`
(`lap_times`, `is_pit_out IS FALSE`, `lap_time_ms` order). If the two disagree,
the row is never found again even once it is committed.

**Fix.**
- Make the write durable: after the SAVEPOINT block succeeds, commit. Do it
  without breaking the "cache write is best-effort" contract: a failed write or
  commit is logged, rolled back, and the live result is still served. Also
  make sure later reads in the same request still work (`expire_on_commit=False`
  already).
- Store the row under the same lap number the lookup will query. Prefer the DB
  fastest lap when `lap_times` has one.
- Fix the stale docstrings/comments that say the DB holds no telemetry
  (`compare_service.py` header, `analytics_service.py` header) and README §8 if
  its description no longer matches.

**Acceptance.**
- New API test: with OpenF1 mocked/replayed, the first `/compare` on a session
  with no `car_telemetry` rows makes OpenF1 calls and the row is visible from an
  **independent** connection afterwards. A second identical request makes
  **zero** OpenF1 calls. Test cleans up the rows it committed.
- Equivalent coverage for corner-performance (it shares the helper).
- Existing backend suite and ruff pass.

**Files.** `backend/app/services/compare_service.py`,
`backend/app/db/repositories/telemetry.py` (if needed),
`backend/tests/api/test_v1_analytics.py`, `README.md`.

---

## DNA-2 (P1): Make `fetch-telemetry` failure-safe

**Problem.** `backend/app/etl/fetch_telemetry.py`:
- `_purge_existing` deletes **all** of the session's telemetry up front (~L226).
- The per-driver loop catches every exception and continues (~L234-250).
- `telemetry_fetched_at = NOW()` is stamped and committed unconditionally
  (~L252-257).

So a rate-limited (429), 5xx or timed-out driver leaves the old cache wiped,
only the successful drivers stored, and the session flagged as pre-warmed.
There is also no per-driver SAVEPOINT: one DB error inside `_process_driver`
poisons the transaction, every later driver fails with
`InFailedSqlTransaction`, and the final rollback throws away the drivers that
did succeed.

The stale-key check uses the boolean `session_exists()` (L209, and
`refresh_session_key.py` ~L96), which maps a transient failure ("unknown") to
"not found". A blip therefore gets reported as a stale key. The compare path
already uses the tri-state `session_status()`.

**Fix.**
- Per driver: fetch first, then inside `db.begin_nested()` delete only that
  driver's existing rows and upsert the new ones. A failed driver keeps its
  previous cache.
- Stamp `telemetry_fetched_at` only when every driver succeeded. Keep the
  non-zero CLI exit on any error.
- Use `session_status()` in `fetch_telemetry.py` and `refresh_session_key.py`:
  only `not_found` means stale, `unknown` is a retryable upstream error.

**Acceptance.** Unit/ETL tests for:
1. One driver failing leaves other drivers stored, the failed driver's old
   rows intact, and `telemetry_fetched_at` unchanged.
2. A DB error for one driver doesn't roll back the others.
3. `unknown` status is not reported as a stale key, in either module.

Existing suite and ruff pass.

**Files.** `backend/app/etl/fetch_telemetry.py`,
`backend/app/etl/refresh_session_key.py`, `backend/tests/etl/*`.

---

## DNA-3 (P1): Hydrate repairs a changed session key instead of duplicating the session

**Problem.** `sessions` is unique only on `openf1_session_key`
(`uq_sessions_openf1_key`). There is no `(event_id, type)` constraint, and
`_upsert_session` (`backend/app/etl/hydrate_session.py` ~L265-285) conflicts on
the key. When OpenF1 hands back a different key for the same weekend session,
hydrate silently INSERTs a second session row and moves laps/drivers under it.
The stale row stays listed, 404s on compare, and can double-count in
`refresh_driver_stats`. `refresh-session-key` exists, but hydrate itself never
self-heals.

**Fix.**
- In `_upsert_session`: if a row with this key exists, update it (current
  behaviour). Otherwise, if exactly one row exists for `(event_id, type)` with
  a different key, UPDATE its `openf1_session_key` in place, log a warning, and
  return its id. Otherwise INSERT.
- **Before relying on `(event_id, type)` as identity, verify** how hydrate maps
  OpenF1 sessions to `SessionType` (sprint weekends, pre-season testing). If
  two OpenF1 sessions in one meeting can map to the same type, do not
  self-heal in that case.
- Log (with counts) drivers skipped for having no team in `_sync_drivers` and
  laps dropped for unmapped drivers in `_sync_laps`, which are currently
  silent.

**Acceptance.** ETL test: hydrate, change the stored key to a different value,
hydrate again. Result: one session row with the live key, same `id`, children
intact, no duplicate. Existing suite (including the snapshot-seeded tests) and
ruff pass.

**Files.** `backend/app/etl/hydrate_session.py`, `backend/tests/etl/*`.

---

## DNA-4 (P2): Stop live OpenF1 calls from blocking the event loop

**Problem.** The OpenF1 client is synchronous (`requests`, 10 s timeout, 3
attempts, blocking `time.sleep` back-off of 2 s and 4 s). It is called directly
inside `async def` code paths (`compare_service.py` cache-miss path,
`corner_service.py` ~L157-163). One slow or failing OpenF1 call can stall the
whole worker for ~36 s, including requests that are pure DB hits.
`corner_service` also calls `client.get_laps` directly instead of
`_fetch_laps_or_raise`, so it misses the stale-key vs transient
disambiguation.

**Fix.** Run the blocking OpenF1 calls on the request path via
`asyncio.to_thread` (or an equivalent executor). Make `corner_service` use
`_fetch_laps_or_raise`. Keep behaviour and error mapping otherwise unchanged.

**Acceptance.** A test proving the event loop stays responsive while a mocked
OpenF1 call blocks, and a test for corner-performance's stale-key/transient
errors. Existing suite and ruff pass.

**Files.** `backend/app/services/compare_service.py`,
`backend/app/services/corner_service.py`, tests.

---

## DNA-5 (P2): Cached telemetry traces must match live traces

**Problem.** The live path clips samples at `lap_end` before
`process_car_data` (`compare_service.py` `_fetch_fastest_lap_from_openf1`).
Stored samples include a +0.5 s buffer (both write-through and ETL), and the
cache-hit path calls `process_car_data` **without** `lap_end`. Cached traces
therefore include next-lap samples rescaled into `lap_duration`: roughly 0.5%
time compression and extra distance. Once DNA-1 lands, almost every request
becomes a cache hit, so this would affect most charts. The figure is from code
reading; verify it numerically.

**Fix.** On the cache-hit path, derive `lap_end` = `lap_times.date_start` +
lap duration when `date_start` is available. Otherwise fall back to the first
stored sample's timestamp + lap duration (+ a small tolerance). Pass it to
`process_car_data`.

**Acceptance.** A test feeding the same raw samples through the live path and
the cache path produces identical (or within float tolerance) outputs.
Existing suite and ruff pass.

**Files.** `backend/app/services/compare_service.py`, tests.

---

## DNA-7 (P1): Empty `/car_data` must not mark a session as fetched

**Problem.** Found by the reproduction run after DNA-2. When OpenF1 returns an
empty `/car_data` for a driver who has usable laps, `_process_driver` returns
`(0, 0)` without raising. If that happens for every driver, `fetch-telemetry`
exits 0 with `errors: []`, `laps_stored: 0`, and still stamps
`sessions.telemetry_fetched_at`. `/pipeline/telemetry-status` and `/featured`
`has_telemetry` then report the session as cached while `car_telemetry` is
empty, so every compare goes live. Typical causes: OpenF1 hasn't published
car_data yet, or a silent upstream glitch.

**Fix.** A driver with usable laps but no car_data (or no lap with at least 2
samples) is recorded in `result.errors` with a clear message. That driver's
previous rows are still kept. A driver with no usable laps (e.g. DNS) stays a
non-error. Since `result.errors` is now non-empty, the session isn't stamped
and the CLI exits non-zero.

**Acceptance.** Tests: all-empty car_data → errors non-empty, not stamped; a
driver with no usable laps → not an error. Existing suite and ruff pass.

---

## DNA-8 (P2): Surface OpenF1's 401 reason instead of a generic auth error

**Problem.** During a live F1 session, OpenF1 returns 401 for all
unauthenticated calls, past sessions included, with a JSON `detail` explaining
why ("Live F1 session in progress… restricted to authenticated users until the
session ends"). `src/openf1.py` raises `OpenF1AuthError` with a generic "The
API may now require authentication" message and discards the response body.
The ETL CLI prints a raw traceback, and the pipeline SSE stream shows the same.
Users can't tell "come back after the session" from "the API changed".

**Fix.** Include OpenF1's `detail` (or a truncated body) in the
`OpenF1AuthError` message. Make the ETL CLI (`backend/app/etl/__main__.py`)
report `OpenF1AuthError` as one clear error line with a non-zero exit, not a
traceback. Keep the API's existing 401/`UpstreamError` mapping, carrying the
detail through.

**Acceptance.** Tests: a 401 with a `detail` body puts that text in the raised
error. The CLI prints a one-line error and exits non-zero on `OpenF1AuthError`.
Existing backend and legacy suites and ruff pass.

---

## DNA-6 (Ops): Backfill the dev DB once OpenF1 is reachable

OpenF1 blocks unauthenticated access to all data, including past sessions,
while an F1 session is live (HTTP 401). Once it is open again:

0. Restore the dev DB first (see "Dev DB incident" below).
1. Re-hydrate 2026 Australian GP sessions so `lap_times.date_start` is filled
   (needed by gap-to-leader and DNA-5).
2. `python -m app.etl fetch-telemetry` for sessions 1–5.
3. Spot-check that `/compare` on those sessions makes zero OpenF1 calls.

### Dev DB incident (2026-10-10)

During implementation, two agent worktrees were created from a stale
`origin/main` (d49242c). That base predates the dedicated test DB (56a38bd),
so its test suite seeded and truncated the **dev** database `driver_dna`. The
dev data was replaced by the synthetic seed (72 "Round N YYYY" sessions). A
`pg_dump` taken before any work started has been restored and verified into
`driver_dna_restorecheck` (6 sessions, 3,142 laps, 299 telemetry rows, alembic
0009). It still needs to be swapped in as `driver_dna`.

### DNA-6 outcome (2026-10-10, ~10:40 UTC, real OpenF1)

Run against `driver_dna_restorecheck` (the restored dev data), not the live
`driver_dna`:
- `hydrate --year 2026 --gp "Australian Grand Prix"`: idempotent (same session
  ids 1–5, no duplicates). `lap_times.date_start` is now filled except for the
  untimed lap 1 rows.
- `fetch-telemetry` sessions 1–5: FP1 382, FP2 436, FP3 278, Q 235, R 928
  laps. The Race's whole-session `/car_data` per driver did not time out (70 s
  total). Q's first run hit HTTP 429 for one driver: 21 drivers were stored,
  the session was not stamped, and the CLI exited 1 (DNA-2 working). A rerun
  completed it.
- Live write-through check: `/compare` on R with both fastest laps evicted.
  Call 1 made 3 OpenF1 calls in 2.29 s and the rows were visible from a fresh
  connection. Call 2 made 0 OpenF1 calls in 0.06 s.

The restored, backfilled DB was swapped in as `driver_dna` on 2026-10-10. The
synthetic copy is kept as `driver_dna_clobbered` (safe to drop).
