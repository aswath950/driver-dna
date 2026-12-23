# Driver DNA in Rust

A Rust version of parts of Driver DNA, built alongside the Python code. The
Python app stays as it is; each module here is a port that is checked against
the Python original.

## What's here

| Crate | Ports | Status |
| --- | --- | --- |
| [`lap_alignment`](crates/lap_alignment) | `src/lap_alignment.py` | Done, matches Python bit for bit on the golden cases |
| [`circuit_venues`](crates/circuit_venues) | `src/circuit_venues.py` | Done, same answers on 782 golden cases (real `data/circuits.json`) |
| [`openf1`](crates/openf1) | `src/openf1.py` | Done, same requests, retries and rows on 49 golden calls (made-up responses) |
| [`race_engine`](crates/race_engine) | `src/race_engine.py` | Done, matches Python bit for bit on a synthetic race (17,482 values) |
| [`f1_time`](crates/f1_time) | (shared) | The `Timestamp` type every crate uses, with ISO 8601 parsing |
| [`backend`](crates/backend) | `backend/` (FastAPI), race analysis and lap comparison routes | Serves the 4 race analysis routes and the compare chart; same answers as Python on 57 requests over a made-up race. Forwards everything else to Python |

How the crates depend on each other:

```text
f1_time  <-  lap_alignment
         <-  openf1          (HTTP via ureq)
         <-  race_engine
circuit_venues               (stands alone; reads data/circuits.json)

lap_alignment, race_engine  <-  backend   (axum web server over Postgres)
```

### backend

A web server that answers the Python backend's REST API from the same
Postgres database and runs beside it. It serves the race analysis routes and
the lap comparison chart itself and forwards every other request to the
Python backend, so the Next.js app can point at it by changing its API base
URL. See [crates/backend/README.md](crates/backend/README.md) for how to run
it and what it serves.

### lap_alignment

Places a lap's telemetry samples along the lap, so two laps can be compared at
the same point on track. Its public API mirrors the Python one:

| Python | Rust |
| --- | --- |
| `refine_lap_start(laps, lap_number)` | `refine_lap_start(&[LapRecord], u32)` |
| `lap_positions(dates, speed_kmh, ...)` | `lap_positions(&[Option<Timestamp>], &[f64], &LapTiming, Option<[f64; 2]>)` |
| `resample_lap(car, ...)` | `resample_lap(&CarData, n_points, &[&str], &LapTiming, Option<[f64; 2]>)` |
| `resample_laps(laps, ...)` | `resample_laps(&[LapInput], n_points, &[&str], Option<[f64; 2]>)` |

Where Python takes a pandas DataFrame, Rust takes small typed structs:
timestamps are `Timestamp` (microseconds since 1970, UTC), missing values are
`None` (or NaN for float columns, as in pandas), and the sector times and
fractions are fixed-size arrays so a wrong count can't compile.

### circuit_venues

Resolves a session to its `data/circuits.json` entry by venue key, then by
meeting name (with OpenF1's name aliases). The map keeps the file's order
(`IndexMap`), because the first entry with a matching key wins, as in Python.

| Python | Rust |
| --- | --- |
| `load_circuits(path=None)` | `load_circuits(Option<&Path>) -> Result<Circuits, LoadError>` |
| `coerce_circuit_key(value)` | `coerce_circuit_key(&serde_json::Value) -> Option<i64>` |
| `canonical_circuit_name(name)` | `canonical_circuit_name(Option<&str>) -> Option<&str>` |
| `resolve_circuit_name(circuits, circuit_key=, meeting_name=)` | `resolve_circuit_name(&Circuits, Option<i64>, Option<&str>) -> Option<String>` |
| `circuit_locations(circuits, name)` | `circuit_locations(&Circuits, Option<&str>) -> BTreeSet<String>` |

### openf1

The OpenF1 REST client. Each endpoint returns a `Vec` of typed rows (`Lap`,
`Stint`, `CarSample`, `PositionSample`, `SessionResult`, `LocationSample`,
`Driver`, `Session`); fields OpenF1 may leave out are `Option`s, and fields the
struct doesn't name are kept in its `extra` map.

* **Historical or live is a type.** `OpenF1Client::historical()` has no
  `get_live_*` methods at all, so calling one on the wrong client is a compile
  error rather than Python's run-time `RuntimeError`.
* **Same failure handling.** 3 attempts with 2 s and 4 s backoff, a 404 read as
  "no data", a 401 returned at once with OpenF1's own reason, and `strict(true)`
  turning exhausted retries into `OpenF1Error::Unavailable` instead of an empty
  result.
* **Testable without the network.** HTTP goes through the `Transport` trait
  (`UreqTransport` by default); tests plug in canned responses and a no-op
  backoff sleep.

### race_engine

`RaceAnalyser` (rolling pace, gap to leader, undercut and overcut detection,
finishing-order projection, tyre degradation, pace summary), `lap_end_times`,
and the standalone functions (`compute_pace_summary`, `rolling_pace`,
`stint_degradation`, `detect_undercut_windows`, `project_finishing_order`).
Results that Python returns as DataFrames indexed by lap with one column per
driver come back as a `LapGrid`.

To match Python *bit for bit*, `src/numeric.rs` adds numbers in the order NumPy
and pandas do: NumPy's pairwise summation, pandas' Kahan-compensated groupby
mean and rolling mean, Welford's variance for `std`, and both Python's
`round()` and NumPy's `round` (they differ: `round(2.675, 2)` is 2.67).

## Build and test

You need Rust 1.85 or newer ([rustup.rs](https://rustup.rs)). From this folder:

```sh
cargo build            # compile
cargo test             # unit tests, golden tests and doc examples
cargo test -- --nocapture   # also print how closely Rust matches Python
cargo clippy --all-targets  # lints
cargo doc --open       # browse the API docs
```

`cargo test` needs no Python: the golden fixtures are committed.

## Golden tests

Each crate has a `tests/golden.rs` that replays fixtures written by a Python
script under `scripts/`. The script runs the original Python module on fixed,
seeded inputs and saves inputs and outputs as JSON; the Rust test runs the
port on the same inputs and compares.

| Crate | Generator | Inputs | Match |
| --- | --- | --- | --- |
| `lap_alignment` | `generate_golden.py` | synthetic laps on a made-up circuit | floats within 1e-9 (in practice bit for bit) |
| `circuit_venues` | `golden_circuit_venues.py` | the real `data/circuits.json` plus small hand-made maps | exact |
| `openf1` | `golden_openf1.py` | 42 scenarios of made-up OpenF1 responses, errors and timeouts | same requests, sleeps, rows, errors, watermarks |
| `race_engine` | `golden_race_engine.py` | a seeded 20-driver, 52-lap race in five input shapes, plus edge cases | bit for bit |

`cargo test` needs no Python: the fixtures are committed. After changing one
of the Python modules, regenerate its fixtures from the repo root (needs numpy,
pandas and, for openf1, requests) and rerun the tests:

```sh
python rust/scripts/golden_race_engine.py      # or another generator
cd rust && cargo test
```

CI (`.github/workflows/rust-ci.yml`) runs every generator with `--check`, so
it fails if a committed fixture no longer matches its Python module, then runs
`cargo fmt`, `cargo clippy` and `cargo test`. A second job checks the web
backend against the Python backend on a Postgres database
(`scripts/backend_parity.py`).

### lap_alignment cases

The samples are synthetic, seeded laps: a made-up circuit with straights and
slow corners, sampled like OpenF1's car_data (~3.7 Hz with jitter and ~1.2 s
gaps), using Albert Park's sector fractions. They also cover the edge cases from
the Python unit tests: a car stopped mid lap, duplicate and missing timestamps,
NaN values, sector times that don't add up, sector fractions that would stretch
a sector too far, mixed anchoring across laps, pit stops breaking the lap start
chain, and laps with no usable data. Each float must match within
`1e-9 + 1e-9 × |python value|`.

## What isn't checked yet

* **Real OpenF1 data.** The cloud sessions these ports were built in can't
  reach api.openf1.org, so every test uses synthetic or made-up data shaped
  like OpenF1's. `crates/openf1/tests/live_api.rs` is a smoke test against the
  real API, ignored by default; run it on a machine with internet access:
  `cargo test -p openf1 --test live_api -- --ignored --nocapture`.
* **Ties.** Python sorts lap times, medians and projected totals with an
  unstable sort, so when two are exactly equal their order isn't defined. Rust
  sorts stably. The race fixtures avoid exact ties.

## Where Rust deliberately differs

* **Dates without a fraction of a second.** `pd.to_datetime` without a
  `format` guesses the format from the first date in a column and turns every
  date written differently into NaT. OpenF1 drops the fraction when it is zero
  (`...T09:35:51+00:00`), so after a date like `...T09:30:47.199000+00:00` such
  a date is silently lost in Python (car data, positions, locations, session
  times). The Rust client parses each date on its own and keeps it. The openf1
  golden test lists these cells and checks Rust's value there.
* **Inputs Python can't handle.** Where the Python code would raise (a meeting
  without a `meeting_key`, a stint with no `tyre_age_at_start`, an empty laps
  frame in the standalone `project_finishing_order`, a position report without
  a date), Rust carries on (no sessions, age 0, empty result, report skipped).
* **Out of range.** `coerce_circuit_key` gives `None` for a float beyond the
  `i64` range, where Python returns a big integer.
* **Unused argument.** The standalone `project_finishing_order` drops Python's
  `position` argument, which it never reads.

## Python behaviour kept as it is

These look like bugs in the Python code; the port reproduces them so the two
stay comparable, and they are worth fixing in both:

* The live lap and stint polls read their watermark from a `date` field that
  OpenF1's laps and stints don't have, so every poll returns everything. The
  watermark is also sent as `date_gt`, while OpenF1's filters are written
  `date>`.
* Time-stamped positions are only matched to laps when the laps carry a `date`
  (completion time), which OpenF1's `/laps` doesn't. Given raw OpenF1 frames,
  as the Streamlit app passes them, `detect_undercuts` finds nothing. (The
  FastAPI backend avoids this by building one position row per lap.)
* `detect_undercut_windows` reads tyre age from the laps, which OpenF1's laps
  don't carry, so with real frames it finds no windows.
