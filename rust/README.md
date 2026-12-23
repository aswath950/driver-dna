# Driver DNA in Rust

A Rust version of parts of Driver DNA, built alongside the Python code. The
Python app stays as it is; each module here is a port that is checked against
the Python original.

## What's here

| Crate | Ports | Status |
| --- | --- | --- |
| [`lap_alignment`](crates/lap_alignment) | `src/lap_alignment.py` | Done, matches Python bit for bit on the golden cases |

`lap_alignment` places a lap's telemetry samples along the lap, so two laps can
be compared at the same point on track. Its public API mirrors the Python one:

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

`scripts/generate_golden.py` runs the Python `src/lap_alignment.py` on a fixed
set of sample laps and saves the inputs and Python's outputs to
`crates/lap_alignment/tests/golden/lap_alignment.json`. `tests/golden.rs`
replays every case through the Rust code.

The samples are synthetic, seeded laps: a made-up circuit with straights and
slow corners, sampled like OpenF1's car_data (~3.7 Hz with jitter and ~1.2 s
gaps), using Albert Park's sector fractions. They also cover the edge cases from
the Python unit tests: a car stopped mid lap, duplicate and missing timestamps,
NaN values, sector times that don't add up, sector fractions that would stretch
a sector too far, mixed anchoring across laps, pit stops breaking the lap start
chain, and laps with no usable data.

Each float must match within `1e-9 + 1e-9 × |python value|`; NaN, "no result",
the anchored flag and lap start timestamps must match exactly. In practice every
value matches bit for bit.

After changing `src/lap_alignment.py`, regenerate the fixtures from the repo
root (needs numpy and pandas) and rerun the tests:

```sh
python rust/scripts/generate_golden.py
cd rust && cargo test
```

CI (`.github/workflows/rust-ci.yml`) runs the generator with `--check`, so it
fails if the committed fixtures no longer match the Python module, then runs
`cargo fmt`, `cargo clippy` and `cargo test`.
