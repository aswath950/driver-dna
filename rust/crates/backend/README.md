# backend: the Rust web backend

A web server that answers the same REST API as the Python backend
(`backend/`, FastAPI), from the same Postgres database. It runs **beside** the
Python backend, not instead of it: what it has ported it answers itself, and
everything else it forwards to the Python backend. The Next.js app can switch
between the two by changing its API base URL.

## What it serves

| Route | Served by |
| --- | --- |
| `GET /healthz`, `GET /`, `GET /api/v1/_ping` | Rust |
| `GET /api/v1/sessions/{id}/analytics/rolling-pace?window=5` | Rust (`race_engine`) |
| `GET /api/v1/sessions/{id}/analytics/gap-to-leader` | Rust (`race_engine`) |
| `GET /api/v1/sessions/{id}/analytics/undercuts` | Rust (`race_engine`) |
| `GET /api/v1/sessions/{id}/analytics/tyre-degradation` | Rust (`race_engine`) |
| `GET /api/v1/sessions/{id}/compare?driver_a=&driver_b=&channel=` for Speed, Throttle, Brake, RPM, nGear and DRS, when both laps are in the telemetry cache | Rust (`lap_alignment`, with the Plotly figure built by hand) |
| `compare` with TimeDelta or SpeedTimeDelta, or a lap not cached yet | forwarded to Python |
| everything else (sessions, laps, drivers, standings, AI chat, other charts, `/graphql`, `/docs`) | forwarded to Python |

Every response says who answered in an `X-Backend` header: `rust` or
`python-proxy`. Errors use the Python backend's RFC 7807 envelope, request ids
(`X-Request-ID`) and `API-Version` headers work the same, and a forwarded
request keeps its request id.

A lap missing from the telemetry cache is forwarded because the Python
backend then fetches it from OpenF1 and writes it to the cache; this backend
only reads the database.

## Run it

You need the Postgres database the Python backend uses (with its migrations
applied) and, to forward requests, the Python backend running. From `rust/`:

```sh
DATABASE_URL=postgresql://dna:dna@localhost:5432/driver_dna \
PYTHON_BACKEND_URL=http://localhost:8000 \
cargo run -p backend --release
```

It listens on port 8001. To point the web app at it, set in `web/.env.local`:

```sh
API_BASE_INTERNAL=http://localhost:8001
NEXT_PUBLIC_API_BASE=http://localhost:8001
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://dna:dna@localhost:5432/driver_dna` | Postgres. The Python form `postgresql+asyncpg://...` works too. |
| `PORT` | `8001` | Port to listen on (8001 so it can sit next to Python's 8000). |
| `PYTHON_BACKEND_URL` | unset | Where to forward other requests. `http://` only for now. Unset: other routes are 404, and compares that need Python are 503. |
| `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated origins allowed from a browser. |
| `ENV`, `API_VERSION`, `API_TITLE` | `local`, `1.0.0`, `Driver DNA API` | Shown by `/healthz` and `/`. |
| `RUST_LOG` | `info` | Log level. Logs are one JSON line per request. |

## How it's built

| Crate | Why |
| --- | --- |
| [axum](https://docs.rs/axum) | Tokio's own web framework. Handlers are plain async functions, and middleware is `tower`, which the CORS layer and the request-id, error-envelope and logging functions plug into. |
| [sqlx](https://docs.rs/sqlx) | Async Postgres without an ORM: plain SQL mapped onto structs. The queries are checked at run time, so building needs no database. |
| [reqwest](https://docs.rs/reqwest) | Streams forwarded requests to the Python backend and back, so the AI chat's server-sent events still arrive as they are written. |
| [tokio](https://docs.rs/tokio) | The async runtime. The race analysis runs on its blocking pool, so a long computation doesn't hold up other requests. |

The modules:

* `routes`: the handlers, one per route.
* `analytics`: database rows to `RaceAnalyser` and back (port of
  `app/services/analytics_service.py`). Rebuilds stints from compound changes
  and positions from lap completion times, as Python does.
* `compare`: the cache-hit path of `compare_service.build_compare_payload`.
* `figure`: the Plotly figure JSON of the channel chart
  (`telemetry_compute.build_channel_figure`), including Plotly 6's base64
  typed arrays and its default template (`assets/plotly_template.json`,
  written by `scripts/plotly_template.py`).
* `color`: team colours and the complementary colour for teammates (a port of
  Python's `colorsys`).
* `proxy`: forwarding to the Python backend.
* `error`, `middleware`, `config`, `db`: the envelope, headers, settings and
  SQL.

## How it's checked

`cargo test -p backend` runs the unit tests (no database needed).

`scripts/backend_parity.py` checks the whole server against the Python
backend: it seeds a Postgres database with a made-up 6-driver, 30-lap race
(pit stops, a retirement, missing lap times and compounds, telemetry for four
drivers' fastest laps), starts both backends on it and sends 57 requests to
each. Status codes, bodies (parsed JSON, every value equal, figures included)
and the contract headers must match. It also starts the Rust backend without a
Python backend and checks the 404s and 503s it gives then. CI runs it on every
change to `rust/` or the Python backend.

```sh
cd rust
cargo build -p backend
python scripts/backend_parity.py --rust-bin target/debug/driver-dna-backend
```

## Known differences and limits

* **422 messages.** A bad parameter gets the same status and error type, but
  the `detail` text is axum's, not FastAPI's validation report.
* **Figure JSON text.** The compare figure is the same figure, but its JSON
  text differs in key order and in how some floats are written (`1e-05` vs
  `1e-5`). Plotly.js reads both the same way.
* **Not ported yet:** the TimeDelta, SpeedTimeDelta, sector-times, track-map,
  ghost-lap and corner-performance charts, the GraphQL API, the AI endpoints
  and the pipeline jobs. These are forwarded.
* **Ties.** When two drivers complete a lap at the same microsecond, Rust
  orders them by car number; Python's order is not defined.
* **Real data.** Checked on made-up data only: the cloud machines this was
  built on can't reach OpenF1, so there was no real session to load.
