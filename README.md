# Driver DNA — F1 Telemetry Platform

> A full-stack F1 analytics platform built end-to-end by one engineer.
> The Next.js 14 dashboard compares telemetry and replays two drivers' fastest
> laps, backed by FastAPI, GraphQL, and a Postgres telemetry cache. The repo
> includes five agentic-AI patterns, an XGBoost classifier with SHAP
> explainability in Streamlit, idempotent ETL, and five CI workflows.
> Built as a portfolio for full-stack and agentic-AI engineering.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![GraphQL](https://img.shields.io/badge/Strawberry-GraphQL-FF66B3?logo=graphql&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-000?logo=next.js&logoColor=white)
![Postgres](https://img.shields.io/badge/Postgres-16-336791?logo=postgresql&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?logo=openai&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/GitHub_Actions-5_workflows-2088FF?logo=githubactions&logoColor=white)

**What's in the box**

1. **AI / ML** — XGBoost driver classifier, SHAP explainability, five distinct
   agentic-LLM patterns (Reflexion, RAG, structured output, single-shot XAI
   narration, SSE-streamed ReAct chat).
2. **Backend** — Postgres + FastAPI REST (`/api/v1` with RFC 7807 errors,
   opaque cursor pagination, OpenAPI 3.1) co-hosted with Strawberry GraphQL
   (`/graphql` with N+1-killing DataLoaders).
3. **Frontend** — Next.js 14 App Router web client with interactive telemetry,
   Ghost Lap Replay, and SSE chat. The standalone Streamlit dashboard shares
   Python code with the FastAPI backend.
4. **Telemetry cache** — Raw car telemetry stored per lap in Postgres as
   columnar JSONB, then reused by comparison, corner analysis, and replay.

---

## At a glance

- **9** Alembic migrations · **14** application tables · **18** secondary indexes (10
  query-path + 8 unique-constraint)
- **38** production REST operations under `/api/v1`
  — 10 reads · 10 analytics · 5 AI · 4 me · 8 pipeline · 1 featured
- **GraphQL** schema with 12 query fields + 9 object types + 2 enums + per-request DataLoaders
- **5 agentic-AI patterns** — Reflexion · RAG · Structured Output ·
  Single-shot XAI · SSE-streamed ReAct
- **3 test suites** — backend pytest, shared Python and Streamlit pytest, web Vitest
- **5 GitHub Actions** workflows (legacy CI · backend CI · web CI ·
  Docker build → GHCR · offline LLM eval)
- **4 documented deploy paths** — local dev · Vercel+Railway · self-host VPS · Streamlit Cloud

**Quick links** · [Dashboard previews](#dashboard-previews) ·
[Skills demonstrated](#skills-demonstrated) ·
[Architecture](#architecture) · [Feature tour](#feature-tour) ·
[Get Started](#get-started) · [Deployment](#deployment) · [Testing](#testing)

---

## Dashboard previews

Both views use George Russell and Lando Norris's fastest laps from 2026
Australian Grand Prix qualifying, served from the local Postgres telemetry cache.

### Race Dashboard — fastest-lap telemetry comparison

Select two drivers and a channel. **Speed + Time Delta** stacks the speed traces
above the cumulative gap on the same lap-distance axis. **Ghost lap replay**
opens the same driver pair in the replay dashboard.

![Race Dashboard comparing Russell and Norris with speed traces and a cumulative time delta chart](docs/images/race-telemetry.png)

### Ghost Lap Replay — Cockpit + Analyst

Scrub the lap to follow both cars, their sector splits and cockpit gauges, and
the mini-sector winners on the track map. The lower traces update their playheads
with the replay. Broadcast and Story use the same paired telemetry, and **Share
clip** exports a vertical video or PNG.

![Ghost Lap Replay paused during Russell versus Norris, with two cockpits, a track dominance map, transport controls, and telemetry traces](docs/images/ghost-lap-cockpit.png)

---

## Get Started

The web app needs Next.js, FastAPI, and PostgreSQL. pgAdmin, the metrics stack,
and Streamlit can run alongside them.

### Prerequisites

| Tool | Version | Why |
|---|---|---|
| Python | 3.13 | Backend + legacy `src/` |
| Node.js | 22+ for pnpm 11. Web CI uses Node 20 with npm | Next.js 14 |
| Docker + Compose v2 | Installed and running | Postgres · optional pgAdmin and metrics stack |
| npm | Bundled with Node.js | Installs the web dependencies from the committed lockfile |
| `psql` and `jq` | Optional | Inspect Postgres and format smoke-check output |

### First-time setup

From the repository root, create the backend virtual environment and install
the web dependencies before running migrations.

```bash
python3.13 -m venv backend/.venv
backend/.venv/bin/python -m pip install -e './backend[dev]'
test -f backend/.env || cp backend/.env.example backend/.env
test -f web/.env.local || cp web/.env.example web/.env.local
(cd web && npm ci)
```

Set `OPENAI_API_KEY` in `backend/.env` to enable AI calls. The telemetry
and replay views use Postgres and fetch missing samples from OpenF1.
Set `PIPELINE_ADMIN_TOKEN` to enable the job buttons on the Pipeline page.
Both env templates target localhost.
The Makefile web targets use pnpm 11.5.0 and the committed pnpm lockfile.

### Three-terminal local dev

#### Terminal 1 — PostgreSQL and migrations

```bash
docker compose up -d --wait postgres
(cd backend && .venv/bin/alembic upgrade head)
```

PostgreSQL listens on port 5432. Re-run the Alembic command after pulling
migration changes. `make migrate` also attempts to seed FastF1 corners for
circuits already in the database.

To load a first weekend with qualifying for the dashboard preview, run from
the repository root:

```bash
make hydrate YEAR=2026 GP='Australian Grand Prix' SESSION=Q
```

For a race and standings, hydrate `SESSION=R` too, then run
`make refresh-stats SEASON=2026`. To seed the default set of race sessions,
run `bash backend/scripts/hydrate_initial_data.sh` from the repository root.
Hydration reads OpenF1 and attempts to seed missing corners from FastF1.
Use `make db` to also start pgAdmin at <http://localhost:5050>, then set up a
connection using host `postgres`, port `5432`, and the local Compose credentials.

#### Terminal 2 — FastAPI Backend

```bash
cd backend
.venv/bin/python -m uvicorn app.main:app --reload --reload-include='*.env' --port 8000
```

Confirm the server is up:

```bash
curl -fsS http://localhost:8000/healthz
# {"status":"ok","env":"local","version":"1.0.0","db":"ok"}
```

The probe queries PostgreSQL and returns HTTP 503 with `status: "unavailable"`
and `db: "error"` if it cannot connect. Swagger UI is at
<http://localhost:8000/docs>.

#### Terminal 3 — Next.js Web

```bash
cd web
npm run dev
```

The web app is ready at `http://localhost:3000`.

#### Smoke-check after startup

```bash
curl -fsS http://localhost:8000/healthz
curl -fsS http://localhost:8000/api/v1/seasons | jq '.data[].year'
```

Then in the browser:

- <http://localhost:3000> shows the featured session, calendar, and standings
  as data becomes available.
- <http://localhost:3000/race> lets you select a year, Grand Prix, and loaded
  session. Open **Ghost lap replay** from the fastest-lap comparison after
  selecting two drivers.
- <http://localhost:3000/pipeline> provides session hydration and telemetry
  prefetch. Paste the configured pipeline admin token into **Admin token**
  and click **Verify** before starting a job.

#### (Optional) Terminal 4 — legacy Streamlit

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py  # http://localhost:8501
```

#### (Optional) Metrics dashboard — Prometheus + Grafana

A time-series monitoring stack for the Postgres container, kept behind a
docker-compose `monitoring` profile so it stays out of the default `up`:

```bash
make monitoring
```

Pipeline: `postgres → postgres_exporter (:9187) → Prometheus (:9090) → Grafana (:3001)`.
Open `http://localhost:3001` (login `admin` / `admin`; anonymous viewing is also
enabled for local dev) → **Dashboards → DriverDNA · PostgreSQL**. The datasource
and dashboard are auto-provisioned from [monitoring/](monitoring/) — nothing to
click. The dashboard tracks connections, transactions/sec (commits vs. rollbacks),
cache-hit ratio, tuple throughput, deadlocks, and database size. Stop it with
`make monitoring-down`.

This complements pgAdmin rather than replacing it: Grafana graphs trends over
time; pgAdmin browses rows and runs ad-hoc SQL.

### One-command alternative — Makefile

The repo root [Makefile](Makefile) wraps the common commands. After first-time
setup and migrations, `make dev` starts PostgreSQL, pgAdmin, the API, and
the web server. The web targets expect pnpm 11 on PATH.

```bash
make dev             # start the local stack with existing dependencies and schema

# Or bring up pieces individually:
make db              # docker compose up -d postgres pgadmin (:5432 + :5050)
make backend-install # create backend/.venv and install backend dependencies
make backend         # uvicorn dev server on :8000
make backend-test    # full pytest suite
make migrate         # alembic upgrade head + seed circuit corners (YEAR= optional)
make seed-circuits   # upsert circuit x/y geometry from data/circuits.json
make seed-corners    # seed FastF1 corner data (YEAR= optional preferred year)
make refresh-stats SEASON=2024          # recompute driver_stats aggregates
make fetch-telemetry SESSION_ID=73      # pre-warm telemetry cache for a session
make hydrate YEAR=2024 GP='Monaco Grand Prix' SESSION=R
make web-install     # pnpm install in web/
make web             # next dev on :3000
make web-typecheck   # tsc --noEmit
make monitoring      # Prometheus + postgres_exporter + Grafana (:3001)
make monitoring-down # stop the metrics stack
```

### Env vars reference

| File | Var | Default | Purpose |
|---|---|---|---|
| `backend/.env` | `DATABASE_URL` | `postgresql+asyncpg://dna:dna@localhost:5432/driver_dna` | App (asyncpg) |
| `backend/.env` | `DATABASE_URL_SYNC` | `postgresql+psycopg://dna:dna@localhost:5432/driver_dna` | Alembic (sync) |
| _env only_ | `TEST_DATABASE_URL` · `TEST_DATABASE_URL_SYNC` | the two above with a `_test` suffix on the DB name | Where `pytest` runs. Auto-created and migrated; never the dev DB (the suite truncates) |
| `backend/.env` | `OPENAI_API_KEY` | _empty_ | Required for `/api/v1/ai/*` |
| `backend/.env` | `OPENF1_BASE_URL` | `https://api.openf1.org/v1` | Base URL for the Pipeline Grand Prix schedule endpoint |
| `backend/.env` | `CORS_ORIGINS` | `http://localhost:3000` | Comma-separated list of exact browser origins, including the production and any preview URLs |
| `backend/.env` | `COOKIE_SECRET` | `dev-secret-change-me` | Reserved for future cookie signing |
| `backend/.env` | `RATE_LIMIT_PER_MIN` | `10` | AI requests per client IP per minute on `/api/v1/ai/*` → 429 + `Retry-After` (`0` disables) |
| `backend/.env` | `AI_DAILY_BUDGET_USD` | `2.0` | Pauses `/api/v1/ai/*` (503) once the last 24h of OpenAI spend in `llm_audit` reaches it (`0` disables) |
| `backend/.env` | `TRUSTED_PROXY_IP_HEADER` | _empty_ | Client IP header supplied by your reverse proxy for rate limiting. Leave empty for direct connections |
| `backend/.env` | `PIPELINE_ADMIN_TOKEN` | _empty_ | Enables the pipeline job routes (hydrate · fetch-telemetry · train); send it as `X-Admin-Token`. Empty = those routes return 404 |
| `backend/.env` | `PIPELINE_JOB_TIMEOUT_S` · `PIPELINE_LOCK_PATH` | `3600` · temp directory lock | Maximum duration and shared lock file for admin jobs |
| `backend/.env` | `ENV` | `local` | `local` / `preview` / `prod` (toggles cookie attrs) |
| `web/.env.local` | `NEXT_PUBLIC_API_BASE` | `http://localhost:8000` | Browser-visible API URL (SSE chat) |
| `web/.env.local` | `API_BASE_INTERNAL` | `http://localhost:8000` | Server-side RSC fetch URL |
| `web/.env.local` | `NEXT_PUBLIC_GRAPHQL_URL` | `http://localhost:8000/graphql` | Public GraphQL endpoint for clients. The Next.js app uses REST |
| `web/.env.local` | `FEATURE_RADAR` · `FEATURE_MYSTERY_DRIVER` · `FEATURE_RACE` · `FEATURE_PIPELINE` | _unset_ | One operator switch per top-level section. Set to `FALSE` to hide a section from the nav and block its routes; shown unless `FALSE` (unset/`TRUE` = shown). Server-side, read at runtime (takes effect at deploy/boot — no rebuild). |

### Smoke-check checklist

Run these from a terminal after starting the services. The seasons and standings
responses can be empty until you hydrate data and refresh stats.

```bash
# 1. Backend up?
curl -fsS http://localhost:8000/healthz

# 2. v1 endpoint live + envelope working?
curl -fsS http://localhost:8000/api/v1/seasons | jq '.data | length'

# 3. GraphQL alive?
curl -fsS http://localhost:8000/graphql \
  -H 'Content-Type: application/json' \
  -d '{"query":"{ seasons(first:3) { year } }"}'

# 4. Standings populated?
curl -fsS 'http://localhost:8000/api/v1/standings?season=2026' | jq '.[0].driver.code'

# 5. Cookie issued?
curl -is localhost:8000/api/v1/me | grep -i set-cookie        # dna_sid=...

# 6. Telemetry cache status. Use the ID from the loaded session's URL.
SESSION_ID=4
curl -fsS "http://localhost:8000/api/v1/pipeline/telemetry-status?session_id=${SESSION_ID}"
# fetched_at is an ISO timestamp or null
```

Then in the browser:

- <http://localhost:3000> — landing should list event cards
- <http://localhost:3000/race> — select a loaded session to open its leaderboard
  and fastest-lap comparison
- <http://localhost:3000/pipeline> — Pipeline admin: hydrate, fetch telemetry, train (needs `PIPELINE_ADMIN_TOKEN`)
- <http://localhost:8000/docs> — Swagger UI for every endpoint
- <http://localhost:8000/graphql> — GraphiQL (local only)
- <http://localhost:5050> — pgAdmin (login: `admin@example.com` / `admin`; add server with host `postgres`, port `5432`, user/pass `dna`)
- <http://localhost:3001> — Grafana metrics dashboard (login `admin` / `admin`; requires `make monitoring`)
- <http://localhost:9090> — Prometheus (requires `make monitoring`)

---

## Skills demonstrated

A reading guide for reviewers — where each engineering competency lives
in the code. Every claim links to the file that proves it.

### Backend engineering — Python, async, API design

- **Async Python request path** — FastAPI + SQLAlchemy 2.0 async +
  asyncpg. Blocking OpenF1 requests run off the event loop, and the
  Pipeline executes ETL in subprocesses —
  [backend/app/main.py](backend/app/main.py),
  [backend/app/db/session.py](backend/app/db/session.py)
- **REST contract design** — RFC 7807 `application/problem+json` error
  envelope, opaque base64url cursor pagination, `X-Request-ID` tracing,
  `API-Version` header, OpenAPI 3.1 spec —
  [backend/app/core/errors.py](backend/app/core/errors.py) ·
  [pagination.py](backend/app/core/pagination.py) ·
  [middleware.py](backend/app/core/middleware.py)
- **GraphQL co-existing with REST** — Strawberry on the same FastAPI
  app; per-request DataLoaders prevent N+1; both surfaces reuse one
  repository layer (zero duplicate SQL) — [backend/app/graphql/](backend/app/graphql/) ·
  [backend/app/db/repositories/](backend/app/db/repositories/)
- **Domain-driven layout** — routers (HTTP) → schemas (Pydantic) →
  services (business logic) → repositories (SQL) — each layer mockable
  in isolation
- **Shared Python library across three frontends** — Streamlit,
  FastAPI, and MCP server import the same `src/` modules; one bugfix
  benefits all — [backend/app/__init__.py](backend/app/__init__.py)
  wires `sys.path` centrally

### Database engineering — Postgres, modelling, performance

- **Postgres schema** — 14 application tables, 3 enum types, 18 secondary
  indexes (10 query-path + 8 unique-constraint), pgcrypto
  UUID defaults; JSONB used for telemetry samples, saved-analysis
  payloads, and circuit corner geometry —
  [backend/app/db/models.py](backend/app/db/models.py)
- **Index strategy designed from `EXPLAIN`** — a **partial** index on
  the pit-lap predicate (`WHERE is_pit_in OR is_pit_out`); a covering
  composite index on leaderboard ordering —
  [backend/alembic/versions/0002_indexes.py](backend/alembic/versions/0002_indexes.py)
- **Idempotent real-data ETL** — hydrates season → circuit → event →
  teams → drivers → sessions → laps → results from OpenF1 data in
  one transaction via `INSERT ... ON CONFLICT DO UPDATE`. Re-runs can
  refresh data and backfill timings without duplicating session rows —
  [backend/app/etl/hydrate_session.py](backend/app/etl/hydrate_session.py)
- **9 reversible Alembic migrations** — every migration must apply on
  a fresh Postgres service container in CI; ENUM duplication trap
  documented in the migration runbook — [backend/alembic/versions/](backend/alembic/versions/)
- **JSONB for columnar telemetry** — parallel sample arrays
  (`speed[]`, `throttle[]`, …) reconstructed into a DataFrame in one read —
  [backend/app/services/telemetry_compute.py](backend/app/services/telemetry_compute.py)

### Frontend engineering — TypeScript, React, streaming

- **Next.js 14 App Router** — RSC-first for SEO and low-JS landing
  pages; client islands only where they earn it (Plotly, SSE chat) —
  [web/app/](web/app/)
- **Typed API clients** — TypeScript `strict: true` and `tsc --noEmit` in CI.
  Most contracts come from `openapi-typescript`. Ghost Lap uses a TypeScript
  mirror of the backend payload —
  [web/lib/api-types.ts](web/lib/api-types.ts) · [Ghost Lap types](web/lib/ghost/types.ts)
- **Streaming UI** — native `fetch` `ReadableStream` consumes
  SSE-framed events (`token`, `tool_call`, `tool_result`, `done`,
  `error`); tool decisions and tokens render live —
  [web/components/chat/RaceChatStream.tsx](web/components/chat/RaceChatStream.tsx)
- **Anonymous-session cookie forwarding** — RSC server fetches
  propagate `dna_sid` so server-rendered pages still attribute to the
  visitor's session — [web/lib/api.ts](web/lib/api.ts)
- **Bundle discipline** — Plotly is lazy-loaded with `next/dynamic` where the
  analytical charts need it.

### Agentic AI — five distinct patterns, observable, evaluated

- **Five LLM patterns shipped** — Reflexion (analyst → critic →
  conditional revise) · RAG without a vector DB · Structured Output
  (JSON-mode + schema validate) · single-shot XAI narration · ReAct
  with SSE tool-use streaming —
  [backend/app/llm/services.py](backend/app/llm/services.py) ·
  [backend/app/llm/race_chat.py](backend/app/llm/race_chat.py)
- **Tool-use ReAct loop** — `MAX_ROUNDS=3 × MAX_TOOLS_PER_ROUND=3`,
  schema-validated tool args, streamed back over SSE event types
  `token`/`tool_call`/`tool_result`/`done`/`error` —
  [backend/app/llm/sse.py](backend/app/llm/sse.py)
- **LLM observability + cost tracking** — the backend records each model call in
  `llm_audit` row with input/output tokens, latency, USD cost
  (gpt-4o-mini price table applied at insert), feature name, and the
  originating `user_session_id` — [backend/app/llm/audit.py](backend/app/llm/audit.py)
- **LLM evaluations** — offline RAG self-match, retrieval margin, and cost
  reporting. Live evals for Report Card and Reflexion run with `--live`
  and an OpenAI key. [Evaluation script](src/eval_llm.py) ·
  [Offline CI workflow](.github/workflows/eval.yml)
- **MCP server** — 4 stdio tools (`list_sessions`, `list_drivers`,
  `get_fastest_lap_data`, `get_channel_comparison`) exposed to any
  MCP-compatible host (Claude Desktop, MCP Inspector) — [mcp/server.py](mcp/server.py)
- **Per-client rate limit + daily spend cap on AI endpoints** — keyed on
  client IP (anonymous sessions are free to mint, so never on the cookie),
  plus a 24h USD budget checked against `llm_audit` —
  [backend/app/core/ratelimit.py](backend/app/core/ratelimit.py)

### ML engineering

- **XGBoost driver classifier** with telemetry-derived features
  (rolling pace, sector deltas, braking points) —
  [src/model.py](src/model.py) · [src/features.py](src/features.py)
- **SHAP explainability** narrated by the XAI LLM into plain English
  with the top-3 contributing features per prediction
- **5-fold stratified CV** with metrics persisted to
  `models/metrics.json` and served via `GET /api/v1/pipeline/model-metrics`
- **Reproducible pipeline** — `python src/pipeline.py` regenerates
  features from a FastF1 cache; `python src/model.py` retrains; the
  Pipeline admin page triggers training over SSE with live logs

### Performance & caching

- **Postgres-backed telemetry cache** — the compare service commits
  best-effort write-through on cache misses. The prefetch CLI can fill a
  session in advance, with progress streamed from the Pipeline admin page —
  [backend/app/services/telemetry_compute.py](backend/app/services/telemetry_compute.py)
- **N+1 regression guard** — SQLAlchemy `before_cursor_execute` event
  listener counts SELECTs per request; CI fails if a nested GraphQL
  query over 20 rows exceeds 10 SQL statements —
  [backend/tests/graphql/test_schema.py](backend/tests/graphql/test_schema.py)
- **Cursor pagination over offset** — stable order, no
  `OFFSET 1_000_000` slowdowns at scale

### Testing strategy

- **Three automated suites** — backend pytest, shared Python and Streamlit
  pytest, plus web Vitest covering SSE, routing, and Ghost Lap replay logic.
- **Mocking without flakes** — OpenAI is mocked via a queue-fake
  fixture (tests enqueue canned responses including streaming
  chunks); OpenF1 is replayed from a recorded snapshot or mocked via
  `responses`, and a socket guard fails any test that reaches past the test
  DB — zero network in tests
- **Per-test `NullPool` engine override** — solves the "Event loop is
  closed" pool-reuse bug that breaks naïve async FastAPI tests —
  [backend/tests/api/conftest.py](backend/tests/api/conftest.py)
- **Contract tests** — RFC 7807 envelope shape, cursor round-trip
  + 100-int walk, OpenAPI 3.1 conformance asserted in CI —
  [backend/tests/test_contracts.py](backend/tests/test_contracts.py) ·
  [test_openapi.py](backend/tests/test_openapi.py)
- **Idempotency proven** — `test_hydrate_is_idempotent` runs the ETL
  twice and asserts identical row counts and contents

### DevOps & CI

- **Five GitHub Actions workflows**, each path-filtered or
  event-scoped — legacy [ci.yml](.github/workflows/ci.yml),
  [backend-ci.yml](.github/workflows/backend-ci.yml),
  [web-ci.yml](.github/workflows/web-ci.yml),
  [docker.yml](.github/workflows/docker.yml),
  [eval.yml](.github/workflows/eval.yml)
- **Postgres service container in CI** — `alembic upgrade head` must
  succeed on a fresh DB on every push
- **OpenAPI version check** — backend CI checks that the generated spec
  uses OpenAPI 3.1.
- **Multi-stage Docker build**, image published to GHCR on `main` —
  [Dockerfile](Dockerfile) · [.github/workflows/docker.yml](.github/workflows/docker.yml)
- **Four documented deploy paths** — Vercel+Railway (recommended),
  self-host VPS w/ Caddy + Let's Encrypt, Streamlit Cloud, local

### Observability

- **Structured JSON logging** via `structlog`; every HTTP request
  emits one line with method, path, status, latency, and a bound
  `request_id` contextvar
- **End-to-end request tracing** — the same `request_id` appears in
  the log line, the `X-Request-ID` response header, and the RFC 7807
  error envelope — copy-paste from a user-visible error directly into
  log search
- **Cost dashboard in SQL** — `llm_audit` is queryable for daily
  per-feature spend in one `GROUP BY`
- **Database metrics dashboard** — an optional Prometheus +
  postgres_exporter + Grafana stack (docker-compose `monitoring`
  profile) graphs connections, TPS, cache-hit ratio, tuple throughput,
  deadlocks, and DB size; datasource and dashboard are auto-provisioned
  from [monitoring/](monitoring/)

### Security

- **Anonymous-session layer** — UUID cookie issued on the first eligible
  request, with `HttpOnly`, `SameSite=Lax` locally, and `None; Secure` in
  production. The session stores the request's user agent and language.
  [Session middleware](backend/app/core/sessions.py)
- **Ownership checks on writes** — saved analyses delete-by-id only
  succeeds if the cookie matches the row's `user_session_id`
- **Parameterised SQL throughout** — SQLAlchemy ORM/core only; no
  string interpolation in queries
- **OAuth 2.0 with least-privilege scope** — Google Drive sync uses
  `drive.file` (per-file access only), not `drive` (full access)
- **Bounded LLM blast radius** — per-IP rate limit and daily spend cap
  on every AI route; row cap of 100 saved analyses returns 409 Conflict;
  ReAct loop hard-capped at 3 rounds × 3 tools
- **Admin-gated pipeline jobs** — the routes that spawn ETL/training
  subprocesses are POST-only, need `X-Admin-Token`, run one at a time,
  are killed when the client disconnects, and 404 until a token is set

### Engineering judgement & architecture

- **REST and GraphQL on one stack, deliberately** — REST for the
  TypeScript client and integrators (stable, versioned), GraphQL for
  graph-shaped queries (event → sessions → results → drivers in one
  trip); both reuse one repo layer
- **Cursor pagination, not offset** — opaque base64url payload encodes
  `{"k": <sort_key>, "id": <pk>}` so clients never construct cursors,
  only echo what the server returned
- **Shared `src/` library** is consciously preserved instead of
  duplicated — every frontend benefits from one bugfix; the cost is
  a single `sys.path` shim documented in `app/__init__.py`
- **Honest roadmap** — known gaps (GraphQL `me` mutations, Playwright
  smoke tests, Redis rate limiter, GraphQL subscriptions) listed in
  the README rather than papered over

---

## Architecture

Three views: system, request lifecycle, and entity-relationship.

### System diagram

```mermaid
flowchart LR
    User([Browser]) -->|HTTPS| Vercel["Next.js 14<br/>App Router · RSC + Plotly"]
    Vercel -->|Server-side REST| Railway["FastAPI<br/>+ Strawberry GraphQL"]
    User -->|Browser REST and SSE chat| Railway
    APIClients["API clients"] -->|REST or GraphQL| Railway
    Railway -->|asyncpg| PG[("Postgres 16<br/>14 tables · 18 indexes")]
    Railway -->|OpenAI SDK| OAI[OpenAI<br/>gpt-4o-mini]
    Railway -->|requests| OF1[OpenF1 REST]

    Streamlit["Streamlit<br/>legacy dashboard"] -.->|imports| Src[/"src/ — shared Python lib<br/>race_engine · viz · llm_layer · openf1"/]
    Railway -.->|imports| Src
    MCP["MCP server<br/>(stdio · 4 tools)"] -.->|imports| Src

    classDef new fill:#e8002d,stroke:#fff,color:#fff
    class Vercel,Railway,PG new
```

### Request lifecycle — one page load

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant N as Next.js (Vercel)
    participant F as FastAPI (Railway)
    participant P as Postgres
    B->>N: GET /race/1
    N->>F: GET /api/v1/sessions/1/results<br/>(forwards dna_sid cookie)
    F->>F: UserSessionMiddleware<br/>touch last_seen_at
    F->>P: SELECT JOIN drivers JOIN teams<br/>(uses ix_race_results_session_pos)
    P-->>F: 20 rows
    F-->>N: 200 application/json<br/>+ X-Request-ID + API-Version: 1
    N-->>B: SSR HTML — leaderboard inlined
```

### Entity-relationship (high-level)

```mermaid
erDiagram
    SEASONS ||--o{ EVENTS : has
    CIRCUITS ||--o{ EVENTS : hosts
    EVENTS  ||--o{ SESSIONS : has
    SESSIONS ||--o{ SESSION_DRIVERS : roster
    SESSIONS ||--o{ RACE_RESULTS : produces
    SESSIONS ||--o{ LAP_TIMES : produces
    SESSIONS ||--o{ CAR_TELEMETRY : caches
    DRIVERS ||--o{ SESSION_DRIVERS : entered
    DRIVERS ||--o{ CAR_TELEMETRY : has
    TEAMS   ||--o{ SESSION_DRIVERS : fielded
    DRIVERS ||--o{ DRIVER_STATS : aggregates
    SEASONS ||--o{ DRIVER_STATS : aggregates
    USER_SESSIONS ||--o{ SAVED_ANALYSES : owns
    USER_SESSIONS ||--o{ LLM_AUDIT : attributed
```

### Why this shape

**Why a shared `src/` library.** FastAPI and Streamlit share analytics and
telemetry code. The standalone MCP server imports the OpenF1 client and
telemetry helpers directly. The backend's import setup lives in
[backend/app/__init__.py](backend/app/__init__.py).

**Why REST and GraphQL.** Next.js uses the versioned REST API for both server
and browser requests. GraphQL offers nested slices such as event → sessions →
results → drivers in one round trip. DataLoaders batch nested reads, and
both API surfaces reuse the same repositories.

**Why cursor pagination over offset.** Stable order across pages, no
`OFFSET 1000000` slowdowns. Opaque base64url cursor encodes
`{"k": <sort_key>, "id": <pk>}` so clients never construct cursors —
they only echo what the server returned. See
[backend/app/core/pagination.py](backend/app/core/pagination.py).

---

## Tech stack

| Layer | Tools | Why |
|---|---|---|
| **Frontend** | Next.js 14 App Router · React 18 · Tailwind · Plotly.js · TypeScript strict | RSC for SEO + low-JS landing pages; Plotly for visual parity with Streamlit; types generated from `/openapi.json` |
| **Backend** | FastAPI 0.115+ · Strawberry GraphQL · SQLAlchemy 2.0 async · Alembic · Pydantic v2 · structlog | Async requests, OpenAPI 3.1, and structured logs |
| **Data** | Postgres 16 · asyncpg / psycopg · pgcrypto · JSONB | Normalised 3NF schema; UUID via `gen_random_uuid()`; JSONB for saved-analysis payloads and columnar telemetry cache |
| **AI / ML** | OpenAI (gpt-4o-mini) · XGBoost · SHAP · scikit-learn · pandas · numpy | Reused legacy ML stack; backend wraps a single sync OpenAI helper in [app/llm/openai_client.py](backend/app/llm/openai_client.py) |
| **External** | OpenF1 REST · FastF1 cache · Google Drive API v3 (OAuth 2.0) | Telemetry sources; legacy artifact persistence |
| **Ops** | Docker Compose · Railway (backend + Postgres) · Vercel (web) · GitHub Actions · pytest · Vitest · ruff · mypy | Local services, deployment options, and automated checks |
| **Monitoring** | Prometheus · postgres_exporter · Grafana (docker-compose `monitoring` profile) | Auto-provisioned Postgres metrics dashboard for local dev |

---

## Repository map

Top-level layout — each leaf has a one-line "what it is".

```
driver-dna/
├── backend/                       FastAPI + Strawberry + Alembic
│   ├── app/
│   │   ├── main.py                FastAPI factory and database-backed health probe
│   │   ├── core/                  config, errors (RFC 7807), pagination, middleware,
│   │   │                          sessions (cookie middleware)
│   │   ├── api/v1/                REST routers + Pydantic schemas
│   │   │   ├── routers/           seasons, events, sessions, drivers, standings,
│   │   │   │                      featured, analytics, ai, me, pipeline
│   │   │   └── schemas/           One Pydantic file per resource
│   │   ├── graphql/               Strawberry schema · resolvers · DataLoaders
│   │   ├── db/                    SQLAlchemy 2.0 models · repositories
│   │   │                          (laps · telemetry · sessions · drivers)
│   │   ├── etl/                   hydrate_session.py · fetch_telemetry.py ·
│   │   │                          seed_circuits.py · seed_circuit_corners.py ·
│   │   │                          refresh_driver_stats.py · refresh_session_key.py · CLI
│   │   ├── services/              compare_service (cache-first) · telemetry_compute ·
│   │   │                          corner_service (orchestration) · corner_compute (pure computation) ·
│   │   │                          analytics_service · ghost_service · ghost_moments
│   │   └── llm/                   5 feature services · SSE race chat · audit
│   ├── alembic/versions/          Migrations through 0009
│   ├── scripts/                   Initial hydration and OpenF1 snapshot recording
│   ├── tests/                     REST, GraphQL, LLM, ETL, and service tests
│   ├── Dockerfile · railway.json  API image and legacy Railway settings
│   └── pyproject.toml
├── web/                           Next.js 14 App Router
│   ├── app/
│   │   ├── page.tsx                       Landing — recent races (RSC)
│   │   ├── event/[eventId]/               Sessions per event (RSC)
│   │   ├── race/                         Session picker and dashboard
│   │   │   └── [sessionId]/ghost/         Fastest-lap replay
│   │   ├── radar/                        Season driver roster and AI analysis
│   │   ├── mystery-driver/               Model metrics and disabled prediction controls
│   │   └── pipeline/                      Pipeline admin (GP schedule dropdown · hydrate · telemetry fetch · train)
│   ├── components/                charts/PlotlyChart · chat/RaceChatStream ·
│   │                              race/TelemetryCompare · race/CornerPerformance ·
│   │                              race/Leaderboard · race/AnalyticsSections · ghost/* · ui/*
│   ├── lib/                       api (RSC + cookies) · api-client (browser) ·
│   │                              features · preferences · ghost replay and clip export
│   └── package.json
├── src/                           Shared Python library and Streamlit UI
│   ├── race_engine.py             rolling pace · gap-to-leader · undercut · tyre deg
│   ├── llm_layer.py               Streamlit-era 5 agentic patterns (still in use)
│   ├── viz.py                     Plotly figure builders (compare · track map · sector times)
│   ├── openf1.py                  Shared synchronous OpenF1 client
│   ├── lap_alignment.py           Start/finish timing, sector anchoring, paired lap processing
│   ├── circuit_venues.py          OpenF1 venue key and FastF1 location matching
│   ├── model.py · pipeline.py     XGBoost classifier + telemetry features
│   └── drive_sync.py              Google Drive OAuth/upload (Streamlit only)
├── streamlit_app.py               Legacy dashboard entry point
├── mcp/server.py                  MCP server — 4 stdio tools over fastest-lap data
├── monitoring/                    Prometheus scrape config + Grafana provisioning & dashboards
├── docs/                          Dashboard screenshots and feature tickets
├── docker-compose.yml             Postgres · pgAdmin · backend + `monitoring` profile (exporter · Prometheus · Grafana)
├── Makefile                       make {db,backend,web,migrate,hydrate,dev,monitoring,...}
└── .github/workflows/
    ├── ci.yml                     Shared Python and Streamlit lint, type-check, and tests
    ├── backend-ci.yml             Postgres, migrations, ruff, pytest, and OpenAPI version check
    ├── web-ci.yml                 npm ci, type-check, lint, and build
    ├── docker.yml                 Build and publish the Streamlit image
    └── eval.yml                   Run offline LLM eval and upload results
```

---

## Feature tour

### 1. REST API — `/api/v1`

The versioned REST API shares these conventions:

- **Versioning** — mounted under `/api/v1`; every response carries
  `API-Version: 1`. Future v2 mounts at `/api/v2`; no breaking changes
  inside a major.
- **RFC 7807 error envelope** — `application/problem+json` with `type`,
  `title`, `status`, `detail`, `instance`, and a `request_id` extension.
- **Cursor pagination** — opaque base64url cursor; default `limit=50`,
  max 200. List endpoints return `{ data: [...], page: { next_cursor,
  has_more, limit } }`.
- **Request tracing** — `X-Request-ID` is minted (or echoed) on every
  request and bound to a structlog contextvar.

The API exposes 38 production operations, plus four `_ping*` contract-test routes.

| Area | Method | Path | Returns |
|---|---|---|---|
| **Reads (10)** | GET | `/seasons` | `Page[SeasonOut]` |
| | GET | `/seasons/{year}/events` | `Page[EventOut]` |
| | GET | `/events/{event_id}/sessions` | `list[SessionOut]` |
| | GET | `/sessions/{session_id}` | `SessionOut` |
| | GET | `/sessions/{session_id}/results` | `list[RaceResultOut]` (leaderboard) |
| | GET | `/sessions/{session_id}/laps` | `Page[LapOut]` — filterable by driver/from-lap/to-lap |
| | GET | `/sessions/{session_id}/teams` | `list[SessionTeamOut]` — teams participating in session |
| | GET | `/drivers` | `Page[DriverOut]` — filterable by season/team |
| | GET | `/drivers/{driver_id}/stats?season=` | `DriverStatsOut` |
| | GET | `/standings?season=` | `list[StandingRowOut]` |
| **Featured (1)** | GET | `/featured` | `FeaturedOut` with the chosen session and season |
| **Analytics (10)** | GET | `/sessions/{id}/analytics/rolling-pace?window=` | `list[RollingPaceRow]` |
| | GET | `/sessions/{id}/analytics/gap-to-leader` | `list[GapRow]` |
| | GET | `/sessions/{id}/analytics/undercuts` | `list[UndercutEvent]` |
| | GET | `/sessions/{id}/analytics/tyre-degradation` | `list[DegradationRow]` |
| | GET | `/sessions/{id}/compare?driver_a&driver_b&channel=` | `ComparePayload` (Plotly JSON) |
| | GET | `/sessions/{id}/compare/sectors?driver_a&driver_b` | `SectorTimesPayload` |
| | GET | `/sessions/{id}/compare/track-map?driver_a&driver_b` | `TrackMapPayload` |
| | GET | `/sessions/{id}/sector-times` | `SectorTimesPayload` (all drivers) |
| | GET | `/sessions/{id}/corner-performance?team_a&team_b` | `CornerPerformancePayload` — corner metrics, class summaries, and five Plotly figures |
| | GET | `/sessions/{id}/ghost-lap?driver_a&driver_b` | `GhostLapPayload` — both fastest laps on one lap-distance grid, mini-sector winners, track outline, story moments |
| **AI (5)** | POST | `/ai/style-analyst` | Reflexion narrative |
| | POST | `/ai/dna-match` | RAG historical match |
| | POST | `/ai/report-card` | Structured JSON report |
| | POST | `/ai/xai-explain` | SHAP narration |
| | POST | `/ai/race-chat/stream` | **SSE** stream (ReAct tool loop) |
| **Me (4)** | GET | `/me` | `UserSessionOut` (cookie-bound) |
| | POST | `/me/saved-analyses` | Persist analysis (cap=100) |
| | GET | `/me/saved-analyses` | `Page[SavedAnalysisOut]` |
| | DELETE | `/me/saved-analyses/{id}` | 204 |
| **Pipeline (8)** | GET | `/pipeline/stats` | Dataset row/driver/session counts |
| | GET | `/pipeline/model-metrics` | Latest CV + train accuracy from `models/metrics.json` |
| | GET | `/pipeline/gp-schedule?year=` | Grand Prix list for a year (live from OpenF1) |
| | POST | `/pipeline/hydrate?year&gp&session=` | **SSE, admin** — hydrate one or all sessions; `session` optional |
| | POST | `/pipeline/fetch-telemetry?session_id=` | **SSE, admin** — pre-download all car telemetry |
| | GET | `/pipeline/telemetry-status?session_id=` | Cache timestamp or null |
| | POST | `/pipeline/train` | **SSE, admin** — run XGBoost model training |
| | GET | `/pipeline/verify-token` | **admin** — 204 if the token matches; starts nothing |

"Admin" routes need `X-Admin-Token: $PIPELINE_ADMIN_TOKEN` (401 without it,
404 while the token is unset) and run one job at a time (409 when busy); the
job is killed if the client disconnects. The `/ai/*` routes share a per-IP
rate limit (429) and a daily spend cap (503), both with `Retry-After`.

Live OpenAPI 3.1 spec served at `GET /openapi.json`; Swagger UI at
`GET /docs`.

**Error envelope example:**

```bash
$ curl -i -H 'X-Request-ID: demo' http://localhost:8000/api/v1/sessions/999
HTTP/1.1 404 Not Found
api-version: 1
x-request-id: demo
content-type: application/problem+json

{"type":"https://driver-dna.dev/errors/not_found",
 "title":"Resource not found","status":404,
 "detail":"session 999 not found",
 "instance":"/api/v1/sessions/999","request_id":"demo"}
```

**Cursor pagination example** (walks all laps for driver 1 in session 1):

```bash
$ curl -s 'http://localhost:8000/api/v1/sessions/1/laps?driver_id=1&limit=3'
{"data":[
  {"id":1,"lap_number":1,"lap_time_ms":78011,"compound":"SOFT", ...},
  {"id":1441,"lap_number":2,"lap_time_ms":78014,"compound":"SOFT", ...},
  {"id":2881,"lap_number":3,"lap_time_ms":78017,"compound":"SOFT", ...}
 ],
 "page":{"next_cursor":"eyJrIjozLCJpZCI6Mjg4MX0","has_more":true,"limit":3}}
```

### 2. GraphQL — `/graphql`

Use GraphQL when the page needs a graph-shaped slice in one round trip
(e.g. one session with its leaderboard + each driver's current team).
DataLoaders batch every nested fetch — see the N+1 regression guard in
[backend/tests/graphql/test_schema.py](backend/tests/graphql/test_schema.py)
which asserts ≤ 10 SQL statements for a nested query over 20 rows.

**Query root** (full SDL excerpt):

```graphql
type Query {
  season(year: Int!): Season
  seasons(first: Int! = 20): [Season!]!
  event(id: ID!): Event
  events(seasonYear: Int!, first: Int! = 50): [Event!]!
  session(id: ID!): Session
  sessionsForEvent(eventId: ID!): [Session!]!
  sessionResults(sessionId: ID!): [RaceResult!]!
  sessionLaps(sessionId: ID!, driverId: ID, fromLap: Int, toLap: Int,
              first: Int! = 100): [Lap!]!
  driver(id: ID!): Driver
  drivers(season: Int, team: String, first: Int! = 50): [Driver!]!
  driverStats(driverId: ID!, season: Int!): DriverStats
  standings(season: Int!): [StandingRow!]!
}
```

**Example** — leaderboard with nested driver + team in one call:

```bash
$ curl -s -X POST http://localhost:8000/graphql \
   -H 'Content-Type: application/json' \
   -d '{"query":"{ sessionResults(sessionId:\"1\") { position driver { code currentTeam { name } } } }"}'
{"data":{"sessionResults":[
  {"position":1,"driver":{"code":"HUL","currentTeam":{"name":"Haas"}}},
  {"position":2,"driver":{"code":"VER","currentTeam":{"name":"Red Bull Racing"}}},
  ...
]}}
```

GraphiQL is served at `GET /graphql` when `ENV=local`.

### 3. Postgres schema

14 application tables, 3 ENUM types, 18 secondary indexes
(10 query-path + 8 unique-constraint), pgcrypto for UUID defaults.

**Migrations:**

| # | File | Adds |
|---|---|---|
| 0001 | [`0001_core_schema.py`](backend/alembic/versions/0001_core_schema.py) | seasons · circuits · events · sessions · drivers · teams · session_drivers · race_results · lap_times · driver_stats + 2 ENUMs |
| 0002 | [`0002_indexes.py`](backend/alembic/versions/0002_indexes.py) | 5 query indexes incl. **partial** `ix_lap_times_pit (session_id) WHERE is_pit_in OR is_pit_out` |
| 0003 | [`0003_circuits_unique_name.py`](backend/alembic/versions/0003_circuits_unique_name.py) | UNIQUE on `circuits.name` (ETL upsert target) |
| 0004 | [`0004_llm_audit.py`](backend/alembic/versions/0004_llm_audit.py) | `llm_audit` table + per-feature index |
| 0005 | [`0005_user_sessions.py`](backend/alembic/versions/0005_user_sessions.py) | `user_sessions` + `saved_analyses` + FK on `llm_audit` + `analysis_kind` ENUM |
| 0006 | [`0006_circuit_geometry.py`](backend/alembic/versions/0006_circuit_geometry.py) | `circuits.x` + `circuits.y` — JSONB coordinate arrays for track-map overlays |
| 0007 | [`0007_car_telemetry.py`](backend/alembic/versions/0007_car_telemetry.py) | `car_telemetry` table (composite PK · JSONB samples · lap cache) + `sessions.telemetry_fetched_at` |
| 0008 | [`0008_circuit_corners.py`](backend/alembic/versions/0008_circuit_corners.py) | `circuits.corners` JSONB + `circuits.length_km` — authoritative FastF1 turn positions (distance from S/F line) used for corner-performance analysis |
| 0009 | [`0009_lap_date_start.py`](backend/alembic/versions/0009_lap_date_start.py) | `lap_times.date_start` — OpenF1 lap start time; gap-to-leader is built from these line-crossing times (re-hydrate to backfill) |

### 4. The five agentic-AI patterns

All five patterns live in Streamlit and as FastAPI endpoints. The API writes
best-effort audit rows to Postgres with token counts, latency, cost, status,
and the anonymous browser session ID. Streamlit logs to
`models/llm_audit.jsonl`.

| # | Pattern | Streamlit tab | REST endpoint | Audit rows / call |
|---|---|---|---|---|
| 1 | **Reflexion** | Driver Style Analyst | `POST /api/v1/ai/style-analyst` | 2–3 (analyst → critic → revise) |
| 2 | **RAG** (no vector DB) | Historical DNA Matching | `POST /api/v1/ai/dna-match` | 1 |
| 3 | **Structured Output** | Driver DNA Report Card | `POST /api/v1/ai/report-card` | 1 (JSON-mode + schema validate) |
| 4 | **Single-shot XAI** | Mystery Driver explainer | `POST /api/v1/ai/xai-explain` | 1 |
| 5 | **ReAct + SSE stream** | Race Intelligence Chat | `POST /api/v1/ai/race-chat/stream` | up to `MAX_ROUNDS=3` |

**Pattern 1 — Reflexion** (analyst → critic JSON → conditional revise):

```
Analyst LLM (T=0.4)  →  driving-style narrative
                                ↓
Critic LLM  (T=0.0)  →  JSON {confidence: 1–10, issues: [...]}
                                ↓
            confidence ≥ 7 → accept narrative
            confidence < 7 → Analyst rewrites once with critique injected
```

**Pattern 5 — SSE-streamed ReAct race chat.** The model is given three
analytics tools (`get_rolling_pace_top`, `get_leader_gap_summary`,
`get_tyre_degradation_summary`) backed by the Phase 7 analytics service.
Tool decisions stream live, the final answer streams token-by-token:

```bash
$ curl -N -X POST localhost:8000/api/v1/ai/race-chat/stream \
   -H 'Content-Type: application/json' \
   -d '{"session_id":1,"message":"Who had the best pace?"}'

event: tool_call
data: {"tool":"get_rolling_pace_top","args":{"top_n":5}}

event: tool_result
data: {"tool":"get_rolling_pace_top","summary":"[{\"driver_id\":1,...}]"}

event: token
data: {"delta":"Verstappen averaged 78.04s rolling pace..."}

event: done
data: {"input_tokens":312,"output_tokens":146,"rounds":2}
```

The five event types are `token`, `tool_call`, `tool_result`, `done`,
`error` — see [backend/app/llm/sse.py](backend/app/llm/sse.py).

**Cost observability.** Each backend model call attempts to write an `llm_audit` row with
gpt-4o-mini pricing applied at insert time (USD per 1M tokens table in
[backend/app/llm/audit.py](backend/app/llm/audit.py)):

```sql
SELECT feature, COUNT(*) AS calls,
       ROUND(SUM(cost_usd)::numeric, 4) AS usd,
       ROUND(AVG(latency_ms))           AS avg_ms
FROM   llm_audit
WHERE  created_at > now() - interval '24h'
GROUP  BY feature
ORDER  BY calls DESC;
```

### 5. Web client — Next.js 14

The App Router uses server components for initial data and client components
for the session picker, charts, and SSE streams. The server fetch wrapper
forwards `dna_sid` when the web request carries it. With the API running,
`npm run openapi:gen` in `web/` regenerates the TypeScript API contracts.
Ghost Lap currently uses a hand-written type mirror. [Server fetch wrapper](web/lib/api.ts) ·
[Generated types](web/lib/api-types.ts) · [Ghost Lap types](web/lib/ghost/types.ts)

| Route | Mode | Server fetches | Client islands |
|---|---|---|---|
| `/` | RSC | `/featured` + `/standings` + season events | Featured session, standings, and calendar |
| `/event/[eventId]` | RSC | Event sessions | Event session links |
| `/race` | Client picker | — | OpenF1 schedule and hydrated sessions, with the last selection saved locally |
| `/race/[sessionId]` | RSC + island | Session, results, and applicable analytics | `Leaderboard` · `RaceChatStream` (SSE) · `TelemetryCompare` · `CornerPerformance` · `AnalyticsSections` |
| `/race/[sessionId]/ghost` | RSC + island | `/sessions/{id}` + `/results` (driver picker) | `GhostLapClient` — Broadcast · Cockpit + Analyst · Story views over one `/ghost-lap` payload · Share clip (Canvas 2D + MediaRecorder) |
| `/radar?season=…` | RSC + island | Seasons and season drivers | Driver selection, archetypes, Style Analyst, DNA Match, and Report Card |
| `/mystery-driver` | RSC + island | — | Model metrics and disabled prediction and XAI controls |
| `/pipeline` | Client | — | Dataset stats, OpenF1 schedule, token verification, hydration, telemetry prefetch, and training logs |

The browser sidebar checks `/healthz` and model metrics. Plotly loads on demand
for the charts. Streamlit runs the full Mystery Driver prediction and explanation
flow. The `/ai/xai-explain` endpoint accepts SHAP inputs from a prediction.

### 6. ETL pipeline

The ETL CLI has six commands and shares the OpenF1 client in `src/openf1.py`.
Run the examples from `backend/` with the backend virtual environment active.

```bash
# Hydrate one session (lap and sector timings, results, session drivers)
python -m app.etl hydrate --year 2024 --gp "Monaco Grand Prix" --session R

# Session types: R · Q · FP1 · FP2 · FP3 · S (Sprint) · SQ (Sprint Qualifying)
python -m app.etl hydrate --year 2024 --gp "Chinese Grand Prix" --session S

# Hydrate every session in a weekend (omit --session)
python -m app.etl hydrate --year 2024 --gp "Monaco Grand Prix"

# Dry-run (rollback before commit)
python -m app.etl hydrate --year 2024 --gp "Monaco Grand Prix" --dry-run

# Recompute driver_stats aggregates for a season (or every season)
python -m app.etl refresh-stats --season 2024
python -m app.etl refresh-stats --all-seasons

# Seed circuit track-map geometry (x/y coordinate arrays) from data/circuits.json.
# Sessions match a circuit by OpenF1 `circuit_key` (the venue), not by GP name: the
# 2026 "Spanish Grand Prix" is the Madring in Madrid, not Barcelona. Each entry
# carries `circuit_key` and `locations` (the F1 location spellings for the venue);
# name fallback applies when the venue key cannot resolve without a conflict. New venues are keyed
# by OpenF1's `circuit_short_name` (e.g. "Madring", "Kuala Lumpur") and added via
# EXTRA_VENUES in src/generate_circuits.py.
python -m app.etl seed-circuits
python -m app.etl seed-circuits --path /custom/path/circuits.json  # optional override

# Seed authoritative corner positions (FastF1 turn numbers + distance from S/F line)
# Run after seeding circuits to add official turn labels and apex positions.
# Resolves FastF1 weekends against the season schedule by the circuit's
# `locations` (falling back to event name for circuits without any), trying each
# circuit's most recent completed event first. When FastF1 has no published
# corner map, the app can fall back to speed-based detection. `hydrate` also
# auto-seeds corners for its event's circuit when missing, so newly
# downloaded GPs get corner data without re-running the batch.
python -m app.etl seed-circuit-corners            # per-circuit year resolution
python -m app.etl seed-circuit-corners --year 2024  # prefer 2024 data

# Pre-download and cache all car telemetry for a session
python -m app.etl fetch-telemetry --session-id 73

# Repair a stale OpenF1 session key in place, or scan the whole database
python -m app.etl refresh-session-key --session-id 73
python -m app.etl refresh-session-key --all
```

Real output from a Monaco 2024 hydrate:

```json
{
  "season_id": 1,
  "event_id": 1,
  "session_ids": [1],
  "counts": {"session_drivers": 20, "lap_times": 1237, "race_results": 20}
}
```

Hydration upserts rows in one transaction, repairs a stale session key when
the existing session can be identified unambiguously, and attempts corner
seeding after commit. Re-hydration also backfills lap starts and official
sector splits for older rows. OpenF1 authorization errors include the
upstream message in CLI and Pipeline output.
[`test_hydrate_is_idempotent`](backend/tests/etl/test_hydrate_session.py) ·
[Session key repair](backend/app/etl/refresh_session_key.py)

The [initial data script](backend/scripts/hydrate_initial_data.sh) hydrates
11 Grand Prix race sessions from 2026 by default and refreshes season stats.
Pass Grand Prix names to select a subset. Set `DELAY` to adjust the pause
between races.

The web Pipeline's **Train** job uses the root `.venv` when present and reads
`data/dataset.parquet`. Install the root `requirements.txt` for the ML
dependencies. Hydrating PostgreSQL updates race data while the FastF1
[dataset pipeline](src/pipeline.py) builds the Parquet input for training.

### 7. Corner performance — team-vs-team analysis

The `/race/[sessionId]` page includes a **Corner Performance** section that
answers: "How does Team A's car handle slow, medium, and high-speed corners
compared to Team B?"

**How it works end-to-end:**

1. **Authoritative corner positions** — `python -m app.etl seed-circuit-corners`
   resolves each circuit's FastF1 race weekend by venue location against the
   season schedule, with event-name fallback for circuits without locations.
   It loads a reference lap with telemetry. FastF1 fits each
   turn's x/y position against the lap's position data to compute its
   distance — and stores `{number, letter, distance_m}` in `circuits.corners`
   (JSONB) plus the lap's total length in `circuits.length_km`. Distance from
   the Start/Finish line over that same lap length maps directly onto the
   400-point telemetry distance grid. `hydrate` runs the same seed
   opportunistically for its event's circuit (post-commit, failure-isolated),
   so freshly downloaded GPs are covered without a manual re-run.

2. **Corner classification** — corners are tagged slow / medium / high based
   on the reference driver's apex speed (< 100 km/h · 100–180 · > 180).
   Falls back to speed-minima detection for unseeded circuits.

3. **Per-driver metrics** — for each corner: minimum speed through the apex
   (`v_min`), exit speed (halfway between apex and exit), throttle-open
   fraction, and brake-point fraction. The analysis processes telemetry on
   the 400-point grid and uses the Postgres cache when the laps are available.

4. **Team aggregation** — with two drivers per team, metrics are median-
   aggregated. Single-driver teams work too (warning logged, no error).

5. **Charts and maps** — the API returns per-corner minimum-speed and
   class-summary figures, plus corner, straight, and combined maps. The UI
   renders the per-corner values and class summaries as colour-coded cards.

**Session-type-aware chart gating.** The race page passes the server-known
`session.type` to `AnalyticsSections`, which gates each chart at render time via
the pure `chartAllowedForSession(label, sessionType)` helper in
[web/lib/preferences.ts](web/lib/preferences.ts). Charts that don't apply to a
session type are simply not rendered — e.g. qualifying sessions show only
Telemetry compare and Corner performance; practice sessions also include Tyre
degradation. This is a domain-correctness rule, distinct from the operator
section switches (see [Feature toggles](web/README.md#feature-toggles)); there is
no per-user chart visibility setting.

| Session type | Available charts |
|---|---|
| Race (R) · Sprint (S) | All six |
| Practice (FP1/FP2/FP3) | Tyre degradation · Telemetry compare · Corner performance |
| Qualifying (Q · SQ) | Telemetry compare · Corner performance |

Pure computation lives in
[backend/app/services/corner_compute.py](backend/app/services/corner_compute.py);
DB orchestration in
[backend/app/services/corner_service.py](backend/app/services/corner_service.py);
UI in [web/components/race/CornerPerformance.tsx](web/components/race/CornerPerformance.tsx).

### 8. Telemetry caching — Postgres-backed compare

The pairwise comparison and Ghost Lap use raw fastest-lap samples for both
drivers. The backend first looks up the lap and telemetry in Postgres. If
telemetry is missing, it fetches the session's OpenF1 laps once and requests car
data only for the missing drivers. Successful write-throughs commit in a
separate database session. The cache stores the raw samples per driver and lap.

**Lap alignment.** The comparison measures time from the start/finish
line, refining the start from adjacent timed laps when available. It
interpolates the lap boundaries, integrates speed to estimate distance, and
resamples both traces onto the same 400-point grid. Official sector times
anchor both laps when both can be aligned to the circuit's sector markers.
Otherwise the pair uses the unanchored distance calculation. The same
alignment code handles cache hits and live samples. [Lap alignment](src/lap_alignment.py) ·
[Compare service](backend/app/services/compare_service.py)

**Storage shape** — `car_telemetry` table:

```
car_telemetry
  session_id   INTEGER  PK (FK → sessions)
  driver_id    INTEGER  PK (FK → drivers)
  lap_number   SMALLINT PK
  lap_duration FLOAT    (seconds)
  samples      JSONB    — columnar parallel arrays (see below)
  fetched_at   TIMESTAMPTZ DEFAULT NOW()
  INDEX idx_car_telemetry_session (session_id)
```

`samples` stores parallel arrays — one entry per telemetry sample —
reconstructed into a DataFrame in a single call:

```json
{
  "dates":    ["2024-05-26T15:00:00.027Z", "2024-05-26T15:00:00.297Z"],
  "speed":    [152.3, 154.1],
  "throttle": [100, 98],
  "brake":    [0, 0],
  "rpm":      [11400, 11500],
  "n_gear":   [6, 6],
  "drs":      [1, 1]
}
```

**Cache-first request path** (zero OpenF1 calls on a cache hit):

```
compare request arrives
        │
        ├─ fastest lap? ──► LapTime DB table (no OpenF1)
        │
        ├─ cache hit? ──────► reconstruct DataFrame from JSONB ──► align and respond
        │
        └─ cache miss ──────► get_laps() once and get_car_data() for missing drivers
                              └─ write-through to car_telemetry (committed,
                                 best-effort) ──► align and respond
```

**Proactive warm-up** — the Pipeline admin page lets operators
pre-download an entire session. The job calls `get_laps` once and requests
`get_car_data` per driver. SSE streams the CLI's progress and JSON summary.

```bash
python -m app.etl fetch-telemetry --session-id 73
```

Each driver's replacement is atomic. A partial run preserves successful
drivers and exits with an error. The job only sets `telemetry_fetched_at`
after every driver succeeds, including a check for empty car data.
The timestamp drives the UI's cache status. A historical local comparison
measured ~50 ms cached and ~1,400 ms live, a **28× speedup** for that run.

### 9. Anonymous-session layer

The first eligible API request sets a UUID cookie. Saved analyses and API
LLM audit rows use that browser session ID. Health and spec probes skip
session creation.

```bash
# 1) First request mints the cookie + creates a user_sessions row
$ curl -i -c jar localhost:8000/api/v1/me
HTTP/1.1 200 OK
set-cookie: dna_sid=76d2ca32-3c52-4789-8cf4-9b4175b4860f;
            HttpOnly; Max-Age=31536000; Path=/; SameSite=lax
{"id":"76d2ca32-...","created_at":"...","last_seen_at":"..."}

# 2) Save an analysis — capped at 100 per session, ownership-checked deletes
$ curl -b jar -X POST localhost:8000/api/v1/me/saved-analyses \
   -H 'Content-Type: application/json' \
   -d '{"kind":"radar","payload":{"top":3}}'
{"id":"426e01a3-...","kind":"radar","payload":{"top":3}, ...}

# 3) List — paginated, newest first
$ curl -b jar localhost:8000/api/v1/me/saved-analyses
{"data":[{"id":"426e01a3-...","kind":"radar", ...}], "page":{...}}
```

Cookie is `HttpOnly`, `SameSite=Lax` locally, `SameSite=None; Secure`
in prod so cross-origin Vercel → Railway requests carry it. Logic lives
in [backend/app/core/sessions.py](backend/app/core/sessions.py).

### 10. Ghost lap replay — two fastest laps, raced again

`/race/[sessionId]/ghost` replays two drivers' fastest laps from the same session
together on the track map. The session needs two drivers with usable telemetry
and a circuit outline. Hydration loads known geometry from `data/circuits.json`.
`python -m app.etl seed-circuits` can backfill older circuit rows.

- **Opening it:** use **Ghost lap replay →** on the race page's Telemetry Comparison card.
- **Deep links:** the URL carries the driver pair and the view, for example `?a=19&b=1&view=story`.

Three views share the replay payload. **Share clip** is available from each view.

| View | What you get |
|---|---|
| **Broadcast** | The whole lap on a big map with both cars and their trails, plus a live-gap timing tower (interval in seconds and metres) and a lap-time box with sector splits. |
| **Cockpit + Analyst** | Cockpit panels for each driver (speed gauge, rev lights, gear, pedals, sector boxes) around a mini-sector dominance map. Below them is a lap-distance chart of speed, throttle, brake, gap and a 25-slot mini-sector lane, with live playheads. |
| **Story** | Zooms into up to four key moments, auto-pauses on an insight card for each one, and ends on the result. |
| **Share clip** | A 9:16 card drawn on a canvas. Download the lap at 3× as a video (MP4 where the browser can record it, otherwise WebM), or the final frame as a PNG. |

**How it works.**

1. **One payload.**
   - `GET /api/v1/sessions/{id}/ghost-lap?driver_a&driver_b` returns:
     - both laps on the shared 400-point lap-distance grid: lap clock `t`, speed, throttle, brake, gear and rpm
     - the gap curve
     - the winners of the 25 mini-sectors
     - the circuit outline in a normalised SVG space, with corner and sector marks
     - the story moments
   - Telemetry is cache-first (`car_telemetry`), and the service processes
     both laps as a pair so sector anchoring applies consistently.
2. **Replay maths in the browser.**
   - A car's position at replay time τ comes from inverting its lap clock (a binary search) to get a lap fraction.
   - The leader is whichever car is further round the lap.
   - The live interval is the gap at the leader's position.
   - A mini-sector counts once the trailing car has left it.
3. **Rule-based story moments.**
   - `ghost_moments.detect_moments` measures the opening at Turn 1, groups
     corners into zones, and finds the largest gap swings and late comebacks.
   - The payload marks the corner source as `official`, `detected`, or
     `none`. When the circuit has an outline but lacks official turn positions,
     the service detects corners from the pair's speed traces and labels
     moments by lap distance. If detection yields no usable corners, Story
     still shows the gap and finish result.
   - Templated headlines are deterministic and covered by fixture tests.
4. **Share clip.** One Canvas 2D renderer draws both the preview and the export, so the download matches what you see. The video uses `canvas.captureStream` and `MediaRecorder`; the PNG uses `toBlob`.

**Where the code lives:**
- Backend: [backend/app/services/ghost_service.py](backend/app/services/ghost_service.py) and [backend/app/services/ghost_moments.py](backend/app/services/ghost_moments.py)
- Replay maths: [web/lib/ghost/](web/lib/ghost/)
- UI: [web/components/ghost/](web/components/ghost/)
- Spec: [docs/tickets/ghost-lap-2026-10.md](docs/tickets/ghost-lap-2026-10.md)

---

## Deployment

| Path | Services | Use |
|---|---|---|
| [Local dev](#get-started) | Next.js, FastAPI, and Postgres | Development and replaying hydrated sessions |
| Vercel + Railway | Vercel web and Railway API + Postgres | Hosted demo |
| Self-host VPS | Next.js on the host, Compose for API + Postgres, Caddy for TLS | Managed by the operator |
| Streamlit Community Cloud | Legacy Streamlit UI | Standalone ML and telemetry dashboard |

### Path A — Vercel (web) + Railway (backend + Postgres)

#### Railway — backend + Postgres

1. Add Postgres to the Railway project and connect the backend using its private
   connection details. [Railway PostgreSQL](https://docs.railway.com/databases/postgresql)
2. Connect the repository to the backend service. Keep its source root at the
   repository root and set `RAILWAY_DOCKERFILE_PATH=backend/Dockerfile`.
   Use the Dockerfile's startup command, which applies Alembic migrations
   before starting Uvicorn. Set `/healthz` as the service health check.
   [Railway Dockerfiles](https://docs.railway.com/builds/dockerfiles)
3. Set these variables in the backend service:

   | Variable | Value |
   |---|---|
   | `DATABASE_URL` | Private Postgres URL with the `postgresql+asyncpg://` scheme |
   | `DATABASE_URL_SYNC` | Same database with the `postgresql+psycopg://` scheme for Alembic and ETL |
   | `ENV` | `prod` |
   | `CORS_ORIGINS` | Exact HTTPS origin for the Vercel site, plus any preview origins you want to authorize |
   | `OPENAI_API_KEY` | Required for AI endpoints |
   | `PIPELINE_ADMIN_TOKEN` | Required for hydration, telemetry prefetch, and training job routes |
   | `RATE_LIMIT_PER_MIN` · `AI_DAILY_BUDGET_USD` | Optional overrides for the AI request and spend limits |

4. Generate an HTTPS domain and check `GET /healthz`. For map, corner, and
   replay features, include `data/circuits.json` at `/app/data/circuits.json`
   in the deployment image before seeding. The stock API image copies
   `backend/` and `src/`. You can add
   `COPY data/circuits.json /app/data/circuits.json` to the Dockerfile you deploy.
5. Seed from inside the deployed service so it can reach the private database.
   Run the following commands after opening a [Railway shell](https://docs.railway.com/cli/ssh).

   ```bash
   # From a linked repository on your workstation
   railway ssh --service backend
   ```

   ```bash
   # Inside the deployed container
   cd /app/backend
   bash scripts/hydrate_initial_data.sh
   python -m app.etl hydrate --year 2026 --gp 'Australian Grand Prix' --session Q
   ```

The checked-in [railway.json](backend/railway.json) records the previous service
configuration. Railway lists December 1, 2026 as the cutoff for existing
services using that format. Set up new services with the settings above.
[Railway Config as Code](https://docs.railway.com/config-as-code)

The stock API image supports database-backed features and OpenF1 jobs.
Training separately requires the root Python dependencies and the Parquet
dataset. Model metrics are available when `/app/models/metrics.json` is present.

#### Vercel — web

1. Import the repository, use `web/` as the Root Directory, and select Next.js.
   Use Node.js 22 and `npm ci` as the install command to match the npm lockfile.
   [Vercel build settings](https://vercel.com/docs/builds/configure-a-build)
2. Set the backend URLs for Production and Preview, and deploy.

   | Variable | Value |
   |---|---|
   | `NEXT_PUBLIC_API_BASE` | `https://<railway-domain>` |
   | `API_BASE_INTERNAL` | `https://<railway-domain>` |
   | `NEXT_PUBLIC_GRAPHQL_URL` | `https://<railway-domain>/graphql` for GraphQL clients |

3. Add the deployed Vercel origins to Railway's `CORS_ORIGINS` and redeploy the
   API. List each preview origin explicitly. The `FEATURE_*` switches control
   which sections are enabled on each environment.

#### Cookie attrs in prod

`ENV=prod` sets `SameSite=None; Secure` on the API session cookie. The web
browser's cross-site cookie policy controls whether that cookie travels
between Vercel and Railway. [Cookie middleware](backend/app/core/sessions.py)

#### Post-deploy smoke

```bash
curl -fsS 'https://<railway-domain>/healthz'
curl -fsS 'https://<railway-domain>/api/v1/seasons' | jq '.data[].year'
curl -fsS 'https://<vercel-domain>/' > /dev/null
```

In the web app, open **Race Dashboard**, load a hydrated session, compare two
laps, and open **Ghost lap replay**. The API health response includes
`"db": "ok"` when Postgres is reachable.

### Path B — Self-host on a VPS

Use the checked-in backend Dockerfile for the API, run Next.js on the host,
and reverse proxy both through Caddy. The development Compose file is designed
for local tools and publishes ports for PostgreSQL and pgAdmin.

1. Clone the repo. Create an env file outside the checkout, such as
   `/etc/driver-dna.env`, readable by your deploy user. Generate a hex password
   with `openssl rand -hex 24` and replace `REPLACE_WITH_HEX_PASSWORD` with
   that value in all three places. Set `CORS_ORIGINS` to your web origin.
   Add the AI key and pipeline token if those features are needed.

   ```dotenv
   POSTGRES_PASSWORD=REPLACE_WITH_HEX_PASSWORD
   DATABASE_URL=postgresql+asyncpg://dna:REPLACE_WITH_HEX_PASSWORD@postgres:5432/driver_dna
   DATABASE_URL_SYNC=postgresql+psycopg://dna:REPLACE_WITH_HEX_PASSWORD@postgres:5432/driver_dna
   CORS_ORIGINS=https://example.com
   ```

2. Save this as a standalone `docker-compose.prod.yml` at the repo root.

   ```yaml
   services:
     postgres:
       image: postgres:16-alpine
       restart: unless-stopped
       environment:
         POSTGRES_USER: dna
         POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD}
         POSTGRES_DB: driver_dna
       volumes:
         - pgdata:/var/lib/postgresql/data
       healthcheck:
         test: ["CMD", "pg_isready", "-U", "dna", "-d", "driver_dna"]
         interval: 5s
         timeout: 3s
         retries: 10

     backend:
       build:
         context: .
         dockerfile: backend/Dockerfile
       restart: unless-stopped
       environment:
         ENV: prod
         DATABASE_URL: ${DATABASE_URL:?set DATABASE_URL}
         DATABASE_URL_SYNC: ${DATABASE_URL_SYNC:?set DATABASE_URL_SYNC}
         CORS_ORIGINS: ${CORS_ORIGINS:?set CORS_ORIGINS}
         OPENAI_API_KEY: ${OPENAI_API_KEY:-}
         PIPELINE_ADMIN_TOKEN: ${PIPELINE_ADMIN_TOKEN:-}
       ports:
         - "127.0.0.1:8000:8000"
       volumes:
         - ./data/circuits.json:/app/data/circuits.json:ro
       depends_on:
         postgres:
           condition: service_healthy

   volumes:
     pgdata:
   ```

3. Start the services and hydrate a qualifying session.

   ```bash
   docker compose --env-file /etc/driver-dna.env -f docker-compose.prod.yml up -d --build --wait
   docker compose --env-file /etc/driver-dna.env -f docker-compose.prod.yml exec backend \
     sh -c "cd /app/backend && python -m app.etl hydrate --year 2026 --gp 'Australian Grand Prix' --session Q"
   ```

4. Set `API_BASE_INTERNAL=http://127.0.0.1:8000` and
   `NEXT_PUBLIC_API_BASE=https://api.example.com` in `web/.env.local`. Build
   the app and run it as a host service bound to loopback.

   ```bash
   cd web
   npm ci
   npm run build
   npm run start -- --hostname 127.0.0.1 --port 3000
   ```

5. Set DNS for both domains and configure Caddy on the host.

   ```caddy
   api.example.com {
       reverse_proxy 127.0.0.1:8000
   }
   example.com {
       reverse_proxy 127.0.0.1:3000
   }
   ```

   Once HTTPS is working, check `https://api.example.com/healthz` and load
   `https://example.com` in a browser.

### Path C — Streamlit Community Cloud (legacy UI)

Create a Streamlit app with the repository's `streamlit_app.py` entry point.
The root `requirements.txt` and `packages.txt` describe its dependencies.
Streamlit reads the local dataset and model artifacts and can optionally
restore missing artifacts from Google Drive. It runs independently of the
FastAPI and PostgreSQL stack.

Set `OPENAI_API_KEY` in Streamlit secrets if you use the legacy AI features.
For optional Google Drive sync, configure `google_drive.client_id` and
`google_drive.client_secret` in secrets. See the
[legacy dashboard section](#legacy-streamlit-dashboard) for the model and
dataset commands.

---

## CI / quality bar

| Workflow | Trigger | Steps |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Pushes and PRs to `main` | ruff, mypy, and pytest for shared Python and Streamlit. Uploads the coverage report |
| [`backend-ci.yml`](.github/workflows/backend-ci.yml) | Backend, shared Python, or workflow changes on pushes and PRs to `main` | Postgres service, ruff, `alembic upgrade head`, pytest with coverage, and an OpenAPI 3.1 version check |
| [`web-ci.yml`](.github/workflows/web-ci.yml) | Web or workflow changes on pushes and PRs to `main` | Node 20, `npm ci`, strict TypeScript, Next.js lint, and production build |
| [`docker.yml`](.github/workflows/docker.yml) | Pushes to `main` and manual dispatch | Builds the root Streamlit Docker image and publishes it to GHCR |
| [`eval.yml`](.github/workflows/eval.yml) | Pushes to `main` and manual dispatch | Runs the offline LLM eval and uploads `eval_*.json` artifacts |

Backend CI exercises migrations against a fresh Postgres service and prints
coverage in the job log. Web CI builds the Next.js production bundle.
Run the Vitest suite locally with `npm test` in `web/`.

---

## Testing

The current inventory is **405 backend pytest cases**, **228 shared Python
and Streamlit pytest cases**, and **207 web Vitest cases**. Use
`pytest --collect-only -q` in the corresponding Python environment to refresh
the inventory.

| Suite | Where | What it covers |
|---|---|---|
| Health and contracts | [Health](backend/tests/test_healthz.py) · [REST contracts](backend/tests/test_contracts.py) · [OpenAPI](backend/tests/test_openapi.py) | DB-backed health, error envelopes, cursor pagination, tracing headers, and OpenAPI 3.1 |
| Postgres schema | [Schema tests](backend/tests/test_schema.py) | Tables, enums, and foreign-key, unique, and check constraints |
| ETL | [ETL tests](backend/tests/etl/) | Hydration and dry run, official sector splits, session key repair, telemetry prefetch, geometry and FastF1 corner seeding |
| REST reads and analytics | [API tests](backend/tests/api/) | Reads and pagination, featured sessions, race analytics, Ghost Lap, pipeline job contracts, and anonymous sessions |
| Telemetry services | [Service tests](backend/tests/services/) | Cache write-through, timing-line and sector alignment, gap and corner calculations, and rule-based story moments |
| GraphQL | [GraphQL tests](backend/tests/graphql/) | Schema, REST parity for leaderboards, and a bound on nested SELECTs |
| LLM | [LLM tests](backend/tests/llm/) | Mocked OpenAI responses, SSE event sequence, rate limits, and spend guard |
| Shared Python and Streamlit | [Root tests](tests/) | OpenF1, lap timing, circuit venues, race analytics, Drive sync, MCP, and UI helpers |
| Web | [Vitest config](web/vitest.config.ts) · [Replay tests](web/lib/ghost/) | Feature routes, session selection, SSE, and replay clock, charts, stories, and clip export helpers |

### Test infrastructure highlights

- **Dedicated test database** — the backend suite creates and migrates
  `driver_dna_test` by default. ETL fixtures truncate its domain tables.
  The setup rejects the development database and checks the target again
  before truncation. An unreachable database fails the run.
  [Database setup](backend/tests/db_setup.py)
- **Recorded OpenF1 snapshot, no network** — the suite seeds itself by
  replaying the real 2026 Australian GP responses from
  `backend/tests/fixtures/openf1/` through the real hydrate + refresh-stats
  code ([tests/openf1_replay.py](backend/tests/openf1_replay.py)). A socket
  guard restricts traffic to loopback and the test DB. If ETL needs a new
  upstream response, re-record the snapshot when OpenF1 is available with
  `cd backend && .venv/bin/python scripts/record_openf1_snapshot.py`.
- **Per-test NullPool engine override** in
  [tests/api/conftest.py](backend/tests/api/conftest.py) — `TestClient`
  uses a fresh event-loop portal per request; the global async engine
  pools connections across loops and fails with `Event loop is closed`.
  The fixture swaps `app.db.session.{engine, AsyncSessionLocal}` and
  the middleware-internal factory for a per-test `NullPool` engine.
- **Queue-based OpenAI mock** in
  [tests/llm/conftest.py](backend/tests/llm/conftest.py) — tests enqueue
  canned responses (text, JSON, tool calls, stream chunks); the patched
  `openai.OpenAI` consumes one per call. Zero network in tests.
- **N+1 regression guard** in
  [tests/graphql/test_schema.py](backend/tests/graphql/test_schema.py)
  — attaches a SQLAlchemy `before_cursor_execute` listener, runs a
  nested query returning 20 rows, asserts ≤ 10 SELECTs total. Catches
  any future regression that drops a `joinedload` or a DataLoader.

### Local run

```bash
# From the repo root, with PostgreSQL running
(cd backend && .venv/bin/python -m pytest -v)
(cd backend && .venv/bin/python -m pytest tests/api tests/services -v)
(cd backend && .venv/bin/python -m pytest --cov=app --cov-report=term-missing)

# Shared Python and Streamlit after installing both root requirements files
.venv/bin/python -m pytest tests -v

# Web after npm ci
(cd web && npm test)
(cd web && npm run typecheck)
```

---

## Operations & troubleshooting

### Observability

Every request emits one structured log line (structlog → JSON to stdout)
with a bound `request_id`:

```json
{"method":"GET","path":"/api/v1/sessions/1/results","status":200,
 "latency_ms":18.4,"event":"http.request",
 "request_id":"01KSHS9M2G6FQF1CAPACTQJYW8","level":"info",
 "timestamp":"2026-05-26T09:19:17Z"}
```

Same `request_id` appears in error envelopes — copy-paste straight from
a user-visible error into the log search.

### Cost tracking — `llm_audit`

The backend audit records model calls with token counts, latency, USD
cost, and the originating `user_session_id`. This query shows daily spend
by feature:

```sql
SELECT feature,
       COUNT(*)                          AS calls,
       SUM(input_tokens + output_tokens) AS tokens,
       ROUND(SUM(cost_usd), 4)           AS usd,
       ROUND(AVG(latency_ms))            AS avg_ms
FROM   llm_audit
WHERE  created_at > now() - interval '1 day'
GROUP  BY feature
ORDER  BY usd DESC;
```

### Telemetry cache queries

Check which sessions are pre-warmed:

```sql
SELECT id, telemetry_fetched_at
FROM   sessions
WHERE  telemetry_fetched_at IS NOT NULL
ORDER  BY telemetry_fetched_at DESC;
```

Inspect cached lap counts per driver:

```sql
SELECT driver_id, COUNT(*) AS laps_cached
FROM   car_telemetry
WHERE  session_id = 73
GROUP  BY driver_id
ORDER  BY driver_id;
```

### Standings semantics (`driver_stats`)

`refresh-stats` counts the way F1 does: **wins, podiums, average finish and
DNFs** come from Grand Prix (`R`) results only — a sprint win is not a race
win; **points** are Grand Prix + Sprint; **poles** are P1 in Qualifying. Only
drivers with a race or sprint result get a row. Final positions and
DNF/DNS/DSQ come from OpenF1's official classification (`/session_result`);
sprints score 8-7-6-5-4-3-2-1.

**Upgrading from an earlier deploy:** rows written before this was fixed
counted every session type and never recorded a DNF. Re-hydrate the weekends
you have loaded, then rebuild every season:

```bash
python -m app.etl refresh-stats --all-seasons
```

### Common failure modes

| Symptom | Cause | Fix |
|---|---|---|
| Web → API call returns CORS error | Browser origin is absent from `CORS_ORIGINS` | Add the exact scheme and host, including the port if present, then restart the API |
| `/healthz` returns HTTP 503 with `db: "error"` | API cannot query PostgreSQL | Verify the database is running and `DATABASE_URL` points to it |
| `Event loop is closed` in tests | Reusing async engine across TestClient loops | Use the `client` fixture from `tests/api/conftest.py` (NullPool override) |
| SSE chat stalls in browser | An intermediate proxy can buffer the stream | Point `NEXT_PUBLIC_API_BASE` at the API's public URL and rebuild the web app |
| `alembic upgrade head` errors "relation already exists" | Database schema and recorded revision have diverged | Inspect `alembic current` and the schema, then back up the data before repairing the revision. A volume reset deletes all data and is only appropriate for a disposable DB |
| Empty leaderboard | Session not hydrated | `python -m app.etl hydrate --year 2024 --gp "..." --session R` |
| Telemetry job reports a stale OpenF1 session key | OpenF1 renumbered a session | Run `python -m app.etl refresh-session-key --session-id <id>`, then retry the fetch |
| Hydration or telemetry reports an upstream 401 | OpenF1 declined unauthenticated access | Read the upstream detail in the CLI or SSE log and retry when access is available |
| First comparison is slow | One or both fastest laps require OpenF1 samples | Pre-fetch telemetry from the Pipeline or run `python -m app.etl fetch-telemetry --session-id <id>` |
| Race GAP values disagree with the classification | Older lap rows are missing `date_start` and fall back to summed lap durations | Apply migration 0009 and re-hydrate the race to backfill lap start times |
| Ghost Lap reports missing outline geometry | The circuit is missing seeded x/y coordinates | Run `python -m app.etl seed-circuits` with `data/circuits.json` available |
| Story uses distance labels or Corner Performance shows fewer turns | The circuit is using speed-based detection | Run `make seed-corners` when FastF1 publishes its official turn positions |

### Migration runbook

Create and verify a migration from `backend/` with its virtual environment
active:

```bash
cd backend
alembic revision -m "describe the schema change"
# Edit the new revision in alembic/versions/ and update app/db/models.py.
alembic upgrade head
pytest tests/test_schema.py -v
```

Postgres ENUM gotcha (the trap that hit us in 0005): when a new
`saved_analyses.kind` column uses `PgEnum(create_type=True)`,
SQLAlchemy issues its own `CREATE TYPE` even if you also wrote one
manually — duplicating it. Pattern used: create the ENUM explicitly
with `kind_enum.create(op.get_bind(), checkfirst=True)`, then use
`PgEnum(..., create_type=False)` on the column.

### Re-seeding prod

Run inside the deployed backend container with its database env configured.

```bash
cd /app/backend
bash scripts/hydrate_initial_data.sh 'Australian Grand Prix'
python -m app.etl hydrate --year 2026 --gp 'Australian Grand Prix' --session Q
python -m app.etl refresh-stats --season 2026
# Replace 4 with the hydrated session ID from the CLI output.
python -m app.etl fetch-telemetry --session-id 4
```

---

## Roadmap — not yet shipped

- **Web Mystery Driver prediction** — Streamlit supports prediction and
  SHAP explanations. The Next.js screen exposes model metrics and leaves
  the prediction controls disabled until a prediction API is available.
- **GraphQL `Query.me` + `Mutation.saveAnalysis`** — REST `/me/*` covers
  this fully today; GraphQL bindings can land additively.
- **Playwright web smoke tests in CI** — the web workflow currently checks
  type-checking, lint, and the production build.
- **Rate limiter is in-memory, per process** — with N uvicorn workers a
  client can get up to N× the limit; a Redis backend would make it exact
  and unblock multi-instance scaling. The pipeline job lock is likewise
  per container.
- **Streaming GraphQL subscriptions** — race chat uses SSE on REST;
  could move to GraphQL subscriptions when we have a second
  streaming use case.

---

## Credits

**Data sources**
- [OpenF1](https://openf1.org) — live + historical race telemetry REST API
- [FastF1](https://docs.fastf1.dev/) — Python F1 telemetry SDK + cache

**Libraries**
- FastAPI · Strawberry · SQLAlchemy · Alembic · Pydantic
- Next.js · React · Plotly · Tailwind
- XGBoost · SHAP · scikit-learn · pandas · numpy
- OpenAI (gpt-4o-mini)

**Design**
- Typography: [Space Grotesk](https://fonts.google.com/specimen/Space+Grotesk)
- Brand red: `#E8002D` (F1)

---

## Legacy Streamlit dashboard

The standalone dashboard includes Driver Radar, the interactive Mystery
Driver classifier, Race Dashboard, and Pipeline. Install the root
requirements and run `streamlit run streamlit_app.py` in the root environment.

- **MCP server details** — see [mcp/server.py](mcp/server.py) and the
  inline docstrings. Four tools: `list_sessions`, `list_drivers`,
  `get_fastest_lap_data`, `get_channel_comparison`. Run with
  `python mcp/server.py` over stdio or via the MCP Inspector:
  `npx @modelcontextprotocol/inspector python mcp/server.py`.
- **Google Drive artifact persistence** — see
  [src/drive_sync.py](src/drive_sync.py). OAuth 2.0 with `drive.file`
  scope. Tokens are stored locally in `data/.google_token.json`. The sync
  covers the dataset, dataset metadata, circuit geometry, model artifacts,
  evaluation figures, and the legacy LLM audit log.
- **ML training pipeline** — `python src/pipeline.py` to extract
  features from a FastF1 session; `python src/model.py` to train the
  XGBoost classifier with 5-fold stratified CV.
