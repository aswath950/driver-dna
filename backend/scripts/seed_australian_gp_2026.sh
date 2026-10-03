#!/usr/bin/env bash
# Wipe the local DB and reseed it with real 2026 Australian Grand Prix data
# (all sessions: FP1-FP3, Q, R) via the OpenF1 ETL. Replaces the old
# seed_demo.sql synthetic dataset. Unlike hydrate_initial_data.sh (which is
# purely additive across many races), this script truncates first, so
# re-running always leaves the DB in the same real-data state.
#
# Run from repo root:
#
#   bash backend/scripts/seed_australian_gp_2026.sh
#
# Idempotent — safe to re-run (truncates first, then hydrates from scratch).

set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> truncating existing data"
docker exec driver_dna_postgres psql -U dna -d driver_dna -c \
  "TRUNCATE driver_stats, lap_times, race_results, session_drivers,
   sessions, events, drivers, teams, circuits, seasons
   RESTART IDENTITY CASCADE;"

# Pin the interpreter. A bare `python` picks up whatever venv happens to be
# active — in this repo that is usually the *root* .venv (Streamlit deps),
# which has no sqlalchemy, so the ETL call dies at import.
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python"
  fi
fi

if ! "$PYTHON" -m app.etl --help >/dev/null 2>&1; then
  echo "error: '$PYTHON -m app.etl' is not runnable from $(pwd)." >&2
  echo "       Install the backend deps first:" >&2
  echo "         python -m venv .venv && .venv/bin/pip install -e \".[dev]\"" >&2
  echo "       (or set PYTHON=/path/to/python to choose the interpreter)." >&2
  "$PYTHON" -m app.etl --help >&2 || true
  exit 1
fi

echo "==> using interpreter: $PYTHON"

echo "==> hydrating 2026 Australian Grand Prix (all sessions)"
"$PYTHON" -m app.etl hydrate --year 2026 --gp "Australian Grand Prix"

echo "==> recomputing driver_stats for 2026"
"$PYTHON" -m app.etl refresh-stats --season 2026

echo "done."
