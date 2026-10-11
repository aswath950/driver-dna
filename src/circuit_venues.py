"""Resolve a session to a circuit entry in ``data/circuits.json`` by venue.

GP names stopped identifying venues in 2026 ("Spanish Grand Prix" moved from
Barcelona-Catalunya to the Madring in Madrid, and the "Bahrain Grand Prix" ran
at Kuala Lumpur), so entries carry the F1 live-timing ``circuit_key`` (the
OpenF1 ``/sessions`` and ``/meetings`` field, stable per venue) and the
``locations`` spellings F1 uses for the venue. Resolve by key first and fall
back to the meeting name only when no key is available or it matches nothing.

Shared by the backend ETL, the MCP server and the legacy Streamlit app, so it
imports nothing outside the standard library.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CIRCUITS_PATH = Path(__file__).resolve().parent.parent / "data" / "circuits.json"

# OpenF1 occasionally labels a meeting differently from the name used as the
# key in ``data/circuits.json`` (and the seeded ``circuits`` table). Map those
# OpenF1 meeting names to the circuits.json keys. Keyed case-insensitively.
# Extend as new mismatches surface.
CIRCUIT_NAME_ALIASES: dict[str, str] = {
    "barcelona grand prix": "Spanish Grand Prix",
}


def load_circuits(path: Path | None = None) -> dict[str, dict]:
    """Load ``data/circuits.json``; an absent file yields an empty dict."""
    src = path or CIRCUITS_PATH
    if not src.exists():
        return {}
    with src.open() as fh:
        return json.load(fh)


def coerce_circuit_key(value: Any) -> int | None:
    """Normalise an OpenF1 ``circuit_key`` cell (int, numpy int, float, NaN, None) to an int."""
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def canonical_circuit_name(name: str | None) -> str | None:
    """Map an OpenF1 meeting name to its circuits.json name.

    Returns ``name`` unchanged when no alias applies (and ``None`` for ``None``).
    """
    if name is None:
        return None
    return CIRCUIT_NAME_ALIASES.get(name.strip().lower(), name)


def resolve_circuit_name(
    circuits: dict[str, dict],
    *,
    circuit_key: int | None,
    meeting_name: str | None,
) -> str | None:
    """Return the ``circuits`` key for a session's venue, or None for an unheld venue.

    1. A ``circuit_key`` that matches an entry's ``circuit_key`` wins over the name.
    2. Otherwise the aliased meeting name is looked up. If ``circuits`` has that
       name but for a different ``circuit_key``, this is a venue we hold no entry
       for, racing under a GP name we hold for another venue: return None rather
       than borrow that venue's geometry.
    3. Otherwise return the aliased name, which may not be in ``circuits``
       (callers keep their own handling for that case).
    """
    circuit_key = coerce_circuit_key(circuit_key)
    if circuit_key is not None:
        for name, body in circuits.items():
            if body.get("circuit_key") == circuit_key:
                return name
    canonical = canonical_circuit_name(meeting_name)
    if not canonical:
        return None
    entry = circuits.get(canonical)
    if (
        entry is not None
        and circuit_key is not None
        and entry.get("circuit_key") not in (None, circuit_key)
    ):
        return None
    return canonical


def circuit_locations(circuits: dict[str, dict], name: str | None) -> frozenset[str]:
    """Casefolded F1 location spellings for an entry; empty when the name is unknown."""
    entry = circuits.get(name) if name is not None else None
    if not entry:
        return frozenset()
    return frozenset(str(loc).casefold() for loc in entry.get("locations") or ())
