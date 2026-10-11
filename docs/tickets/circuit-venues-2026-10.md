# Circuit venue resolution (Oct 2026)

## Background

Reported symptom: choosing the 2026 Spanish Grand Prix shows the Barcelona
circuit. The race was held at the Madring in Madrid.

Findings:

- **Circuits are keyed by Grand Prix name.**
  - The keys of `data/circuits.json` and the `circuits.name` column are GP names from the 2024 calendar.
  - `SessionHydrator._resolve_circuit_id(meeting_name)` maps the hydrated meeting name through `CIRCUIT_NAME_ALIASES` to one of those keys.
- **GP names stopped identifying venues in 2026.**
  - "Spanish Grand Prix" was Barcelona-Catalunya (OpenF1 `circuit_key` 15) through 2025. From 2026 it is the Madring in Madrid (`circuit_key` 153). Barcelona's 2026 race is the "Barcelona Grand Prix".
  - The 2026 "Bahrain Grand Prix" (OpenF1 meeting 1308, 2–4 Oct) ran at Kuala Lumpur (`circuit_key` 12). Its official name is "FORMULA 1 GULF AIR BAHRAIN GRAND PRIX IN MALAYSIA 2026". The April Bahrain and Saudi Arabian rounds were cancelled.
- **The dev DB has both bugs.**
  - Event 9 (2026 Spanish GP, Q session 17) points at circuit 9 "Spanish Grand Prix". That circuit has Barcelona's outline, sector lines and 14 corners, with a length of 4.633 km.
  - Event 8 (2026 Bahrain GP, Q session 16) points at circuit 4 "Bahrain Grand Prix", which is Sakhir.
  - So the track map, ghost replay, corner labels and time-delta sector anchoring all use the wrong venue.
- **Corner seeding has the same flaw.**
  - `seed_circuit_corners` matches FastF1 schedule rows by event name, after `canonical_circuit_name`. If that fails, it falls back to the same name in the two previous seasons.
  - MultiViewer is FastF1's corner source, and it has no data for circuit 153 or 12 in 2026: `api.multiviewer.app/api/v1/circuits/153/2026` returns 404 "Circuit not found". So the 2026 attempt failed, and the fallback stored the 2025 "Spanish Grand Prix" corners (Barcelona) and the 2025 "Bahrain Grand Prix" corners (Sakhir).
  - **Latent bug.** FastF1's 2026 schedule has round 7 "Barcelona Grand Prix" (Location "Barcelona") and round 14 "Spanish Grand Prix" (Location "Madrid"). The alias maps "Barcelona Grand Prix" to "Spanish Grand Prix", so re-seeding a circuit that has a 2026 Barcelona event looks up the Madrid round.
- **Two other consumers of `circuits.json` look up by race name, for any year.**
  - `mcp/server.py`: the Track Map channel uses `CIRCUITS.get(race_name)`.
  - The legacy Streamlit race pipeline in `src/app.py`: `circuits.get(rp_gp)`, in four places around lines 1932–1972.
- **A venue-stable key already exists.**
  - OpenF1 `/sessions` and `/meetings` rows carry `circuit_key`, the F1 live-timing key, which is stable per venue.
  - FastF1 sessions report the same key in `session.session_info["Meeting"]["Circuit"]["Key"]`.
  - For each year, FastF1's schedule `Location` matches OpenF1's `location`.

## Status

| Ticket | Status | Branch | Merge commit |
|---|---|---|---|
| CV-1 | Done | `fix/circuit-venues` | 9e0f447 |
| CV-2 | Done | `fix/ghost-no-corner-moments` | 8413923 |
| CV-3 | Done | `feat/ghost-detected-corners` | 46a8250 |

## CV-1: Resolve circuits by venue; add the Madring and Kuala Lumpur

### 1. Venue metadata in `data/circuits.json`

Add two fields to every entry:

- `circuit_key`: an int.
- `locations`: every F1 location spelling seen for that venue.

The table below was verified against OpenF1 meetings and FastF1 schedules for 2023–2026.

| circuits.json key | circuit_key | locations |
|---|---|---|
| Australian Grand Prix | 10 | Melbourne |
| Bahrain Grand Prix | 63 | Sakhir |
| Saudi Arabian Grand Prix | 149 | Jeddah |
| Japanese Grand Prix | 46 | Suzuka |
| Chinese Grand Prix | 49 | Shanghai |
| Miami Grand Prix | 151 | Miami, Miami Gardens |
| Emilia Romagna Grand Prix | 6 | Imola |
| Monaco Grand Prix | 22 | Monaco, Monte Carlo |
| Canadian Grand Prix | 23 | Montréal |
| Spanish Grand Prix | 15 | Barcelona |
| Austrian Grand Prix | 19 | Spielberg |
| British Grand Prix | 2 | Silverstone |
| Hungarian Grand Prix | 4 | Budapest |
| Belgian Grand Prix | 7 | Spa-Francorchamps |
| Dutch Grand Prix | 55 | Zandvoort |
| Italian Grand Prix | 39 | Monza |
| Azerbaijan Grand Prix | 144 | Baku |
| Singapore Grand Prix | 61 | Marina Bay |
| United States Grand Prix | 9 | Austin |
| Mexico City Grand Prix | 65 | Mexico City |
| São Paulo Grand Prix | 14 | São Paulo |
| Las Vegas Grand Prix | 152 | Las Vegas |
| Qatar Grand Prix | 150 | Lusail |
| Abu Dhabi Grand Prix | 70 | Yas Island, Yas Marina |
| **Madring** (new) | 153 | Madrid |
| **Kuala Lumpur** (new) | 12 | Kuala Lumpur |

- **Leave existing data untouched.** Keep every existing key, and keep each entry's `x`, `y` and `sector_fractions` values identical.
- **Keep the file format.** The file is compact `json.dump` output with no trailing newline, and `json.dumps(json.load(f))` round-trips it byte for byte today. Keep it that way.

### 2. Two new venue entries

- **Madring:** from the 2026 Spanish Grand Prix race, FastF1 2026 round 14.
- **Kuala Lumpur:** from the 2026 Bahrain Grand Prix, FastF1 2026 round 16. It is built from **qualifying**, because FastF1's race lap timing for this event is out of step with its telemetry.
  - On every race lap, `LapStartTime` sits 19.6 s before the true line crossing (median over 1,117 laps). That moved the outline's start/finish about 1.15 km back along the lap, onto the back straight that runs parallel to the main straight, and shifted the sector lines by 0.21 of a lap.
  - OpenF1's car position at a lap start lands 365 m from the race-based start, but about 30 m from the qualifying-based one.
  - Qualifying, the Madring race and every 2024 race behind the original 24 outlines are consistent. Their median offsets are 0.16 s or less.
- **Same method as the existing entries:** use the driver with the most laps, take their fastest quick lap, resample to 500 points by distance, and derive the sector fractions from that lap.
- **New venues use OpenF1's `circuit_short_name` as their key,** because a GP name can move between venues. The existing 24 keys stay as they are, and "Spanish Grand Prix" keeps meaning Barcelona-Catalunya in this file.

Update `src/generate_circuits.py` so this is reproducible:

- Every entry it writes carries `circuit_key` from `session.session_info["Meeting"]["Circuit"]["Key"]` and `locations` from `[session.event["Location"]]`.
- Add a list of extra venues that aren't on the 2024 calendar, each given as (key, year, event, expected circuit_key):
  - ("Madring", 2026, "Spanish Grand Prix", 153)
  - ("Kuala Lumpur", 2026, "Bahrain Grand Prix", 12)
- If a loaded session's circuit key isn't the expected one, skip that entry with an error. Never write another venue's outline.
- Guard the reference lap's timing: `Sector1SessionTime − LapStartTime` must agree with `Sector1Time`, and the same for sector 2, within 0.5 s. If it doesn't, the session's lap starts are out of step with the telemetry the outline is sliced from, so skip it. Try the race first, then qualifying.
- Keep the skip-existing behaviour and the output format.

### 3. Shared resolver: `src/circuit_venues.py`

The backend, the MCP server and the legacy app all import `src/` modules, so the resolver goes in one shared module.

- Move `CIRCUIT_NAME_ALIASES` here and delete `backend/app/etl/circuit_aliases.py`. Update its imports.
- Add `resolve_circuit_name(circuits, *, circuit_key, meeting_name) -> str | None`, which resolves in this order:
  1. If `circuit_key` matches an entry's `circuit_key`, return that entry's key.
  2. Otherwise apply the alias to the meeting name. If `circuits` has that name and the entry's `circuit_key` differs from a given `circuit_key`, return `None`: this is a venue we hold no entry for, racing under a GP name we hold for another venue. Never borrow that venue's geometry.
  3. Otherwise return the aliased name. It may not be in `circuits`; callers keep their current handling for that case.
- Add `circuit_locations(circuits, name) -> frozenset[str]`, which returns an entry's locations casefolded, or an empty set if the name is unknown.
- Add a small `load_circuits()` helper for the repo's `data/circuits.json`.
- Unit tests go in `tests/test_circuit_venues.py` (the root suite).

### 4. Hydrate

- `run()` passes the session row's `circuit_key` to `_resolve_circuit_id(meeting_name, circuit_key=...)`. It may be missing or NaN; treat that as `None`.
- `_resolve_circuit_id` resolves through `resolve_circuit_name`:
  - If that returns `None`, log a warning naming the meeting and the `circuit_key`, then use "Unknown".
  - Otherwise keep the current logic: find the DB row by name, backfill its geometry, create it from `circuits.json`, or else fall back to "Unknown".
- The event name stays the OpenF1 meeting name.
- Update the comments and the warning text that say circuits match by name or alias.

### 5. Corner seeding

- **Circuits with `locations` in `circuits.json`:** match FastF1 schedule rows on `Location` (casefolded) in each candidate year, and ignore the event name.
  - If several rows share that location in one year, prefer the row whose `EventName` matches the candidate name, otherwise the earliest by round.
  - Future-dated rows are still skipped.
- **Circuits without `locations`** (for example "Unknown", or test rows): keep the current event-name match, including the alias.
- **Result:**
  - The Madring tries only (2026, round 14), because there is no Madrid row in 2024 or 2025.
  - MultiViewer has no data for it, so its corners stay NULL and `corner_service` falls back to speed-based detection.
  - Every hydrate of that event retries `seed_for_event`, so official corners land once MultiViewer publishes them.
  - A circuit with a 2026 "Barcelona Grand Prix" event resolves to round 7.

### 6. MCP server and legacy app

- **`mcp/server.py` Track Map:** resolve with `resolve_circuit_name(CIRCUITS, circuit_key=<circuit_key of the resolved session row>, meeting_name=race_name)`. Pass the key through from `_resolve_session`, keeping the public tool signatures unchanged. Update the comment that says the keys match OpenF1 race names.
- **`src/app.py` race pipeline:** resolve once from the `circuit_key` in `st.session_state["rp_available_sessions"]` plus `rp_gp`, and reuse the result in all four places.

### 7. Docs

- **README seed-circuits section:** say that circuits match by OpenF1 `circuit_key` (the venue) and that entries carry `circuit_key` and `locations`. New venues are keyed by `circuit_short_name`. MultiViewer may lag for new venues, and when it does, corners come from speed-based detection.

### Acceptance

- **Resolver unit tests:**
  - A key match wins over the name: 153 gives Madring, and 15 gives "Spanish Grand Prix" for both "Spanish Grand Prix" and "Barcelona Grand Prix".
  - A conflict returns `None`: use a synthetic dict with no key-12 entry, and resolve "Bahrain Grand Prix" with key 12.
  - The name-only fallback works, including the alias.
  - An unknown name passes through unchanged.
- **Hydrate tests:**
  - A sessions frame with `circuit_key` 153 and meeting "Spanish Grand Prix" links the event to the Madring circuit row, with geometry from `circuits.json`.
  - Key 15 with "Barcelona Grand Prix" links to the "Spanish Grand Prix" row.
  - An unknown key with a conflicting name links to "Unknown".
  - Existing tests still pass.
- **Corner seeding tests** (schedule fixtures include `Location`):
  - A Madring circuit with candidates for 2026, 2025 and 2024 only calls `get_session(2026, 14, ...)`.
  - A Barcelona circuit with a 2026 "Barcelona Grand Prix" event uses round 7, not 14.
  - Circuits without `locations` behave as before.
- **`circuits.json` checks:**
  - It has 26 entries.
  - Every entry has a unique int `circuit_key` and a non-empty `locations`.
  - The 24 original entries' `x`, `y` and `sector_fractions` are identical to main.
  - The Madring and Kuala Lumpur entries each have:
    - 500-point `x` and `y`
    - `0 < s1 < s2 < 1`
    - an outline that closes
    - a perimeter within 2% of their reference lap's telemetry distance, and clearly different from Barcelona's and Sakhir's
- **MCP:** a Track Map test where `circuit_key` 153 with "Spanish Grand Prix" injects the Madring outline.
- **Gates:**
  - backend `ruff check` and the full backend suite
  - the root legacy suite
  - no web changes

## CV-2: Honest Story copy when a circuit has no corner map

Found while verifying CV-1. The Madring and Kuala Lumpur have no corner map yet, because MultiViewer hasn't published one, so `circuits.corners` and `length_km` are NULL. `detect_moments` therefore returns nothing (it needs `lap_length_m`), and the payload's `track.corners` is empty.

The Story view then claims "No decisive moments — these laps are within a few hundredths of a second everywhere". That isn't true:

- At the Madring (session 17), NOR vs ANT swings by up to 0.398 s within the lap.
- At Kuala Lumpur (session 16), VER vs HAM swings by up to 0.493 s.

Fix, web only:

- **Add a pure helper in `web/lib/ghost/story.ts`**, e.g. `noMomentsText(hasCornerMap: boolean)`.
  - With a corner map, it returns the existing sentence.
  - Without one, it says moments are measured corner by corner and this circuit has no corner map yet.
  - Cover both branches in `story.test.ts`.
- **Render it from `InsightCard`'s null-moment branch.** Add a prop, and have `StoryView` pass `payload.track.corners.length > 0`.
- **Leave everything else alone.** No backend change, and no other copy changes.

Gates: `npm test`, `npm run lint`, and `npx tsc --noEmit` in the worktree.

## CV-3: Story moments from speed-detected corners when a circuit has no corner map

The Madring and Kuala Lumpur have no official corners and no `length_km` until MultiViewer publishes them, so the ghost Story shows no moments. Detect corners from speed instead, take the lap length from the outline, and label moments by distance. Detected corners have no official turn numbers, so never write "Turn N" for them.

### Backend: `ghost_service.build_ghost_lap_payload`

Choose a corner source:

- **`official`:** `circuit.corners` is non-empty and `circuit.length_km` is set. This is today's path, unchanged: the same moments and the same track corner marks. The AUS fixture must stay byte-identical.
- **`detected`:** every other case.
  - **Lap length:** `circuit.length_km * 1000` if it is set. Otherwise use the outline perimeter: a new pure helper `outline_length_m(x, y)` sums the segment lengths of the circuit's x/y and divides by 10, since FastF1 units are 1/10 m. Round to 0.1 m. It gives about 5347 m for the Madring and 5490 m for Kuala Lumpur.
  - **Corners:** run `corner_compute.detect_corners_from_speed` on the element-wise mean of both drivers' cleaned speed traces (`ch_a["speed_raw"]`, `ch_b["speed_raw"]`, both on the 400-point grid). Using the mean means swapping A and B gives the same corners. Map each detected corner to `{"number": i + 1, "letter": "", "distance_m": apex_frac * lap_length_m}`.
  - Call `detect_moments(..., corner_labels="distance")`.
  - The track geometry keeps official corners only. Pass `corners=None`, so detected corners never appear on the map or the lap-distance chart.
- **`none`:** detection found no corners, or there is no usable lap length.

Payload and schema changes:

- Add `"corner_source": "official" | "detected" | "none"` to the payload and to `GhostLapPayload` in `api/v1/schemas/analytics.py`, as a `Literal`.
- `lap_length_m` is the length actually used, so the web's metres interval also works on these circuits.

### Backend: `ghost_moments.detect_moments`

- Add `corner_labels: Literal["turns", "distance"] = "turns"`. In `"turns"` mode the output stays byte-identical to today.
- **`"distance"` copy.** `{km}` is the corner's distance in km, one decimal, e.g. "1.2". If a span's first and last corners round to the same km, use the single-km form.
  - **Zone title:** "Corner at 1.2 km" for one corner, "Corners at 1.2–1.8 km" for several. Use an en dash (`_EN_DASH`).
  - **Zone phrase in headlines:** "the corner at 1.2 km" or "the corners at 1.2–1.8 km". A gain headline reads "{name} gains {x}s through the corners at 1.2–1.8 km".
  - **Opening:** title "Line to the first corner"; headline "{name} leads by {v}s into the first corner".
  - **Comeback:** title "{km} km to the line"; headline "{name} claws back {x}s from {km} km to the line". Here `{km}` is the lap distance at the peak, `f_peak * L`.
- Add a short note on the two label modes to the module docstring.

### Web

- **`lib/ghost/types.ts`:** add `corner_source: "official" | "detected" | "none"` to `GhostLapPayload`, and set `"official"` in `lib/ghost/fixtures.ts`.
- **`StoryView`:**
  - Pass `hasCornerMap={payload.corner_source !== "none"}`, replacing the `track.corners.length` check from CV-2.
  - When `corner_source === "detected"`, show a short caption by the Story subtitle: "Corners detected from speed: no official corner map for this circuit yet".
  - Put that string in a pure helper in `lib/ghost/story.ts`, e.g. `cornerSourceNote(source): string | null`, with a vitest test.
- No other view changes.

### Tests

- **`test_ghost_moments.py`:** unit tests for distance mode, covering the opening, a single-corner gain, a span gain, the km collapse and the comeback. The existing fixture test guards turns mode.
- **`test_ghost_service.py`:** `outline_length_m` against a shape with a known perimeter, the detected-corner mapping, and A/B symmetry (the same corner distances when the drivers are swapped).
- **`test_v1_ghost_lap.py`:**
  - A circuit with `corners` and `length_km` NULL returns `corner_source == "detected"`, `track.corners == []`, and `lap_length_m` equal to the outline perimeter. Any moments use km labels and never "Turn".
  - Existing payloads report `"official"`.

Gates:

- backend `pytest` and `ruff check`
- web `vitest`, `npm run lint` and `npx tsc --noEmit`
