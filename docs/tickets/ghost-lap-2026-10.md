# Ghost lap replay — implementation tickets (2026-10)

Feature idea #6. Two drivers' fastest laps from one session are animated together on the
track map, so you can watch where one car pulls away from the other.

The design prototypes are on a private Claude Design canvas:
https://claude.ai/artifact/9gk4XTsR138zjxcM2xaNch. Four of them are being built:

| Template | What it is |
|---|---|
| **A · Broadcast** | Full-width track map with both cars, a live-gap timing tower and a lap-time/sector overlay. |
| **F · Cockpit + Analyst** | Two cockpit panels (speed gauge, rev lights, gear, pedals, sectors) around a mini-sector dominance map, above a full-width lap-distance telemetry chart with a mini-sector lane. |
| **D · Story mode** | The replay zooms into up to four key moments, pauses on an insight card for each, and finishes on a result card. |
| **E · Share clip** | A 9:16 card that plays the lap at 3×. It can be downloaded as a video (MP4 where the browser supports it, otherwise WebM) or as a PNG of the final frame. |

The user's decisions (2026-10-11):

- **Placement.** The replay gets its own page, `/race/[sessionId]/ghost`. It has driver pickers and a Broadcast / Cockpit + Analyst / Story switcher, and Share clip opens as a modal. The URL deep-links the driver pair and the view (`?a=<driver_id>&b=<driver_id>&view=broadcast|cockpit|story`). The page is linked from the Telemetry Comparison card on the race dashboard.
- **Story moments are rule-based.** The backend finds the biggest gap swings per corner zone and writes templated headlines. The output is deterministic and unit-tested; no LLM is involved.
- **Share clip** is recorded in the browser (canvas + MediaRecorder). There is no server-side video rendering.

## Shared conventions

- **Lap fraction `f` ∈ [0, 1]** is the position along a driver's own lap: 0 is the timing line and 1 is the line again. Every per-lap array has `n_points` = 400 samples (`telemetry_compute.N_POINTS`), and index `i` ↔ `f = i / 399`.
- **`t[i]`** is the seconds since the timing line when the driver reached fraction `f_i`. It is the existing `cumtime` from `telemetry_compute.process_car_data`, rescaled so that `t[0] = 0` and `t[-1] = lap_time`, and it never decreases.
- **`gap[i] = driver_b.t[i] − driver_a.t[i]`.** A positive value means A reached that point first, so A is ahead.
- **Replay time `τ`** runs from 0 to `max(lap_time_a, lap_time_b)`. To find where a car is at time τ, invert its `t` with a binary search on the array to get `f`, then look up the track point at `f`. Leader = the car with the larger `f`. The live gap is `|gap(f_lead)|` in seconds, and `(f_lead − f_trail) × lap_length_m` in metres.
- **Mini-sectors.** The lap is split into 25 equal fractions. A mini-sector counts as decided once the trailing car has passed its end: `end ≤ f_trail + 1e-6`.
- **Track geometry** is in a normalised SVG space: y points down, `max(width, height) = 1000`, and the minimum of the bounding box is at 0. Point `i` of 1000 sits at lap fraction `i / 999`, and point 0 is the same as point 999: the timing line. Points run in driving direction. The frontend fits this space into each view's box, optionally rotated by 90° (see GL-3).

## Phasing and branches

| Ticket | Branch | Depends on | Phase |
|---|---|---|---|
| GL-1 | `feat/ghost-lap-endpoint` | — | 1 |
| GL-2 | `feat/ghost-lap-moments` | — | 1 |
| GL-3 | `feat/ghost-lap-web-foundation` | the GL-1 contract (in this doc) | 1 |
| GL-4 | `feat/ghost-lap-broadcast` | GL-3 merged | 2 |
| GL-5 | `feat/ghost-lap-cockpit-analyst` | GL-3 merged | 2 |
| GL-6 | `feat/ghost-lap-story` | GL-3 (and GL-2 wired into GL-1) merged | 2 |
| GL-7 | `feat/ghost-lap-share-clip` | GL-3 merged | 2 |

Each ticket gets one branch off local `main`. Branches are reviewed and merged locally, and nothing is pushed. Wiring `detect_moments` (GL-2) into the GL-1 payload happens at merge time, so neither ticket edits the other's files.

**Dependency on the time-delta alignment fix** (`fix/time-delta-alignment`, being built in another session). That fix changes how `cumtime` lines up between two laps. The ghost replay inherits the fix automatically as long as GL-1 builds `t` from the shared compare helpers and does not compute its own alignment. Final verification of gap accuracy waits until that fix has merged.

---

## API contract — `GET /api/v1/sessions/{session_id}/ghost-lap?driver_a=<id>&driver_b=<id>`

```text
GhostLapPayload
  session_id        int
  year              int                    seasons.year
  event_name        str                    events.name            e.g. "Australian Grand Prix"
  session_type      str                    sessions.type          "FP1".."R"
  circuit_name      str                    circuits.name
  n_points          int                    400
  lap_length_m      float | null           circuits.length_km * 1000
  sector_fractions  [float, float]         where S2 and S3 start, as lap fractions
  driver_a          GhostDriver
  driver_b          GhostDriver
  gap               float[400]             driver_b.t - driver_a.t, 3 dp; > 0 means A ahead
  mini_sectors      GhostMiniSector[25]
  track             GhostTrack
  moments           GhostMoment[0..4]      chronological; [] until GL-2 is wired in

GhostDriver
  driver_id         int
  code              str                    "RUS"
  full_name         str                    title case, "George Russell"
  last_name         str                    title case, "Russell" (last word of full_name)
  team_name         str | null
  color             str                    "#RRGGBB"; already differentiated from the other driver
  car_number        int
  lap_number        int | null             the fastest lap that was used
  lap_time          float                  seconds, 3 dp
  sector_times      [float, float, float] | null   official, lap_times.sector{1,2,3}_ms / 1000; null if any is missing
  t                 float[400]             seconds since the line, 3 dp, t[0] = 0, non-decreasing, t[-1] = lap_time
  speed             float[400]             km/h, 1 dp
  throttle          int[400]               0..100
  brake             int[400]               0 or 1 (resampled value >= 50 -> 1)
  gear              int[400]
  rpm               int[400]
  rpm_max           int                    max(rpm)

GhostMiniSector
  index             int                    0..24
  start, end        float                  lap fractions, j/25 and (j+1)/25
  winner            "a" | "b"              smaller time across the window; ties go to "a"
  margin            float                  |dt_a - dt_b| in seconds, 3 dp

GhostTrack
  width, height     float                  bounding box after normalisation; max(width, height) = 1000
  x, y              float[1000]            normalised SVG coordinates, 1 dp
  corners           GhostCorner[]          sorted by fraction
  sectors           GhostSectorMark[3]     S1 (at the line), S2, S3

GhostCorner
  number            int
  letter            str                    "" or "a"
  label             str                    f"{number}{letter}"
  fraction          float                  distance_m / lap_length_m
  x, y              float                  track point at that fraction
  nx, ny            float                  unit outward normal, for placing labels off the track

GhostSectorMark
  label             "S1" | "S2" | "S3"
  fraction          float                  0, sector_fractions[0], sector_fractions[1]
  x, y              float
  nx, ny            float                  unit outward normal (for the label)
  tx, ty            float                  unit tangent in driving direction (the tick is drawn across it)

GhostMoment
  kind              "opening" | "gain" | "comeback"
  title             str                    "Turns 3–5"
  headline          str                    "Russell gains 0.16s through Turns 3–5"
  gainer            "a" | "b"
  swing             float                  seconds, 3 dp, always >= 0
  stat_label        str                    "Speed at the line" | "Minimum speed"
  stat_a, stat_b    int                    km/h
  gap_start         float                  gap at start_fraction, 3 dp
  gap_end           float                  gap at end_fraction, 3 dp
  start_fraction    float                  4 dp
  end_fraction      float                  4 dp
  t_enter           float                  min(t_a(start), t_b(start)), 3 dp
  t_exit            float                  max(t_a(end), t_b(end)), 3 dp
```

Errors use the existing RFC 7807 envelope:

- **400** when `driver_a == driver_b`.
- **404** for an unknown session, or a driver who is not in the session.
- **503** when there is no circuit, no `sector_fractions`, no outline x/y, or OpenF1 returned no usable telemetry. An `OpenF1AuthError` is also returned as a 503, wrapped the way `compare_track_map` does it.

---

## GL-1 (P1): Ghost lap endpoint

**Problem.** The replay needs two time-aligned laps in one payload: every channel on a shared lap-fraction grid, plus the track outline in driving order, corner and sector marks, and the mini-sector winners. The existing compare endpoints each return a single Plotly figure, so none of them carries this.

**Fix.**

- **Service.** New module `backend/app/services/ghost_service.py`. Its entry point is `async def build_ghost_lap_payload(db, *, session_id, driver_a_id, driver_b_id) -> dict`.
  - Reuse the helpers in `compare_service` without editing that module, so this ticket doesn't conflict with the alignment fix: `_resolve_session_key`, `_resolve_driver`, `_differentiate_colors`, `_load_circuit`, `_fetch_fastest_lap_data`, `_fetch_laps_or_raise`.
  - Put the two-phase cache-first fetch (copied from `build_track_map_payload`) in one private function, `_load_pair(...) -> (data_a, data_b)`, so it can be swapped out when the alignment fix lands.
  - Session metadata (year, event name, session type) comes from Session → Event → Season. Driver `full_name` and team name come from Driver and from SessionDriver → Team.
  - Official sector times come from `lap_times` for the lap that was used (`data["lap_number"]`). Return null if any of the three is missing.
- **Channels.**
  - `t` = `cumtime`. Rescale it so `t[-1] = lap_time` when `t[-1] > 0`, then apply `np.maximum.accumulate` and set `t[0] = 0`.
  - Fill non-finite values from the nearest finite sample. If a channel is all non-finite, fill it with 0.
  - Throttle: round and clip to 0..100. Brake: `1 if v >= 50 else 0`. Gear and rpm: round to int.
- **Mini-sectors.** For each of the 25 windows, `dt_x = interp(t_x, end) − interp(t_x, start)`. Implement this as a pure function `mini_sectors(t_a, t_b, n=25)`.
- **Track geometry.** Implement as a pure function, `build_track_geometry(x, y, *, corners, lap_length_m, sector_fractions, n=1000, target_aspect=1.9)`:
  1. Close the outline: append point 0 if the last point is more than 1e-6 away from it.
  2. Resample `n` points evenly by arc length over the closed loop (`np.linspace(0, S, n)`), so the last point equals the first.
  3. Rotate with `telemetry_compute._rotate_circuit_to_fit(x, y, target_aspect=target_aspect)`.
  4. Flip y for SVG (`y = −y`).
  5. Shift so the minimum of the bounding box is at 0, then scale so `max(width, height) = 1000`.
  6. `idx(f) = clip(round(f × (n−1)), 0, n−1) % (n−1)`. The modulo means `f = 1` maps to point 0.
  7. Outward normal at point `i` with spread `k`: `o = P[i] − (P[(i−k) % (n−1)] + P[(i+k) % (n−1)]) / 2`, normalised. If its length is under 1e-6, use the tangent's perpendicular instead.
  8. Tangent at point `i`: `P[(i+3) % (n−1)] − P[(i−3) % (n−1)]`, normalised.
  9. Corners with `0 ≤ distance_m ≤ lap_length_m` go at `idx(distance_m / lap_length_m)` with the normal at `k=8`. Without `lap_length_m`, return `corners = []`.
  10. Sectors go at `f = 0`, `sector_fractions[0]` and `sector_fractions[1]`, with the normal at `k=20` and the tangent from step 8.
  11. Round coordinates to 1 dp and normals and tangents to 4 dp.

  The reference implementation is `build_view` in the prototype script `prep_ghost_data.py` (outward, tangent, corner and sector placement). It used one fixed box per view; this ticket returns a single normalised space instead.
- **Schemas.** Add `GhostDriver`, `GhostMiniSector`, `GhostCorner`, `GhostSectorMark`, `GhostTrack`, `GhostMoment` and `GhostLapPayload` (all `ORMModel`) to `backend/app/api/v1/schemas/analytics.py`. Use `Literal` for the `"a"`/`"b"` fields and for `kind`.
- **Router.** Add `GET /sessions/{session_id}/ghost-lap` to `backend/app/api/v1/routers/analytics.py`, following the pattern of `compare_track_map`: query params `driver_a` and `driver_b`; responses 400, 404 and 503; the same `OpenF1AuthError` wrap; return `GhostLapPayload.model_validate(payload)`. Update the module docstring's route list.
- **Moments.** Set `moments = []` with a `# GL-2 wires detect_moments here` comment. Do not create `ghost_moments.py`.

**Acceptance.**

- New API tests in `backend/tests/api/test_v1_ghost_lap.py`. Model their fixture on `compare_session` in `test_v1_analytics.py`, mocking OpenF1 `/sessions`, `/laps` and `/car_data` with `responses`. The fixture must seed `circuits.x/y`, `length_km`, `sector_fractions` and `corners` for the session's circuit.
  - The happy path returns 200, and the payload passes all of these checks:
    - every per-lap array has 400 points
    - `t[0] == 0`, `t` never decreases, and `t[-1] == lap_time`
    - `gap == t_b − t_a` within rounding
    - brake values are all 0 or 1, throttle values are ints in 0..100, and the two colours differ
    - there are 25 mini-sectors, each with winner `"a"` or `"b"`
    - the track has 1000 points, `x[0] == x[-1]` and `y[0] == y[-1]`, `max(width, height) == 1000`, and the minimum x and minimum y are both 0
    - there are 3 sector marks and the expected number of corners
    - every normal and tangent has unit length
    - `moments == []`
  - Same driver returns 400. An unknown session returns 404. A driver who isn't in the session returns 404. A circuit without x/y returns 503.
- New unit tests in `backend/tests/services/test_ghost_service.py` for `build_track_geometry` (closure, normalisation, start point, y flip, normal direction on a known shape such as a circle), `mini_sectors` (winner, tie goes to `"a"`, margin) and the nearest-finite fill.
- These all pass: `ruff check app tests`, the full backend suite, and the existing OpenAPI tests. The new path shows up in `/openapi.json`.

**Files.** `backend/app/services/ghost_service.py` (new), `backend/app/api/v1/schemas/analytics.py`, `backend/app/api/v1/routers/analytics.py`, `backend/tests/api/test_v1_ghost_lap.py` (new), `backend/tests/services/test_ghost_service.py` (new).

---

## GL-2 (P1): Story moments detector

**Problem.** Story mode needs up to four "key moments": where the lap was won and lost, with a headline and a stat for each. They must be deterministic and testable, so the detection is rule-based.

**Fix.** New pure module `backend/app/services/ghost_moments.py` (NumPy only, no I/O):

```python
def detect_moments(
    *, t_a, t_b, speed_a, speed_b,      # sequences of equal length N (index i <-> f = i/(N-1))
    corners,                            # [{"number": int, "letter": str | None, "distance_m": float}]
    lap_length_m: float,
    name_a: str, name_b: str,           # last names, used in headlines
    max_moments: int = 4,
) -> list[dict]                         # GhostMoment dicts (see the contract), chronological
```

**Algorithm.** It must match exactly; the fixture test pins the output.

1. Compute `gap = t_b − t_a`. `g(f)`, `T_a(f)` and `T_b(f)` are linear interpolations on the grid `f_i = i/(N−1)`. Return `[]` if `N < 2`, if `lap_length_m` is not positive, or if any value in `t_a`/`t_b` is non-finite.
2. Keep corners with `0 ≤ distance_m ≤ L` and sort them by distance. Each corner's `label = f"{number}{letter or ''}"` and `f = distance_m / L`.
3. **Groups.** Walk the corners in order. A corner joins the current group when `distance_m − group.last_m < 260`; otherwise it starts a new group.
4. **Zones.** One zone per group:
   - `f0 = max(0, (first_m − 170) / L)` and `f1 = min(1, (last_m + 110) / L)`
   - `label` is `"Turn X"` for one corner, or `"Turns X–Y"` with an en dash (U+2013) for more
   - `change = g(f1) − g(f0)`
5. `corner_label(f0, f1, fallback)` takes the corners with `f0 ≤ f ≤ f1` and returns `"Turn X"`, `"Turns X–Y"`, or `fallback` when there are none.
6. `zone_min(arr, f0, f1) = int(round(nanmin(arr[i0 : i1 + 1])))`, where `i = int(round(f × (N−1)))`. If the slice is all-NaN, return 0.
7. **Moment record.**
   - `swing` and `gap_start`/`gap_end` (= `g(f0)`/`g(f1)`) are rounded to 3 dp.
   - `start_fraction`/`end_fraction` are rounded to 4 dp.
   - `t_enter = min(T_a(f0), T_b(f0))` and `t_exit = max(T_a(f1), T_b(f1))`, both rounded to 3 dp.

   Two moments overlap when `f0 < other.end_fraction and other.start_fraction < f1`. Moments that only touch at an endpoint do not overlap.
8. **Opening.** If there is at least one corner and `f_open = min(1, cs[0].m / L) > 0`, take `v = g(f_open)`, the gap at the first corner. If `|v| > 0.05`, add an opening moment:
   - span: from 0 to `f_open`
   - leader: `"b"` if `v < 0`, else `"a"`
   - title: `f"Line to Turn {cs[0].label}"`
   - headline: `f"{leader_name} leads by {abs(v):.2f}s into Turn {cs[0].label}"`
   - gainer: the leader; swing: `|v|`
   - stat: `"Speed at the line"`, with `round(speed_a[0])` and `round(speed_b[0])`

   Then, if the first zone straddles Turn 1 (`zones[0].f0 < f_open < zones[0].f1`), clip it so it measures only what happens after Turn 1 and cannot overlap the opening: set `zones[0].f0` to the opening's stored (4 dp) `end_fraction`, and recompute `zones[0].change = g(f1) − g(f0)`. Using the stored value matters: with the unrounded `f_open` the overlap test sees a 1e-5 overlap and wrongly drops the zone. With no corners there is no opening.
9. **Ranked zones.** The zones with `|change| ≥ 0.03`, sorted by `|change|` descending. The sort must be stable.
10. **Gains.** Walk the ranked zones and skip any that overlap a chosen moment. Take up to 2.
    - gainer: `"a"` if `change > 0`, else `"b"`
    - title: the zone label
    - headline: `f"{name} gains {abs(change):.2f}s through {label}"`
    - stat: `"Minimum speed"`, with `zone_min` for each driver
11. **Comeback.** Over the whole lap, take `jm = argmax |gap|`, `f_peak = jm / (N−1)` and `swing = |gap[−1]| − |gap[jm]|`. Add a comeback if `f_peak < 0.97`, `swing < −0.05`, and `[f_peak, 1]` doesn't overlap a chosen moment:
    - trailer: `"b"` if `gap[jm] > 0`, else `"a"`
    - `lbl = corner_label(f_peak, 1, "the final sector")`
    - title: `f"{lbl} to the line"`
    - headline: `f"{name} claws back {abs(swing):.2f}s from {lbl} to the line"`
    - gainer: the trailer; swing: `|swing|`
    - stat: `"Minimum speed"` over `[f_peak, 1]`
12. **Fill.** Walk the ranked zones again and add non-overlapping ones as `gain` moments until there are `max_moments`.
13. Sort by `start_fraction` and truncate to `max_moments`.

The reference prototype is the "story chapters" section of `prep_ghost_data.py`. This ticket generalises it by adding the overlap rule, the 0.03 s minimum and the fill step.

**Acceptance.**

- `backend/tests/services/test_ghost_moments.py` loads `backend/tests/fixtures/ghost/aus_2026_q_rus_nor.json` (2026 Australian GP qualifying, Russell vs Norris, FastF1-aligned laps). It asserts that `[{kind, gainer, headline}]` equals the fixture's `expected`:
  - `Norris leads by 0.14s into Turn 1`
  - `Russell gains 0.16s through Turns 3–5`
  - `Russell gains 0.14s through Turns 6–8`
  - `Norris claws back 0.13s from Turns 13–14 to the line`

  It also checks every field of every moment: types, rounding, `t_enter < t_exit`, no overlaps, and chronological order.
- Synthetic tests cover:
  - identical laps → `[]`
  - no corners → no opening; only the comeback, with its fallback label
  - the 0.05 s opening threshold is exclusive
  - `f_peak ≥ 0.97` → no comeback
  - an overlapping comeback is skipped
  - fill up to 4
  - `max_moments` is respected
  - en-dash labels
  - lettered corners (`"9a"`)
  - non-finite `t` → `[]`
- `ruff check app tests` passes. The new tests pass. They can run with `--noconftest` because they are pure.

**Files.** `backend/app/services/ghost_moments.py` (new), `backend/tests/services/test_ghost_moments.py` (new). The fixture is already committed.

---

## GL-3 (P1): Web foundation — page, data, replay engine, shared pieces

**Problem.** All four templates share the same plumbing:

- a page with driver pickers and a view switcher that keeps the URL in sync
- the typed API call
- the replay maths (inverting time to position, interpolation, leader and gap, sector and mini-sector state)
- the track fitting
- the replay clock
- the track map and transport controls

Building these once means the four view tickets can run in parallel without touching shared files.

**Fix.**

- **Route.** `web/app/race/[sessionId]/ghost/page.tsx` (server component).
  - Load `apiServer.getSession(sid)` and `apiServer.getLeaderboard(sid)`, the same way the race page does. If the session is missing, redirect to `RACE_PICKER_PATH`.
  - Build `drivers = [{id, code, full_name, team_name}]` in leaderboard order.
  - Read `searchParams.a`, `searchParams.b` and `searchParams.view`. A driver id is only valid if it is in the list; default A and B to the first two drivers. Default the view to `broadcast`.
  - Render `<GhostLapClient sessionId drivers initialA initialB initialView />`.
  - If there are fewer than 2 drivers, render an empty state.
- **`web/components/ghost/GhostLapClient.tsx`** (client component).
  - **Header.** A back link "← Race dashboard" to `/race/{id}`. Title `"{lastA} vs {lastB}"` and subtitle `"{sessionLabel} · fastest laps"`; both appear once data has loaded.
  - **Controls.** The Driver A select, a swap button (accessible label "Swap drivers"), the Driver B select, and a view segmented control: buttons with `aria-pressed` labelled Broadcast / Cockpit + Analyst / Story. A **Share clip** button opens `ShareClipModal`.
  - **URL sync.** When A, B or the view changes, update the URL with `window.history.replaceState` (Next 14.2 syncs it with the router) and do not trigger a server round trip.
  - **Fetching.** Call `apiClient.ghostLap(sessionId, a, b)` with request-race protection: an `AbortController`, or ignoring stale responses.
    - If A === B, skip the fetch and show "Pick two different drivers".
    - Show a loading state. If loading takes more than 1.5 s, add "Fetching telemetry from OpenF1 — the first load can take a few seconds".
    - Show an error state with the API `detail` and a Retry button.
  - **Views.** Render the active view, `<BroadcastView>`, `<CockpitAnalystView>` or `<StoryView>`, with `GhostViewProps = { payload: GhostLapPayload; sessionLabel: string }`. Each view owns its own replay clock, so switching views restarts the replay. Use a `key` on the active view that includes the driver pair.
- **Types.** Add `web/lib/ghost/types.ts` with TS types that mirror the API contract above exactly: `GhostLapPayload`, `GhostDriver`, `GhostMiniSector`, `GhostTrack`, `GhostCorner`, `GhostSectorMark`, `GhostMoment`, `GhostViewProps` and `ViewId = "broadcast" | "cockpit" | "story"`.
- **API client.** Add to `web/lib/api-client.ts`: `ghostLap(sessionId, driverA, driverB) => clientFetch<GhostLapPayload>("/api/v1/sessions/{id}/ghost-lap?driver_a=..&driver_b=..")`.
- **Pure modules** under `web/lib/ghost/`. Each has a `*.test.ts` next to it (vitest already picks up `lib/**/*.test.ts`).
  - **`replay.ts`.** These port the prototype helpers `_fAt`, `_val`, `_near`, `_pos`, `_trail` and `_secs`.
    - `fractionAtTime(t, tau)`: binary search. Returns 0 when `tau ≤ 0` and 1 when `tau ≥ t[n−1]`, and guards against a zero denominator.
    - `valueAt(arr, f)`: linear interpolation, with f clamped.
    - `nearestAt(arr, f)`
    - `pointAt(xs, ys, f)`
    - `trailPoints(xs, ys, t, tau, count = 13, step = 0.1)`: 13 points spaced 0.1 s apart, oldest first, skipping `tau − k·step < 0`.
    - `replayState(payload, tau)`. Returns:
      - `fA`, `fB`, `aAhead` (`fA >= fB`), `leader` (`"a"`/`"b"`), `fLead`, `fTrail`
      - `gapS = |valueAt(gap, fLead)|`
      - `gapSigned`
      - `gapM`: `(fLead − fTrail) × lap_length_m`, or null when the length is null
    - `driverSectorTimes(driver, sectorFractions)`: the official `sector_times` if present; otherwise derived from `t` at the sector fractions.
    - `sectorCells(me, other, fMe, fOther, sectorFractions)`: per sector, `{passed, time, best, delta}`. A sector is passed when `fMe ≥ end − 1e-9`. `best` is true when the other car hasn't passed it yet or `dt ≤ 0`. `delta` is set only once both have passed.
    - `decidedMiniSectors(miniSectors, fTrail)` returns `{decided, tallyA, tallyB}`.
    - `currentMiniSector(fLead) = min(24, floor(fLead·25))`.
    - `replayDuration(payload) = max(lap times)`.
  - **`format.ts`.**
    - `formatLapTime(s)` → `m:ss.sss`
    - `formatGap(s)` → `"0.123"`
    - `formatSignedDelta(dt)` → `"−0.123"` (U+2212) or `"+0.123"`
    - `sessionLabel(eventName, year, sessionType)` → e.g. `"Australian GP 2026 · Qualifying"`. It replaces a trailing " Grand Prix" with " GP" and maps the type FP1/FP2/FP3/Q/SQ/S/R → Practice 1/Practice 2/Practice 3/Qualifying/Sprint Qualifying/Sprint/Race.
  - **`geometry.ts`.**
    - `fitTrack(track, boxW, boxH, pad, {allowRotate})` returns `{scale, tx, ty, rotated}`. It centres the track in the box. With `allowRotate`, it rotates the track 90° clockwise, `(x, y) → (track.height − y, x)`, when that gives a larger scale.
    - `applyFit(fit, track, x, y)` maps a point; `applyFitVec(fit, nx, ny)` rotates a vector only.
    - `projectTrack(track, fit)` returns `{x[], y[]}`.
    - `pathFromPoints(xs, ys, closed)` builds an SVG path string.
    - `subPath(xs, ys, f0, f1)` takes the indices `round(f·(n−1))`.
    - `zoomBox(xs, ys, f0, f1, viewW, viewH, margin)`. Take the bounding box of the sub-path plus the margin, widen it to the view aspect, cap it at the view size, and clamp it inside the view. This is the Story algorithm.
    - `blendBox(base, boxes, weights)`: a weighted blend normalised by `max(1, Σw)`.
    - `smoothstep(x) = x²(3−2x)`.
  - **`clock.ts`.** A pure reducer: `ClockState {tau, playing, rate, stoppedAt}` and `ClockConfig {duration, loop, holdS = 2.5, stopAt?, stops?}`.
    - `tick(state, dtMs, cfg)` clamps `dtMs` to 100 and advances `tau += dt·rate/1000` while playing.
    - **Loop mode** wraps to 0 once `tau > duration + holdS`.
    - **Non-loop mode** clamps at `stopAt` (default `duration`) and sets `playing = false`.
    - **Stops.** If a stop time `s` falls in `prev < s ≤ next`, set `tau = s`, `playing = false` and `stoppedAt = index`.
    - The other actions: `play`, `pause`, `toggle` (in non-loop mode, play at the end restarts from 0), `seek(tau)` (clamps and pauses, the scrub behaviour), `restart` (`tau 0`, playing) and `setRate`.
- **`web/components/ghost/useReplayClock.ts`.** A hook over the reducer. It runs a `requestAnimationFrame` loop throttled to at most one state update per 33 ms and cancels it on unmount. It takes `ClockConfig & {autoPlay?: boolean}`, and auto-play defaults to off when `prefers-reduced-motion: reduce` is set. It returns `{tau, playing, rate, stoppedAt, play, pause, toggle, seek, restart, setRate}`.
- **`web/components/ghost/TrackMap.tsx`.** A shared composite map that the views can use or compose from.
  - **Props.** `{payload, viewW, viewH, pad, allowRotate?, fA, fB, tau, fTrail?, dominance?: "none" | "decided", showCorners?, showSectors?, showTrails?, showTags?, viewBox?: {x,y,w,h}, trackWidth?, carRadius?, ariaLabel, className?}`.
  - **Container.** An aspect-ratio box holding an SVG with `viewBox` = `viewBox ?? "0 0 viewW viewH"`.
  - **Track.** The track is drawn twice: a wide dark under-stroke (`#2a2a2a`) and a thin light line. S2/S3 ticks are white and the start tick is F1 red; each tick is drawn across the tangent at ±11 units.
  - **Dominance.** With `dominance="decided"`, each decided mini-sector's sub-path is drawn in its winner's colour.
  - **Cars.** Each car has a trail polyline (45% opacity, round caps) and a dot with a dark stroke.
  - **Labels.** Corner numbers (at the outward normal × 15), sector labels (× 23) and car code tags are HTML elements absolutely positioned in percentages over the SVG, as in the prototypes, so text stays legible at phone width. The trailing car's tag flips below-left when the two cars are within 60 view units.
  - Memoise all static paths (`useMemo`). Only the cars, trails and tags change per frame.
- **`web/components/ghost/TransportBar.tsx`.**
  - **Props.** `{clock, duration, scrubEnd?, markers?: {pct, label, color?}[], idPrefix}`.
  - **Controls.** A play/pause button whose accessible label switches between "Play the replay" and "Pause the replay". A restart button labelled "Restart the lap". Rate pills 0.5× / 1× / 2× in a `role="group"` labelled "Playback speed".
  - **Scrub.** A labelled range input (0..1000, at least 44 px tall) that maps to `[0, scrubEnd ?? duration]`. Markers sit above the track. It shows the elapsed time `min(tau, duration)` and the total.
  - The default markers are S2 and S3, at `t_a(sector_fraction) / duration`.
- **Placeholders**, which the Phase 2 tickets replace:
  - `web/components/ghost/views/BroadcastView.tsx`, `CockpitAnalystView.tsx` and `StoryView.tsx`. Each exports a component that takes `GhostViewProps` and renders `<TrackMap>`, `<TransportBar>` and its own `useReplayClock`, so the page works end to end on GL-3 alone.
  - `web/components/ghost/share/ShareClipModal.tsx` with props `{open, onClose, payload, sessionLabel}`. It is an accessible dialog: `role="dialog"`, `aria-modal`, labelled, closes on Esc and backdrop click, and returns focus on close. Its body says "Coming soon".
- **Entry point.** Add a "Ghost lap replay →" link to `web/components/race/TelemetryCompare.tsx`. It points to `/race/{sessionId}/ghost?a={driverAId}&b={driverBId}` and is styled like the ghost button.
- **Styling.** Match the app and the prototypes: dark backgrounds (`--bg-1`/`--bg-2`), F1-red 2 px borders with the 4 px offset shadow (`Card`), Space Grotesk, no rounded corners, tabular numbers for times. At 375 px wide there is no horizontal page scroll, and every tap target is at least 44 px.

**Acceptance.**

- `/race/4/ghost?a=19&b=1&view=story` renders after GL-1 merges. GL-3 alone must typecheck and build.
  - Changing a driver or the view updates the URL without a reload, and the replay plays.
  - A === B shows the guard message. An API error shows the detail and Retry.
- vitest covers every pure function above:
  - `fractionAtTime` round-trips with `t`
  - `valueAt` at the ends
  - `trailPoints` count and ordering
  - leader and gap including `gapM` null
  - sector cells, including official vs derived times
  - mini-sector tallies
  - formatters, including the U+2212 sign
  - `fitTrack` with and without rotation (points stay inside the box)
  - `zoomBox` aspect and clamping
  - every clock transition: loop wrap, non-loop stop, stop crossing, seek clamp, toggle-at-end restart, dt clamp
- `npm run typecheck`, `npm run lint`, `npm test` and `npm run build` pass.

**Files.** Everything listed above under `web/app/race/[sessionId]/ghost/`, `web/components/ghost/`, `web/lib/ghost/`, plus `web/lib/api-client.ts` and `web/components/race/TelemetryCompare.tsx`.

---

## GL-4 (P2): A · Broadcast view

**Problem.** Template A gives the TV-style view: the whole lap on a big map with a timing tower.

**Fix.** Replace `web/components/ghost/views/BroadcastView.tsx`. The prototype is the canvas board **A · Broadcast**.

- **Map.** `TrackMap` in a 1200 × 620 view with pad 46, on the grid-patterned panel with the red border. Show corners, sectors, trails and tags. No dominance colouring.
- **Live gap tower** overlay, top right:
  - A header row reading "LIVE GAP" and "{m} m on track". Hide the metres when `lap_length_m` is null.
  - Rows P1 and P2. Each row has a 4 px team-colour bar, the code, the current speed in km/h, and the gap: "Leader" for P1, `+0.123` for P2.
- **Lap time overlay**, bottom right:
  - A big clock showing the leader's elapsed time, capped at the leader's lap time.
  - An S1–S3 grid per driver:
    - "—" until the driver has passed the sector.
    - The time once passed. When both drivers have passed a sector, the faster time is bold white and the slower one is at 62% opacity.
- **Responsive.** Below 760 px the overlays become static blocks under the map.
- **Transport.** `TransportBar` with the S2/S3 markers, and the clock in loop mode with a 2.5 s hold.
- Put the view-only helpers (tower rows, sector grid model) in `web/lib/ghost/broadcast.ts` with vitest tests.

**Acceptance.**

- Matches the prototype's layout and behaviour with real API data.
- Overlays never cover the cars at 1280 px wide. They stack at 375 px with no horizontal scroll.
- No console errors. Tests pass, and so do typecheck, lint and build.

**Files.** `web/components/ghost/views/BroadcastView.tsx`, `web/components/ghost/broadcast/*` (new, optional), `web/lib/ghost/broadcast.ts` (+ test).

---

## GL-5 (P2): F · Cockpit + Analyst view

**Problem.** Template F is the analyst's view. It combines the cockpit duel (template C) with the mini-sector dominance and lap-distance telemetry from template B.

**Fix.** Replace `web/components/ghost/views/CockpitAnalystView.tsx`. The prototype is the canvas board **F · Cockpit + Analyst**.

- **Top row.** Cockpit panel A, the track dominance map, then cockpit panel B. The row flex-wraps; at phone width it stacks as A, map, B.
- **Cockpit panel**, in the driver's colour:
  - A header with the car number, name, team, and a position pill: white "Ahead" for the leader, an outlined `+0.123` for the trailing car.
  - A 270° speed gauge from 0 to 350 km/h, with ticks every 50 and the value arc in the team colour. The big speed number sits inside.
  - 15 rev LEDs: 5 green `#2BD46B`, 5 red `#E8002D`, 5 purple `#8B5CF6`. The number lit is `round((rpm − (rpm_max − 2600)) / 2600 × 15)`, clamped to 0..15.
  - The big gear number.
  - A throttle bar (0–100%) and a brake On/Off indicator.
  - S1–S3 sector boxes from `sectorCells`. Each shows the time once passed. The box is purple when that time is the best of the two, and shows the delta to the other car once both have passed.
- **Dominance map.** `TrackMap` with `dominance="decided"` in a portrait box with `allowRotate`. Beneath it, the gap readout: `0.123s`, then "RUS ahead" in the leader's colour, then "{m} m on track".
- **Transport.** `TransportBar` in loop mode with a 2.5 s hold.
- **Chart**: a full-width section titled "Telemetry and mini-sectors by lap distance". It is an SVG in a 1200 × 500 view with these lanes:
  - speed, clamped to 50–340 km/h
  - throttle, 0–100
  - brake runs as solid bands, one band per driver
  - gap, with a symmetric range of `ceil(max|gap| × 10) / 10` and ± tick labels; A ahead is drawn above 0, and the lane says so
  - mini-sectors: 25 slots. A decided slot shows a bar above the midline for an A win or below it for a B win, with height proportional to `margin / max(margin)`. Undecided slots are outlined, and the current slot is highlighted.

  Across the lanes:
  - vertical corner lines, with the corner numbers along the bottom
  - sector lines labelled S1–S3
  - one playhead per driver, at `x(fA)` and `x(fB)`, with dots on the speed and throttle traces
  - a gap dot at `x(fLead)`
  - a "DECIDED RUS n · NOR m" tally

  Every static polyline is memoised.
- Put the view-only maths (gauge arc path, LED state, chart scales, brake runs, mini-sector bars) in `web/lib/ghost/cockpit.ts` with vitest tests.

**Acceptance.**

- Matches the prototype with real data. The chart's playheads stay in sync with the map cars.
- Mini-sector bars appear only once a mini-sector is decided, and the tally matches `decidedMiniSectors`.
- Works at 375 px wide: panels stack and the chart scales down, with no horizontal scroll.
- Tests pass, and so do typecheck, lint and build. No console errors.

**Files.** `web/components/ghost/views/CockpitAnalystView.tsx`, `web/components/ghost/cockpit/*` (new), `web/lib/ghost/cockpit.ts` (+ test).

---

## GL-6 (P2): D · Story view

**Problem.** Template D explains how the lap was won. It walks through the key moments with zooms, auto-pauses and insight cards.

**Fix.** Replace `web/components/ghost/views/StoryView.tsx`. The prototype is the canvas board **D · Story mode**. It uses `payload.moments`.

- **Header.** Title `"How {winner.last_name} beat {loser.last_name} by {Δ}s"`, with Δ to 3 dp. Subtitle `"{sessionLabel} · {n} key moments"`.
- **Map.** `TrackMap` in a 960 × 480 view with a dynamic `viewBox`.
  - Each moment has a zoom box: `zoomBox(start_fraction, end_fraction)` with a margin of 150 units.
  - Each moment has a weight `z(τ)`:
    - `smoothstep` ramp-in over the 1.2 s before `t_enter`
    - 1 from `t_enter` to `t_exit`
    - `smoothstep` ramp-out over the 0.8 s after `t_exit`
  - The viewBox is `blendBox(full, boxes, z)`.
  - Car radius and label offsets scale with the zoom.
  - While a moment's weight is above 0.05, draw its sub-path in the gainer's colour, and caption the map "Moment i of n · {title}". Otherwise the caption is "Full lap".
  - A live gap chip reads "RUS +0.123".
- **Insight card** (`aria-live="polite"`).
  - It shows the current or paused moment: "Moment 0i · {title}", the headline, the `stat_label` with both drivers' values, and the gap from → to ("RUS +0.082" / "level" / "NOR +0.040").
  - When the replay is paused on a moment it shows a **Continue** button. It always shows **Replay moment**, which seeks to `max(0, t_enter − 1.5)` and plays.
- **Final card.** Shown once `τ ≥ duration + 0.5`: "{winner} finishes {Δ}s ahead", both lap times, "Mini-sectors won: A n · B m", and **Replay from start**.
- **Key moments list.**
  - Each moment is a button showing its number, title, "Gap X → Y" and the swing (`+0.16s`) in the gainer's colour. The current moment has `aria-current="step"`. Clicking a moment seeks to `t_enter − 1.5` and plays.
  - An "Auto-pause at moments" checkbox, on by default.
- **Gap strip.** A small gap chart over the lap with each moment's span shaded in the gainer's colour and labelled with its number, plus a playhead and dot.
- **Clock.** Non-loop, with `stopAt = duration + 1`. While auto-pause is on, `stops = moments.map(m => m.t_exit + 0.1)`. The scrub covers `[0, duration + 1]`, with moment markers at `t_enter / (duration + 1)`.
- **No moments.** Show "No decisive moments — these laps are within a few hundredths of a second everywhere". The lap still plays and still ends on the final card.
- Put the view-only maths (zoom weights, insight selection, gap strip geometry) in `web/lib/ghost/story.ts` with vitest tests.

**Acceptance.**

- With session 4 and RUS vs NOR, the 4 moments play in order. The replay auto-pauses after each moment, Continue resumes it, the zoom eases in and out without jumps, and the final card appears.
- Turning auto-pause off plays straight through.
- Tests pass, and so do typecheck, lint and build. No console errors. No horizontal scroll at 375 px.

**Files.** `web/components/ghost/views/StoryView.tsx`, `web/components/ghost/story/*` (new), `web/lib/ghost/story.ts` (+ test).

---

## GL-7 (P2): E · Share clip — video + image download

**Problem.** Template E turns the replay into something people can share: a 9:16 card that downloads as a video or an image.

**Fix.** Replace `web/components/ghost/share/ShareClipModal.tsx`. The prototype is the canvas board **E · Share clip**.

- **Renderer.** Canvas 2D, in `web/lib/ghost/share/renderCard.ts`: `renderCard(ctx, model, tau)`. It draws at 1080 × 1920, which is the prototype's 405 × 720 scaled by 8/3. One renderer is used for both preview and export. Top to bottom it draws:
  - a progress bar
  - the "DRIVER DNA" wordmark with a red "GHOST LAP" chip
  - A's last name in A's colour, then "vs", then B's last name in B's colour
  - the subtitle `"{sessionLabel} · fastest laps"`
  - the map: track, decided mini-sectors in the winner's colour, the start tick, trails, dots and code tags
  - the big gap number with an "s" suffix
  - the leader line in the leader's colour, plus the metres
  - two speed bars with km/h, scaled 0–350
  - both lap times and the delta
  - a footer with `window.location.host` and "Build your own ghost lap"
- **Layout model.** Positions, texts and colours are computed by pure functions in `web/lib/ghost/share/cardModel.ts` and unit-tested in node. The canvas calls stay thin.
- **Fonts.** `await document.fonts.ready`, then read the font family from `getComputedStyle(document.body).fontFamily`.
- **Modal.**
  - The dialog follows the GL-3 behaviour: Esc and the backdrop close it, focus goes to the close button on open, and focus returns on close.
  - **Preview.** A live `<canvas>` sized with CSS to 9:16, about 70 vh tall, never wider than the viewport. It plays one full lap at 3× and holds for 2.5 s, then loops.
  - **Download video.** Record with `canvas.captureStream(30)` and `MediaRecorder`, using the first supported MIME type in this order:
    - `video/mp4;codecs=avc1.42E01E`
    - `video/mp4;codecs=avc1`
    - `video/mp4`
    - `video/webm;codecs=vp9`
    - `video/webm;codecs=vp8`
    - `video/webm`

    The recording is one lap at 3× plus the 2.5 s hold, about 29 s for a 79 s lap, timed by wall clock.
    - While recording, show progress (%), a Cancel button, and the note "Keep this tab visible while recording".
    - When it finishes, save the Blob as `ghost-lap-{codeA}-vs-{codeB}-{event-slug}-{year}.{mp4|webm}`.
    - If `MediaRecorder` or `captureStream` is missing, disable the button and show the reason.
  - **Download image.** Render the final frame (`τ = duration`, every mini-sector decided) to an offscreen 1080 × 1920 canvas, call `toBlob("image/png")`, and save it under the same name with `.png`.
  - **Saving.** Downloads use an object URL and a temporary `<a download>`, and the URL is revoked afterwards.
- **Pure helpers.** `pickMimeType(isTypeSupported)` and `clipFilename(...)` are pure and unit-tested. `MediaRecorder.isTypeSupported` is injected so tests run in node.

**Acceptance.**

- The Share clip button opens the modal and the preview animates.
- **Download image** produces a valid 1080 × 1920 PNG.
- **Download video** produces a playable clip of about 29 s in Chrome, and in Safari when the browser supports it. The extension matches the recorded MIME type.
- Cancel stops the recording and saves nothing.
- Esc closes the modal and stops all animation loops; nothing keeps running after close.
- Tests pass, and so do typecheck, lint and build. No console errors.

**Files.** `web/components/ghost/share/ShareClipModal.tsx`, `web/components/ghost/share/*` (new), `web/lib/ghost/share/*` (+ tests).

---

## Verification (orchestrator, after Phase 2)

- Dev stack: `dev-backend` on :8001 and `dev-web` on :3002 from `.claude/launch.json`. Test against session 4 (2026 Australian GP qualifying) with RUS (19) vs NOR (1), plus one other session and pair.
- In the browser, check every view: console and network are clean; play, pause, scrub and rate work; the URL deep-links; mobile width (375 px) works; the Story auto-pause works; the Share modal works and the export produces a Blob (checked by intercepting it, without saving files).
- Run the full gates: the backend suite, `ruff check app tests`, and on the web side typecheck, lint, vitest and `next build`.
- After the time-delta alignment fix merges, re-check the gap for the Turn 13 RUS–NOR pair. It should be about 1.08 s, not 1.76 s.
