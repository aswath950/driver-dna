/** Small synthetic ghost payload for unit tests (not shipped to the UI). */

import type { GhostDriver, GhostLapPayload } from "./types";

const N = 400;
const TRACK_N = 1000;

function driver(id: number, code: string, lapTime: number, color: string): GhostDriver {
  const idx = Array.from({ length: N }, (_, i) => i);
  return {
    driver_id: id,
    code,
    full_name: `${code} Driver`,
    last_name: `${code[0]}${code.slice(1).toLowerCase()}`,
    team_name: null,
    color,
    car_number: id,
    lap_number: 10,
    lap_time: lapTime,
    sector_times: null,
    t: idx.map((i) => (lapTime * i) / (N - 1)),
    speed: idx.map((i) => 100 + i / 2),
    throttle: idx.map(() => 100),
    brake: idx.map(() => 0),
    gear: idx.map(() => 5),
    rpm: idx.map(() => 10000),
    rpm_max: 12000,
  };
}

/** A = 80 s lap, B = 80.8 s (A ahead everywhere); 1000 x 500 ellipse track. */
export function makePayload(overrides: Partial<GhostLapPayload> = {}): GhostLapPayload {
  const a = driver(1, "AAA", 80, "#E8002D");
  const b = driver(2, "BBB", 80.8, "#27F4D2");
  const x: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < TRACK_N; i++) {
    const th = (2 * Math.PI * i) / (TRACK_N - 1);
    x.push(500 + 500 * Math.cos(th));
    y.push(250 + 250 * Math.sin(th));
  }
  const mark = (label: "S1" | "S2" | "S3", fraction: number) => ({
    label,
    fraction,
    x: 0,
    y: 0,
    nx: 1,
    ny: 0,
    tx: 0,
    ty: 1,
  });
  return {
    session_id: 4,
    year: 2026,
    event_name: "Australian Grand Prix",
    session_type: "Q",
    circuit_name: "Albert Park",
    n_points: N,
    lap_length_m: 5278,
    corner_source: "official",
    sector_fractions: [0.3, 0.7],
    driver_a: a,
    driver_b: b,
    gap: a.t.map((ta, i) => b.t[i] - ta),
    mini_sectors: Array.from({ length: 25 }, (_, j) => ({
      index: j,
      start: j / 25,
      end: (j + 1) / 25,
      winner: j % 5 === 4 ? ("b" as const) : ("a" as const),
      margin: 0.01 * (j + 1),
    })),
    track: {
      width: 1000,
      height: 500,
      x,
      y,
      corners: [],
      sectors: [mark("S1", 0), mark("S2", 0.3), mark("S3", 0.7)],
    },
    moments: [],
    ...overrides,
  };
}
