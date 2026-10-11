/**
 * Ghost lap replay: TS mirror of `GhostLapPayload`
 * (GET /api/v1/sessions/{id}/ghost-lap). Hand-written until `openapi:gen`
 * is re-run after the endpoint lands; keep in sync with
 * docs/tickets/ghost-lap-2026-10.md ("API contract").
 *
 * Conventions: lap fraction f in [0, 1], index i <-> f = i / (n_points - 1);
 * gap[i] = driver_b.t[i] - driver_a.t[i] (positive = A ahead).
 */

export type ViewId = "broadcast" | "cockpit" | "story";

export const VIEW_IDS: readonly ViewId[] = ["broadcast", "cockpit", "story"];

export interface GhostDriver {
  driver_id: number;
  code: string;
  full_name: string;
  last_name: string;
  team_name: string | null;
  /** "#RRGGBB", already differentiated from the other driver. */
  color: string;
  car_number: number;
  lap_number: number | null;
  /** Seconds, 3 dp. */
  lap_time: number;
  /** Official S1..S3 in seconds, or null if any is missing. */
  sector_times: [number, number, number] | null;
  /** Seconds since the timing line; t[0] = 0, non-decreasing, t[-1] = lap_time. */
  t: number[];
  /** km/h */
  speed: number[];
  /** 0..100 */
  throttle: number[];
  /** 0 or 1 */
  brake: number[];
  gear: number[];
  rpm: number[];
  rpm_max: number;
}

export interface GhostMiniSector {
  index: number;
  start: number;
  end: number;
  winner: "a" | "b";
  /** |dt_a - dt_b| in seconds. */
  margin: number;
}

export interface GhostCorner {
  number: number;
  letter: string;
  label: string;
  fraction: number;
  x: number;
  y: number;
  /** Unit outward normal. */
  nx: number;
  ny: number;
}

export interface GhostSectorMark {
  label: "S1" | "S2" | "S3";
  fraction: number;
  x: number;
  y: number;
  nx: number;
  ny: number;
  /** Unit tangent in driving direction. */
  tx: number;
  ty: number;
}

export interface GhostTrack {
  /** Bounding box after normalisation; max(width, height) = 1000. */
  width: number;
  height: number;
  /** 1000 points in an SVG space (y down); point i is at f = i / 999, point 0 == point 999. */
  x: number[];
  y: number[];
  corners: GhostCorner[];
  sectors: GhostSectorMark[];
}

export interface GhostMoment {
  kind: "opening" | "gain" | "comeback";
  title: string;
  headline: string;
  gainer: "a" | "b";
  swing: number;
  stat_label: string;
  stat_a: number;
  stat_b: number;
  gap_start: number;
  gap_end: number;
  start_fraction: number;
  end_fraction: number;
  t_enter: number;
  t_exit: number;
}

export interface GhostLapPayload {
  session_id: number;
  year: number;
  event_name: string;
  session_type: string;
  circuit_name: string;
  n_points: number;
  lap_length_m: number | null;
  /** Where the Story's corners came from: the official map, speed detection, or nowhere. */
  corner_source: "official" | "detected" | "none";
  /** Lap fractions where S2 and S3 start. */
  sector_fractions: [number, number];
  driver_a: GhostDriver;
  driver_b: GhostDriver;
  /** driver_b.t - driver_a.t; > 0 means A ahead. */
  gap: number[];
  mini_sectors: GhostMiniSector[];
  track: GhostTrack;
  moments: GhostMoment[];
}

export interface GhostViewProps {
  payload: GhostLapPayload;
  sessionLabel: string;
}

/** Entry in the driver pickers (built server-side from the leaderboard). */
export interface GhostPickerDriver {
  id: number;
  code: string;
  full_name: string;
  team_name: string | null;
}
