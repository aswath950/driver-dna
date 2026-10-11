/** Pure view maths for the Story view (zoom weights, insight selection, gap strip). */

import { smoothstep } from "./geometry";
import { valueAt, type TransportMarker } from "./replay";
import type { GhostDriver, GhostLapPayload, GhostMoment } from "./types";

export const RAMP_IN_S = 1.2;
export const RAMP_OUT_S = 0.8;
/** A moment counts as active (highlight, caption) above this weight. */
export const ACTIVE_WEIGHT = 0.05;
/** Gaps smaller than this read "level". */
export const LEVEL_EPS = 0.0005;

/** Zoom weight 0..1 of a moment at replay time `tau`. */
export function momentWeight(m: Pick<GhostMoment, "t_enter" | "t_exit">, tau: number): number {
  const a = m.t_enter - RAMP_IN_S;
  const b = m.t_exit + RAMP_OUT_S;
  if (tau <= a || tau >= b) return 0;
  if (tau < m.t_enter) return smoothstep((tau - a) / RAMP_IN_S);
  if (tau <= m.t_exit) return 1;
  return 1 - smoothstep((tau - m.t_exit) / RAMP_OUT_S);
}

export function momentWeights(moments: readonly GhostMoment[], tau: number): number[] {
  return moments.map((m) => momentWeight(m, tau));
}

/** Index of the largest weight when it exceeds `ACTIVE_WEIGHT`, else -1. */
export function activeMomentIndex(weights: readonly number[]): number {
  let best = -1;
  let max = ACTIVE_WEIGHT;
  weights.forEach((w, i) => {
    if (w > max) {
      max = w;
      best = i;
    }
  });
  return best;
}

/**
 * Which moment the insight card shows: the paused one, else the active one,
 * else the last whose `t_enter` has passed (the first before any has). -1 when
 * there are no moments.
 */
export function insightIndex(
  moments: readonly Pick<GhostMoment, "t_enter">[],
  tau: number,
  pausedAt: number,
  active: number,
): number {
  if (moments.length === 0) return -1;
  if (pausedAt >= 0 && pausedAt < moments.length) return pausedAt;
  if (active >= 0) return active;
  let idx = 0;
  moments.forEach((m, i) => {
    if (m.t_enter <= tau) idx = i;
  });
  return idx;
}

/** "RUS +0.082", "NOR +0.040" or "level". Positive gap means A is ahead. */
export function gapText(gap: number, a: Pick<GhostDriver, "code">, b: Pick<GhostDriver, "code">): string {
  if (Math.abs(gap) < LEVEL_EPS) return "level";
  return gap > 0 ? `${a.code} +${gap.toFixed(3)}` : `${b.code} +${(-gap).toFixed(3)}`;
}

export interface WinnerInfo<D> {
  winner: D;
  loser: D;
  winnerKey: "a" | "b";
  /** Lap time difference in seconds (>= 0). */
  delta: number;
}

export function winnerLoser<D extends Pick<GhostDriver, "lap_time">>(a: D, b: D): WinnerInfo<D> {
  const aWins = a.lap_time <= b.lap_time;
  return {
    winner: aWins ? a : b,
    loser: aWins ? b : a,
    winnerKey: aWins ? "a" : "b",
    delta: Math.abs(b.lap_time - a.lap_time),
  };
}

export function gainerColor(m: Pick<GhostMoment, "gainer">, a: Pick<GhostDriver, "color">, b: Pick<GhostDriver, "color">): string {
  return m.gainer === "a" ? a.color : b.color;
}

/** Scrub-bar markers "1".."n" at `t_enter / scrubEnd`, in the gainer's colour. */
export function momentMarkers(
  moments: readonly GhostMoment[],
  scrubEnd: number,
  a: Pick<GhostDriver, "color">,
  b: Pick<GhostDriver, "color">,
): TransportMarker[] {
  const end = scrubEnd > 0 ? scrubEnd : 1;
  return moments.map((m, i) => ({
    pct: Math.min(100, Math.max(0, (m.t_enter / end) * 100)),
    label: String(i + 1),
    color: gainerColor(m, a, b),
  }));
}

export const STRIP_W = 1000;
export const STRIP_H = 120;

export interface StripZone {
  index: number;
  num: string;
  gainer: "a" | "b";
  x0: number;
  x1: number;
  /** Centre as a percentage of the strip width. */
  centerPct: number;
}

export interface GapStripGeometry {
  width: number;
  height: number;
  /** SVG polyline `points` for the gap line. */
  line: string;
  zeroY: number;
  zones: StripZone[];
  /** Gap range shown is +-range seconds. */
  range: number;
  yAt: (gap: number) => number;
}

/** Geometry of the gap strip: x = lap fraction * width, y = gap (A ahead is up). */
export function gapStripGeometry(
  gap: readonly number[],
  moments: readonly Pick<GhostMoment, "gainer" | "start_fraction" | "end_fraction">[],
  width = STRIP_W,
  height = STRIP_H,
): GapStripGeometry {
  let maxAbs = 0;
  for (const g of gap) if (Math.abs(g) > maxAbs) maxAbs = Math.abs(g);
  const range = Math.max(0.05, maxAbs * 1.1);
  const zeroY = height / 2;
  const yAt = (g: number) => zeroY - (g / range) * zeroY;
  const n = gap.length;
  const line = gap
    .map((g, i) => `${((i / Math.max(1, n - 1)) * width).toFixed(1)},${yAt(g).toFixed(1)}`)
    .join(" ");
  const zones = moments.map((m, i) => {
    const f0 = Math.max(0, Math.min(1, Math.min(m.start_fraction, m.end_fraction)));
    const f1 = Math.max(0, Math.min(1, Math.max(m.start_fraction, m.end_fraction)));
    return {
      index: i,
      num: String(i + 1),
      gainer: m.gainer,
      x0: f0 * width,
      x1: f1 * width,
      centerPct: ((f0 + f1) / 2) * 100,
    };
  });
  return { width, height, line, zeroY, zones, range, yAt };
}

/** Playhead dot position as percentages of the strip box. */
export function stripDot(geo: GapStripGeometry, fLead: number, gap: number): { xPct: number; yPct: number } {
  return { xPct: Math.min(1, Math.max(0, fLead)) * 100, yPct: (geo.yAt(gap) / geo.height) * 100 };
}

/** Gap at lap fraction (re-exported convenience for the view). */
export function gapAtFraction(gap: readonly number[], f: number): number {
  return valueAt(gap, f);
}

/** "Moment 02" style label. */
export function momentLabel(index: number): string {
  return `Moment ${String(index + 1).padStart(2, "0")}`;
}

export function momentCount(n: number): string {
  return n === 1 ? "1 key moment" : `${n} key moments`;
}

/** Empty-state copy for the insight card; the no-corner-map case exists because some circuits (the Madring, Kuala Lumpur in 2026) have no published corner map, so no moments can be detected. */
export function noMomentsText(hasCornerMap: boolean): string {
  return hasCornerMap
    ? "No decisive moments — these laps are within a few hundredths of a second everywhere"
    : "No key moments — they're measured corner by corner, and this circuit has no corner map yet";
}

/** Caption under the Story subtitle when the corners were detected from speed rather than an official map. */
export function cornerSourceNote(source: GhostLapPayload["corner_source"]): string | null {
  return source === "detected"
    ? "Corners detected from speed: no official corner map for this circuit yet"
    : null;
}
