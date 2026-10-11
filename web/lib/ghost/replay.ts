/**
 * Replay maths for the ghost lap views: invert time -> lap fraction,
 * interpolate channels, leader/gap, sector and mini-sector state.
 * Pure (no React/DOM); ported from the prototype helpers
 * _fAt / _val / _near / _pos / _trail / _secs.
 */

import type { GhostDriver, GhostLapPayload, GhostMiniSector } from "./types";

export interface Point {
  x: number;
  y: number;
}

/** Lap fraction (0..1) reached at time `tau`; `t` is non-decreasing, t[0] = 0. */
export function fractionAtTime(t: ArrayLike<number>, tau: number): number {
  const n = t.length;
  if (n < 2 || tau <= 0) return 0;
  if (tau >= t[n - 1]) return 1;
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (t[mid] <= tau) lo = mid;
    else hi = mid;
  }
  const span = t[hi] - t[lo];
  const u = span > 1e-12 ? (tau - t[lo]) / span : 0;
  return (lo + u) / (n - 1);
}

/** Linear interpolation of `arr` at lap fraction `f` (clamped to 0..1). */
export function valueAt(arr: ArrayLike<number>, f: number): number {
  const n = arr.length;
  if (n === 0) return 0;
  if (n === 1) return arr[0];
  const x = Math.max(0, Math.min(1, f)) * (n - 1);
  const i = Math.min(n - 2, Math.floor(x));
  const u = x - i;
  return arr[i] * (1 - u) + arr[i + 1] * u;
}

/** Nearest-sample lookup (for gear/brake style channels). */
export function nearestAt(arr: ArrayLike<number>, f: number): number {
  const n = arr.length;
  if (n === 0) return 0;
  return arr[Math.round(Math.max(0, Math.min(1, f)) * (n - 1))];
}

/** Position on a polyline-by-index track at lap fraction `f`. */
export function pointAt(xs: ArrayLike<number>, ys: ArrayLike<number>, f: number): Point {
  return { x: valueAt(xs, f), y: valueAt(ys, f) };
}

/**
 * Trail behind a car: `count` points spaced `step` seconds apart, oldest first,
 * skipping times before the start of the lap. `t` is the car's own time array;
 * `xs`/`ys` may be raw or already projected into view space.
 */
export function trailPoints(
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  t: ArrayLike<number>,
  tau: number,
  count = 13,
  step = 0.1,
): Point[] {
  const out: Point[] = [];
  for (let k = count - 1; k >= 0; k--) {
    const tt = tau - k * step;
    if (tt < 0) continue;
    out.push(pointAt(xs, ys, fractionAtTime(t, tt)));
  }
  return out;
}

export type ReplayInput = Pick<GhostLapPayload, "gap" | "lap_length_m"> & {
  driver_a: Pick<GhostDriver, "t">;
  driver_b: Pick<GhostDriver, "t">;
};

export interface ReplayState {
  fA: number;
  fB: number;
  aAhead: boolean;
  leader: "a" | "b";
  fLead: number;
  fTrail: number;
  /** |gap| at the leader's position, seconds. */
  gapS: number;
  /** gap at the leader's position (positive = A ahead of B on the clock). */
  gapSigned: number;
  /** Distance between the cars along the lap in metres; null without lap_length_m. */
  gapM: number | null;
}

export function replayState(payload: ReplayInput, tau: number): ReplayState {
  const fA = fractionAtTime(payload.driver_a.t, tau);
  const fB = fractionAtTime(payload.driver_b.t, tau);
  const aAhead = fA >= fB;
  const fLead = aAhead ? fA : fB;
  const fTrail = aAhead ? fB : fA;
  const gapSigned = valueAt(payload.gap, fLead);
  return {
    fA,
    fB,
    aAhead,
    leader: aAhead ? "a" : "b",
    fLead,
    fTrail,
    gapS: Math.abs(gapSigned),
    gapSigned,
    gapM: payload.lap_length_m == null ? null : (fLead - fTrail) * payload.lap_length_m,
  };
}

/** [S1, S2, S3] seconds: official times when present, else derived from `t`. */
export function driverSectorTimes(
  driver: Pick<GhostDriver, "t" | "sector_times">,
  sectorFractions: readonly [number, number],
): [number, number, number] {
  if (driver.sector_times) return [...driver.sector_times];
  const t = driver.t;
  const t1 = valueAt(t, sectorFractions[0]);
  const t2 = valueAt(t, sectorFractions[1]);
  const end = t.length > 0 ? t[t.length - 1] : 0;
  return [t1, t2 - t1, end - t2];
}

export interface SectorCell {
  passed: boolean;
  /** Seconds once passed, else null. */
  time: number | null;
  /** Passed and (the other car has not passed it, or this time is <= the other's). */
  best: boolean;
  /** me - other, set only once both have passed (negative = me faster). */
  delta: number | null;
}

export function sectorCells(
  me: Pick<GhostDriver, "t" | "sector_times">,
  other: Pick<GhostDriver, "t" | "sector_times">,
  fMe: number,
  fOther: number,
  sectorFractions: readonly [number, number],
): [SectorCell, SectorCell, SectorCell] {
  const mine = driverSectorTimes(me, sectorFractions);
  const theirs = driverSectorTimes(other, sectorFractions);
  const ends = [sectorFractions[0], sectorFractions[1], 1];
  const cell = (i: number): SectorCell => {
    const passed = fMe >= ends[i] - 1e-9;
    if (!passed) return { passed, time: null, best: false, delta: null };
    const otherPassed = fOther >= ends[i] - 1e-9;
    const dt = mine[i] - theirs[i];
    return {
      passed,
      time: mine[i],
      best: !otherPassed || dt <= 0,
      delta: otherPassed ? dt : null,
    };
  };
  return [cell(0), cell(1), cell(2)];
}

export interface DecidedMiniSectors {
  /** Number decided. */
  decided: number;
  tallyA: number;
  tallyB: number;
  /** Per mini-sector (by array position): decided yet? */
  mask: boolean[];
}

/** A mini-sector is decided once the trailing car has passed its end. */
export function decidedMiniSectors(
  miniSectors: readonly GhostMiniSector[],
  fTrail: number,
): DecidedMiniSectors {
  let tallyA = 0;
  let tallyB = 0;
  const mask = miniSectors.map((m) => {
    const done = m.end <= fTrail + 1e-6;
    if (done) {
      if (m.winner === "a") tallyA += 1;
      else tallyB += 1;
    }
    return done;
  });
  return { decided: tallyA + tallyB, tallyA, tallyB, mask };
}

/** Index (0..24) of the mini-sector the leader is currently in. */
export function currentMiniSector(fLead: number): number {
  return Math.min(24, Math.floor(fLead * 25));
}

/** Replay length in seconds: the slower of the two laps. */
export function replayDuration(payload: {
  driver_a: Pick<GhostDriver, "lap_time">;
  driver_b: Pick<GhostDriver, "lap_time">;
}): number {
  return Math.max(payload.driver_a.lap_time, payload.driver_b.lap_time);
}

export interface TransportMarker {
  /** 0..100, position along the scrub bar. */
  pct: number;
  label: string;
  color?: string;
}

/** Default S2/S3 markers: A's time at the sector fractions over `duration`. */
export function sectorMarkers(
  payload: Pick<GhostLapPayload, "sector_fractions"> & { driver_a: Pick<GhostDriver, "t" | "lap_time"> } & {
    driver_b: Pick<GhostDriver, "lap_time">;
  },
): TransportMarker[] {
  const duration = replayDuration(payload) || 1;
  return payload.sector_fractions.map((f, i) => ({
    pct: (valueAt(payload.driver_a.t, f) / duration) * 100,
    label: `S${i + 2}`,
  }));
}
