/**
 * Layout + per-frame values for the 1080 x 1920 share card. Pure (no DOM);
 * renderCard.ts draws the result. The prototype is 405 x 720, scaled by 8/3.
 */

import { applyFit, applyFitVec, fitTrack, projectTrack } from "../geometry";
import { formatGap, formatLapTime, formatSignedDelta } from "../format";
import {
  decidedMiniSectors,
  pointAt,
  replayDuration,
  replayState,
  trailPoints,
  valueAt,
  type Point,
} from "../replay";
import type { GhostLapPayload } from "../types";

export const CARD_W = 1080;
export const CARD_H = 1920;
export const SPEED_MAX = 350;
const S = 8 / 3;

export interface CardDriver {
  code: string;
  last: string;
  color: string;
}

export interface CardSegment {
  /** Lap fraction at which the segment ends (for reference). */
  end: number;
  color: string;
  points: Point[];
}

export interface CardModel {
  w: number;
  h: number;
  duration: number;
  a: CardDriver;
  b: CardDriver;
  subtitle: string;
  host: string;
  footerRight: string;
  mapLabel: string;
  /** Map box in card space. */
  box: { x: number; y: number; w: number; h: number };
  /** Projected track in card space. */
  xs: number[];
  ys: number[];
  startTick: { x1: number; y1: number; x2: number; y2: number };
  segments: CardSegment[];
  /** Static layout positions (card px); renderCard reads these. */
  layout: {
    padX: number;
    progressY: number;
    progressH: number;
    wordmarkY: number;
    nameAY: number;
    vsY: number;
    nameBY: number;
    subtitleY: number;
    gapY: number;
    leadY: number;
    speedY: [number, number];
    ruleY: number;
    timesLabelY: number;
    timesValueY: number;
    footerY: number;
  };
  fonts: {
    wordmark: number;
    chip: number;
    name: number;
    vs: number;
    subtitle: number;
    gap: number;
    gapSuffix: number;
    lead: number;
    speedCode: number;
    speedValue: number;
    timeLabel: number;
    timeValue: number;
    footer: number;
    tag: number;
  };
}

export interface FrameSpeed {
  code: string;
  color: string;
  kmh: number;
  /** 0..100, clamped, scaled 0..SPEED_MAX. */
  widthPct: number;
}

export interface FrameTime {
  code: string;
  color: string;
  text: string;
  done: boolean;
}

export interface FrameState {
  tau: number;
  finished: boolean;
  /** 0..1 */
  progress: number;
  gapText: string;
  leadLine: string;
  leadColor: string;
  /** "" when hidden (lap length unknown). */
  meters: string;
  dotA: Point;
  dotB: Point;
  trailA: Point[];
  trailB: Point[];
  /** Per mini-sector (aligned with model.segments): drawn yet? */
  decided: boolean[];
  /** Tag placement: B's tag flips below-left when the cars are close. */
  tagBelowB: boolean;
  speeds: [FrameSpeed, FrameSpeed];
  times: [FrameTime, FrameTime];
  delta: string;
}

export function buildCardModel(payload: GhostLapPayload, sessionLabel: string, host: string): CardModel {
  const box = { x: 20 * S, y: 540, w: 365 * S, h: 190 * S };
  const fit = fitTrack(payload.track, box.w, box.h, 28);
  const proj = projectTrack(payload.track, fit);
  const xs = proj.x.map((v) => v + box.x);
  const ys = proj.y.map((v) => v + box.y);

  // Start tick: across the track at S1 (the line).
  const s1 = payload.track.sectors?.[0];
  let startTick = { x1: xs[0], y1: ys[0], x2: xs[0], y2: ys[0] };
  const half = 18 * S;
  if (s1) {
    const p = applyFit(fit, payload.track, s1.x, s1.y);
    const nv = applyFitVec(fit, s1.nx, s1.ny);
    startTick = {
      x1: p.x + box.x - nv.x * half,
      y1: p.y + box.y - nv.y * half,
      x2: p.x + box.x + nv.x * half,
      y2: p.y + box.y + nv.y * half,
    };
  }

  const n = xs.length;
  const segments: CardSegment[] = payload.mini_sectors.map((m) => {
    const i0 = Math.max(0, Math.min(n - 1, Math.round(m.start * (n - 1))));
    const i1 = Math.max(0, Math.min(n - 1, Math.round(m.end * (n - 1))));
    const points: Point[] = [];
    for (let i = i0; i <= i1; i++) points.push({ x: xs[i], y: ys[i] });
    return {
      end: m.end,
      color: m.winner === "a" ? payload.driver_a.color : payload.driver_b.color,
      points,
    };
  });

  const drv = (d: GhostLapPayload["driver_a"]): CardDriver => ({
    code: d.code,
    last: d.last_name,
    color: d.color,
  });

  return {
    w: CARD_W,
    h: CARD_H,
    duration: replayDuration(payload),
    a: drv(payload.driver_a),
    b: drv(payload.driver_b),
    subtitle: `${sessionLabel} · fastest laps`,
    host,
    footerRight: "Build your own ghost lap",
    mapLabel: `Track map of ${payload.circuit_name} with both cars`,
    box,
    xs,
    ys,
    startTick,
    segments,
    layout: {
      padX: 20 * S,
      progressY: 56,
      progressH: 4 * S,
      wordmarkY: 160,
      nameAY: 305,
      vsY: 420,
      nameBY: 420,
      subtitleY: 480,
      gapY: 1290,
      leadY: 1350,
      speedY: [1440, 1510],
      ruleY: 1585,
      timesLabelY: 1640,
      timesValueY: 1695,
      footerY: 1860,
    },
    fonts: {
      wordmark: 15 * S,
      chip: 11 * S,
      name: 44 * S,
      vs: 16 * S,
      subtitle: 13 * S,
      gap: 72 * S,
      gapSuffix: 22 * S,
      lead: 13 * S,
      speedCode: 13 * S,
      speedValue: 15 * S,
      timeLabel: 11 * S,
      timeValue: 17 * S,
      footer: 11 * S,
      tag: 10 * S,
    },
  };
}

export function frameState(model: CardModel, payload: GhostLapPayload, tau: number): FrameState {
  const A = payload.driver_a;
  const B = payload.driver_b;
  const t = Math.max(0, Math.min(model.duration, tau));
  const rs = replayState(payload, t);
  const finished = t >= model.duration - 1e-9;
  const lead = rs.leader === "a" ? model.a : model.b;

  const dotA = pointAt(model.xs, model.ys, rs.fA);
  const dotB = pointAt(model.xs, model.ys, rs.fB);
  const trailA = trailPoints(model.xs, model.ys, A.t, t, 11, 0.15);
  const trailB = trailPoints(model.xs, model.ys, B.t, t, 11, 0.15);

  const mask = finished
    ? model.segments.map(() => true)
    : decidedMiniSectors(payload.mini_sectors, rs.fTrail).mask;

  const speed = (d: typeof A, code: CardDriver, f: number): FrameSpeed => {
    const kmh = valueAt(d.speed, f);
    return {
      code: code.code,
      color: code.color,
      kmh: Math.round(kmh),
      widthPct: Math.max(0, Math.min(100, (kmh / SPEED_MAX) * 100)),
    };
  };
  const time = (d: typeof A, code: CardDriver): FrameTime => {
    const done = t >= d.lap_time - 1e-9;
    return { code: code.code, color: code.color, text: formatLapTime(done ? d.lap_time : t), done };
  };

  const close = Math.hypot(dotA.x - dotB.x, dotA.y - dotB.y) < 22 * S;

  return {
    tau: t,
    finished,
    progress: model.duration > 0 ? Math.min(1, t / model.duration) : 0,
    gapText: `+${formatGap(rs.gapS)}`,
    leadLine: `${lead.last} ${finished ? "faster" : "ahead"}`,
    leadColor: lead.color,
    meters: finished ? "Final" : rs.gapM == null ? "" : `${Math.round(rs.gapM)} m on track`,
    dotA,
    dotB,
    trailA,
    trailB,
    decided: mask,
    tagBelowB: close,
    speeds: [speed(A, model.a, rs.fA), speed(B, model.b, rs.fB)],
    times: [time(A, model.a), time(B, model.b)],
    // A relative to B: negative = A faster.
    delta: finished ? formatSignedDelta(A.lap_time - B.lap_time) : "—",
  };
}
