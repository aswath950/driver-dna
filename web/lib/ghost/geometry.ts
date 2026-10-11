/**
 * Track fitting and SVG helpers for the ghost lap map. The API returns one
 * normalised track space (0..1000, y down); each view fits it into its own
 * box, optionally rotated 90 degrees clockwise (portrait cockpit map).
 */

import type { GhostTrack } from "./types";

export interface Fit {
  scale: number;
  tx: number;
  ty: number;
  rotated: boolean;
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

type TrackSize = Pick<GhostTrack, "width" | "height">;

export function fitTrack(
  track: TrackSize,
  boxW: number,
  boxH: number,
  pad: number,
  opts: { allowRotate?: boolean } = {},
): Fit {
  const availW = Math.max(1, boxW - 2 * pad);
  const availH = Math.max(1, boxH - 2 * pad);
  const w = Math.max(1e-6, track.width);
  const h = Math.max(1e-6, track.height);
  const plain = Math.min(availW / w, availH / h);
  const turned = Math.min(availW / h, availH / w);
  const rotated = !!opts.allowRotate && turned > plain;
  const scale = rotated ? turned : plain;
  const fw = (rotated ? h : w) * scale;
  const fh = (rotated ? w : h) * scale;
  return { scale, tx: (boxW - fw) / 2, ty: (boxH - fh) / 2, rotated };
}

/** Map a track-space point into box space. */
export function applyFit(fit: Fit, track: TrackSize, x: number, y: number): { x: number; y: number } {
  const rx = fit.rotated ? track.height - y : x;
  const ry = fit.rotated ? x : y;
  return { x: rx * fit.scale + fit.tx, y: ry * fit.scale + fit.ty };
}

/** Rotate (not scale or translate) a unit vector the way the fit rotates the track. */
export function applyFitVec(fit: Fit, nx: number, ny: number): { x: number; y: number } {
  return fit.rotated ? { x: -ny, y: nx } : { x: nx, y: ny };
}

export function projectTrack(
  track: Pick<GhostTrack, "width" | "height" | "x" | "y">,
  fit: Fit,
): { x: number[]; y: number[] } {
  const n = track.x.length;
  const x = new Array<number>(n);
  const y = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const p = applyFit(fit, track, track.x[i], track.y[i]);
    x[i] = p.x;
    y[i] = p.y;
  }
  return { x, y };
}

const r1 = (v: number) => v.toFixed(1);

export function pathFromPoints(xs: ArrayLike<number>, ys: ArrayLike<number>, closed = false): string {
  const n = xs.length;
  if (n === 0) return "";
  let d = `M${r1(xs[0])} ${r1(ys[0])}`;
  for (let i = 1; i < n; i++) d += `L${r1(xs[i])} ${r1(ys[i])}`;
  return closed ? `${d}Z` : d;
}

function indexOfFraction(n: number, f: number): number {
  return Math.max(0, Math.min(n - 1, Math.round(f * (n - 1))));
}

/** Open path over the points between lap fractions f0 and f1 (indices round(f * (n-1))). */
export function subPath(xs: ArrayLike<number>, ys: ArrayLike<number>, f0: number, f1: number): string {
  const n = xs.length;
  if (n === 0) return "";
  const i0 = indexOfFraction(n, f0);
  const i1 = indexOfFraction(n, f1);
  if (i1 < i0) return "";
  let d = `M${r1(xs[i0])} ${r1(ys[i0])}`;
  for (let i = i0 + 1; i <= i1; i++) d += `L${r1(xs[i])} ${r1(ys[i])}`;
  return d;
}

/**
 * Zoom box around the sub-path f0..f1: bounding box plus `margin`, widened to
 * the view aspect, capped at the view size and clamped inside the view.
 */
export function zoomBox(
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  f0: number,
  f1: number,
  viewW: number,
  viewH: number,
  margin: number,
): Box {
  const n = xs.length;
  if (n === 0) return { x: 0, y: 0, w: viewW, h: viewH };
  const i0 = indexOfFraction(n, Math.min(f0, f1));
  const i1 = indexOfFraction(n, Math.max(f0, f1));
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = i0; i <= i1; i++) {
    if (xs[i] < minX) minX = xs[i];
    if (xs[i] > maxX) maxX = xs[i];
    if (ys[i] < minY) minY = ys[i];
    if (ys[i] > maxY) maxY = ys[i];
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  let w = maxX - minX + 2 * margin;
  let h = maxY - minY + 2 * margin;
  const aspect = viewW / viewH;
  if (w / h < aspect) w = h * aspect;
  else h = w / aspect;
  if (w > viewW) {
    w = viewW;
    h = viewH;
  }
  const x = Math.max(0, Math.min(viewW - w, cx - w / 2));
  const y = Math.max(0, Math.min(viewH - h, cy - h / 2));
  return { x, y, w, h };
}

/**
 * Weighted blend of zoom boxes over `base`: base + sum(w * (box - base)) / max(1, sum(w)).
 * With total weight below 1 the view stays partly on `base`; above 1 it
 * becomes a normalised mix of the boxes.
 */
export function blendBox(base: Box, boxes: readonly Box[], weights: readonly number[]): Box {
  let sum = 0;
  let dx = 0;
  let dy = 0;
  let dw = 0;
  let dh = 0;
  boxes.forEach((b, i) => {
    const w = weights[i] ?? 0;
    if (w <= 0) return;
    sum += w;
    dx += w * (b.x - base.x);
    dy += w * (b.y - base.y);
    dw += w * (b.w - base.w);
    dh += w * (b.h - base.h);
  });
  const n = Math.max(1, sum);
  return { x: base.x + dx / n, y: base.y + dy / n, w: base.w + dw / n, h: base.h + dh / n };
}

export function smoothstep(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

export type TagSide = { h: "left" | "right"; v: "up" | "down" };

/**
 * Where a car's code tag sits relative to the car dot. Default is up-right;
 * `below` (close cars) prefers down-left. The side flips when the tag would
 * cross the box edge. `xPct`/`yPct` are the car position as 0..100 of the box.
 */
export function tagPlacement(
  xPct: number,
  yPct: number,
  below: boolean,
  edgeX = 14,
  edgeY = 18,
): { side: TagSide; transform: string } {
  let h: TagSide["h"] = below ? "left" : "right";
  let v: TagSide["v"] = below ? "down" : "up";
  if (h === "right" && xPct > 100 - edgeX) h = "left";
  else if (h === "left" && xPct < edgeX) h = "right";
  if (v === "up" && yPct < edgeY) v = "down";
  else if (v === "down" && yPct > 100 - edgeY) v = "up";
  const side: TagSide = { h, v };
  return { side, transform: tagTransform(side) };
}

export function tagTransform(side: TagSide): string {
  const tx = side.h === "right" ? "22%" : "-120%";
  const ty = side.v === "up" ? "-150%" : "40%";
  return `translate(${tx}, ${ty})`;
}

/** Approximate rendered tag size in px. */
export const TAG_W = 44;
export const TAG_H = 24;

interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Screen-px rect of a tag at car position `p` for a side (mirrors `tagTransform`). */
export function tagRect(p: { x: number; y: number }, side: TagSide, w = TAG_W, h = TAG_H): Rect {
  const x0 = side.h === "right" ? p.x + 0.22 * w : p.x - 1.2 * w;
  const y0 = side.v === "up" ? p.y - 1.5 * h : p.y + 0.4 * h;
  return { x0, y0, x1: x0 + w, y1: y0 + h };
}

/** True when the rects overlap or come within `gap` px of each other. */
export function rectsOverlap(a: Rect, b: Rect, gap = 0): boolean {
  return a.x0 < b.x1 + gap && b.x0 < a.x1 + gap && a.y0 < b.y1 + gap && b.y0 < a.y1 + gap;
}

/** Clearance kept between the two tags; also absorbs TAG_W/TAG_H being estimates. */
const TAG_GAP = 2;

const inside = (r: Rect, boxW: number, boxH: number) => r.x0 >= 0 && r.y0 >= 0 && r.x1 <= boxW && r.y1 <= boxH;

/**
 * Placement of both car tags in screen px. Defaults are up-right; when the
 * default rects overlap, the leader keeps up-right and the trailing car goes
 * down-left. Edge flips then keep each tag in the box, and if the flips make
 * them collide again the trailing tag flips vertically (then horizontally).
 * `a`/`b` are car positions in px relative to the box.
 */
export function placeTags(
  boxW: number,
  boxH: number,
  a: { x: number; y: number },
  b: { x: number; y: number },
  aAhead: boolean,
): { a: TagSide; b: TagSide; transformA: string; transformB: string; dyA: number; dyB: number } {
  // Like `tagPlacement`, but flips on the tag's real px rect instead of % insets.
  const flip = (p: { x: number; y: number }, below: boolean): TagSide => {
    let side: TagSide = below ? { h: "left", v: "down" } : { h: "right", v: "up" };
    const r = tagRect(p, side);
    if (side.h === "right" && r.x1 > boxW) side = { ...side, h: "left" };
    else if (side.h === "left" && r.x0 < 0) side = { ...side, h: "right" };
    if (side.v === "up" && r.y0 < 0) side = { ...side, v: "down" };
    else if (side.v === "down" && r.y1 > boxH) side = { ...side, v: "up" };
    return side;
  };
  let sa = flip(a, false);
  let sb = flip(b, false);
  const hit = () => rectsOverlap(tagRect(a, sa), tagRect(b, sb), TAG_GAP);
  if (hit()) {
    sa = flip(a, !aAhead);
    sb = flip(b, aAhead);
    if (hit()) {
      const trail = aAhead ? "b" : "a";
      const cur = trail === "a" ? sa : sb;
      const cands: TagSide[] = [
        { h: cur.h, v: cur.v === "up" ? "down" : "up" },
        { h: cur.h === "left" ? "right" : "left", v: cur.v },
        { h: cur.h === "left" ? "right" : "left", v: cur.v === "up" ? "down" : "up" },
      ];
      const pt = trail === "a" ? a : b;
      for (const c of cands) {
        if (!inside(tagRect(pt, c), boxW, boxH)) continue;
        const ra = tagRect(a, trail === "a" ? c : sa);
        const rb = tagRect(b, trail === "b" ? c : sb);
        if (!rectsOverlap(ra, rb, TAG_GAP)) {
          if (trail === "a") sa = c;
          else sb = c;
          break;
        }
      }
    }
  }
  // Last resort (cars crowded into a corner): stack the trailing tag next to the leader's.
  let dyA = 0;
  let dyB = 0;
  if (hit()) {
    const trailIsA = !aAhead;
    const leadRect = tagRect(trailIsA ? b : a, trailIsA ? sb : sa);
    const trailRect = tagRect(trailIsA ? a : b, trailIsA ? sa : sb);
    const down = leadRect.y1 + TAG_GAP - trailRect.y0;
    const up = leadRect.y0 - TAG_GAP - trailRect.y1;
    const dy = trailRect.y1 + down <= boxH ? down : up;
    if (trailIsA) dyA = dy;
    else dyB = dy;
  }
  const withDy = (side: TagSide, dy: number) => (dy ? `${tagTransform(side)} translateY(${dy.toFixed(1)}px)` : tagTransform(side));
  return { a: sa, b: sb, transformA: withDy(sa, dyA), transformB: withDy(sb, dyB), dyA, dyB };
}
