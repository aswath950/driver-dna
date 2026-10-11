"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  applyFit,
  applyFitVec,
  fitTrack,
  pathFromPoints,
  placeTags,
  projectTrack,
  subPath,
  tagPlacement,
  type Box,
  type Fit,
} from "@/lib/ghost/geometry";
import { decidedMiniSectors, pointAt, trailPoints } from "@/lib/ghost/replay";
import type { GhostLapPayload, GhostTrack } from "@/lib/ghost/types";

const CORNER_OFFSET = 15;
const SECTOR_OFFSET = 23;
const TICK_HALF = 11;
const CLOSE_UNITS = 60;
const BG = "#0c0c0c";

export interface TrackHighlight {
  f0: number;
  f1: number;
  color: string;
  /** Stroke width in view units at zoom 1 (default: 40% of the track width). */
  width?: number;
}

export interface TrackMapProps {
  payload: GhostLapPayload;
  /** The view's coordinate box, e.g. 1200 x 620. Output is a viewBox of this size unless `viewBox` is given. */
  viewW: number;
  viewH: number;
  pad: number;
  /** Rotate the track 90 degrees clockwise when that fits larger (portrait boxes). */
  allowRotate?: boolean;
  /** Lap fractions of the two cars. */
  fA: number;
  fB: number;
  /** Replay time, for the trails. */
  tau: number;
  /** Trailing car's fraction for `dominance="decided"`; defaults to min(fA, fB). */
  fTrail?: number;
  dominance?: "none" | "decided";
  /** Default true. */
  showCorners?: boolean;
  /** Default true. */
  showSectors?: boolean;
  /** Default true. */
  showTrails?: boolean;
  /** Default true. */
  showTags?: boolean;
  /** Override the SVG viewBox (Story zoom). Labels and tags follow it. */
  viewBox?: Box;
  /** Under-stroke width in view units at zoom 1 (scaled with `viewBox`). Default 24. */
  trackWidth?: number;
  /** Car dot radius in view units at zoom 1 (scaled with `viewBox`). Default 11. */
  carRadius?: number;
  /** Sub-paths drawn over the track line in a colour (Story moments). */
  highlights?: TrackHighlight[];
  ariaLabel: string;
  className?: string;
  /** Extra HTML overlaid inside the aspect box (absolutely positioned by the caller). */
  children?: ReactNode;
}

/** The fit + projected track points a view needs to draw its own overlays in map space. */
export function useTrackProjection(
  track: GhostTrack,
  viewW: number,
  viewH: number,
  pad: number,
  allowRotate = false,
): { fit: Fit; xs: number[]; ys: number[] } {
  return useMemo(() => {
    const fit = fitTrack(track, viewW, viewH, pad, { allowRotate });
    const proj = projectTrack(track, fit);
    return { fit, xs: proj.x, ys: proj.y };
  }, [track, viewW, viewH, pad, allowRotate]);
}

interface Placed {
  key: string;
  text: string;
  left: number;
  top: number;
}

const pct = (v: number, origin: number, size: number) => ((v - origin) / size) * 100;
const visible = (p: number) => p > -3 && p < 103;

export function TrackMap({
  payload,
  viewW,
  viewH,
  pad,
  allowRotate = false,
  fA,
  fB,
  tau,
  fTrail,
  dominance = "none",
  showCorners = true,
  showSectors = true,
  showTrails = true,
  showTags = true,
  viewBox,
  trackWidth = 24,
  carRadius = 11,
  highlights,
  ariaLabel,
  className,
  children,
}: TrackMapProps) {
  const { track, driver_a: dA, driver_b: dB } = payload;
  const { fit, xs, ys } = useTrackProjection(track, viewW, viewH, pad, allowRotate);

  // Rendered width in px (0 = not measured yet, so SSR and hydration match).
  const boxRef = useRef<HTMLDivElement>(null);
  const [boxPx, setBoxPx] = useState(0);
  useEffect(() => {
    const el = boxRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setBoxPx(el.getBoundingClientRect().width));
    ro.observe(el);
    setBoxPx(el.getBoundingClientRect().width);
    return () => ro.disconnect();
  }, []);

  const vb: Box = viewBox ?? { x: 0, y: 0, w: viewW, h: viewH };
  // Zoom factor: label offsets, stroke widths and car size are multiplied by it
  // so they keep their on-screen size when a `viewBox` zooms in.
  const scale = vb.w / viewW;

  // ── Static geometry (memoised; only the cars, trails and tags change per frame) ──
  const trackPath = useMemo(() => pathFromPoints(xs, ys, true), [xs, ys]);

  const ticks = useMemo(() => {
    const tick = (m: GhostTrack["sectors"][number]) => {
      const p = applyFit(fit, track, m.x, m.y);
      const t = applyFitVec(fit, m.tx, m.ty);
      const px = -t.y * TICK_HALF * scale; // across the tangent
      const py = t.x * TICK_HALF * scale;
      return `M${(p.x - px).toFixed(1)} ${(p.y - py).toFixed(1)}L${(p.x + px).toFixed(1)} ${(p.y + py).toFixed(1)}`;
    };
    const marks = track.sectors;
    return {
      start: marks[0] ? tick(marks[0]) : "",
      mid: marks.slice(1).map(tick).join(""),
    };
  }, [fit, track, scale]);

  const miniPaths = useMemo(
    () => payload.mini_sectors.map((m) => subPath(xs, ys, m.start, m.end)),
    [payload.mini_sectors, xs, ys],
  );

  const placedCorners = useMemo<Placed[]>(() => {
    if (!showCorners) return [];
    return track.corners.flatMap((c) => {
      const p = applyFit(fit, track, c.x, c.y);
      const n = applyFitVec(fit, c.nx, c.ny);
      const left = pct(p.x + n.x * CORNER_OFFSET * scale, vb.x, vb.w);
      const top = pct(p.y + n.y * CORNER_OFFSET * scale, vb.y, vb.h);
      return visible(left) && visible(top) ? [{ key: `${c.label}-${c.fraction}`, text: c.label, left, top }] : [];
    });
  }, [showCorners, track, fit, scale, vb.x, vb.y, vb.w, vb.h]);

  const placedSectors = useMemo<Placed[]>(() => {
    if (!showSectors) return [];
    return track.sectors.flatMap((m) => {
      const p = applyFit(fit, track, m.x, m.y);
      const n = applyFitVec(fit, m.nx, m.ny);
      const left = pct(p.x + n.x * SECTOR_OFFSET * scale, vb.x, vb.w);
      const top = pct(p.y + n.y * SECTOR_OFFSET * scale, vb.y, vb.h);
      return visible(left) && visible(top) ? [{ key: m.label, text: m.label, left, top }] : [];
    });
  }, [showSectors, track, fit, scale, vb.x, vb.y, vb.w, vb.h]);

  // ── Per-frame state ──
  const pA = pointAt(xs, ys, fA);
  const pB = pointAt(xs, ys, fB);

  const decided = decidedMiniSectors(payload.mini_sectors, fTrail ?? Math.min(fA, fB));
  const dominancePaths = useMemo(() => {
    if (dominance !== "decided") return { a: "", b: "" };
    let a = "";
    let b = "";
    payload.mini_sectors.forEach((m, i) => {
      if (!decided.mask[i]) return;
      if (m.winner === "a") a += miniPaths[i];
      else b += miniPaths[i];
    });
    return { a, b };
    // `decided.decided` is monotone in fTrail, so the count is a sufficient key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dominance, decided.decided, payload.mini_sectors, miniPaths]);

  const trailA = showTrails ? trailPoints(xs, ys, dA.t, tau) : [];
  const trailB = showTrails ? trailPoints(xs, ys, dB.t, tau) : [];
  const toPoints = (pts: { x: number; y: number }[]) => pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const trailW = 8 * (carRadius / 11) * scale;

  const aAhead = fA >= fB;
  const close = Math.hypot(pA.x - pB.x, pA.y - pB.y) < CLOSE_UNITS * scale;
  const tagStyle = (p: { x: number; y: number }, below: boolean, transform?: string) => {
    const left = pct(p.x, vb.x, vb.w);
    const top = pct(p.y, vb.y, vb.h);
    return {
      left: `${left.toFixed(2)}%`,
      top: `${top.toFixed(2)}%`,
      transform: transform ?? tagPlacement(left, top, below).transform,
    };
  };
  // Measured: decide in screen px so the fixed-size tags never collide or clip.
  const placed = (() => {
    if (boxPx <= 0) return null;
    const boxH = (boxPx * viewH) / viewW;
    const toPx = (p: { x: number; y: number }) => ({
      x: ((p.x - vb.x) / vb.w) * boxPx,
      y: ((p.y - vb.y) / vb.h) * boxH,
    });
    return placeTags(boxPx, boxH, toPx(pA), toPx(pB), aAhead);
  })();

  return (
    <div
      ref={boxRef}
      className={`relative w-full overflow-hidden ${className ?? ""}`}
      style={{ aspectRatio: `${viewW} / ${viewH}` }}
    >
      <svg
        viewBox={`${vb.x} ${vb.y} ${vb.w} ${vb.h}`}
        role="img"
        aria-label={ariaLabel}
        className="absolute inset-0 block h-full w-full"
      >
        <path d={trackPath} fill="none" stroke="#2a2a2a" strokeWidth={trackWidth * scale} strokeLinejoin="round" />
        <path d={trackPath} fill="none" stroke="rgba(255,255,255,0.86)" strokeWidth={3 * scale} strokeLinejoin="round" />

        {dominance === "decided" && (
          <>
            <path d={dominancePaths.a} fill="none" stroke={dA.color} strokeWidth={trackWidth * 0.4 * scale} strokeLinejoin="round" />
            <path d={dominancePaths.b} fill="none" stroke={dB.color} strokeWidth={trackWidth * 0.4 * scale} strokeLinejoin="round" />
          </>
        )}

        {highlights?.map((h, i) => (
          <path
            key={i}
            d={subPath(xs, ys, h.f0, h.f1)}
            fill="none"
            stroke={h.color}
            strokeWidth={(h.width ?? trackWidth * 0.4) * scale}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}

        {showSectors && (
          <>
            <path d={ticks.mid} fill="none" stroke="#ffffff" strokeWidth={3 * scale} />
            <path d={ticks.start} fill="none" stroke="#E8002D" strokeWidth={5 * scale} />
          </>
        )}

        {showTrails && (
          <>
            <polyline
              points={toPoints(trailB)}
              fill="none"
              stroke={dB.color}
              strokeOpacity={0.45}
              strokeWidth={trailW}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <polyline
              points={toPoints(trailA)}
              fill="none"
              stroke={dA.color}
              strokeOpacity={0.45}
              strokeWidth={trailW}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </>
        )}

        <circle cx={pB.x} cy={pB.y} r={carRadius * scale} fill={dB.color} stroke={BG} strokeWidth={3 * scale} />
        <circle cx={pA.x} cy={pA.y} r={carRadius * scale} fill={dA.color} stroke={BG} strokeWidth={3 * scale} />
      </svg>

      {placedCorners.map((c) => (
        <span
          key={c.key}
          aria-hidden="true"
          className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 text-[11px] font-medium text-white/55"
          style={{ left: `${c.left.toFixed(2)}%`, top: `${c.top.toFixed(2)}%` }}
        >
          {c.text}
        </span>
      ))}

      {placedSectors.map((s) => (
        <span
          key={s.key}
          aria-hidden="true"
          className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 border border-white/35 bg-[#111111] px-[5px] py-[2px] text-[10px] font-bold tracking-[0.1em] text-white"
          style={{ left: `${s.left.toFixed(2)}%`, top: `${s.top.toFixed(2)}%` }}
        >
          {s.text}
        </span>
      ))}

      {showTags && (
        <>
          <span
            aria-hidden="true"
            className="pointer-events-none absolute px-[7px] py-[3px] text-xs font-bold tracking-[0.06em] text-[#111111]"
            style={{ ...tagStyle(pB, close && aAhead, placed?.transformB), background: dB.color }}
          >
            {dB.code}
          </span>
          <span
            aria-hidden="true"
            className="pointer-events-none absolute px-[7px] py-[3px] text-xs font-bold tracking-[0.06em] text-[#111111]"
            style={{ ...tagStyle(pA, close && !aAhead, placed?.transformA), background: dA.color }}
          >
            {dA.code}
          </span>
        </>
      )}

      {children}
    </div>
  );
}
