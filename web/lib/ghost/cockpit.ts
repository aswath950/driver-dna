/**
 * View-only maths for the Cockpit + Analyst view: speed gauge arc, rev LEDs,
 * lap-distance chart scales, brake runs and mini-sector bar geometry.
 * Pure (no React/DOM); ported from the prototype helpers
 * _arc / _leds / _G / _xf / _ySp / _yTh / _yGp / runs.
 */

// ── Speed gauge (200 x 170 view, 270 degrees, gap at the bottom) ──

export const GAUGE_MAX_KMH = 350;
export const GAUGE_CX = 100;
export const GAUGE_CY = 100;
export const GAUGE_R = 80;
const GAUGE_START_DEG = 135;
const GAUGE_SWEEP_DEG = 270;

const rad = (deg: number) => (deg * Math.PI) / 180;
const gaugePoint = (frac: number, r: number) => {
  const th = rad(GAUGE_START_DEG + GAUGE_SWEEP_DEG * frac);
  return { x: GAUGE_CX + r * Math.cos(th), y: GAUGE_CY + r * Math.sin(th) };
};

/** Full background track of the gauge (0..max). */
export function gaugeTrackPath(): string {
  return gaugeArcPath(1);
}

/**
 * Value arc for `frac` (0..1 of the 270 degree sweep), starting at the lower-left.
 * The fraction is clamped to [0.004, 1] so a stationary car still draws a stub;
 * the large-arc flag is set once the sweep passes 180 degrees.
 */
export function gaugeArcPath(frac: number): string {
  const f = Math.max(0.004, Math.min(1, Number.isFinite(frac) ? frac : 0));
  const start = gaugePoint(0, GAUGE_R);
  const end = gaugePoint(f, GAUGE_R);
  const large = GAUGE_SWEEP_DEG * f > 180 ? 1 : 0;
  return `M${start.x.toFixed(2)} ${start.y.toFixed(2)} A${GAUGE_R} ${GAUGE_R} 0 ${large} 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

/** Radial tick marks every `step` km/h from 0 to the gauge maximum. */
export function gaugeTicksPath(step = 50, max = GAUGE_MAX_KMH): string {
  let d = "";
  for (let s = 0; s <= max; s += step) {
    const a = gaugePoint(s / max, 62);
    const b = gaugePoint(s / max, 69);
    d += `M${a.x.toFixed(1)} ${a.y.toFixed(1)}L${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
  }
  return d;
}

// ── Rev LEDs ──

export const LED_COUNT = 15;
export const LED_OFF = "#2a2a2a";
export const LED_RANGE_RPM = 2600;

/** Colour of LED `i` (0..14): 5 green, 5 red, 5 purple. */
export function ledColor(i: number): string {
  return i < 5 ? "#2BD46B" : i < 10 ? "#E8002D" : "#8B5CF6";
}

/** How many of the 15 LEDs are lit: the top 2600 rpm below `rpmMax` maps onto 0..15. */
export function ledLitCount(rpm: number, rpmMax: number): number {
  const lit = Math.round(((rpm - (rpmMax - LED_RANGE_RPM)) / LED_RANGE_RPM) * LED_COUNT);
  return Number.isFinite(lit) ? Math.max(0, Math.min(LED_COUNT, lit)) : 0;
}

export interface Led {
  color: string;
  on: boolean;
}

export function ledState(rpm: number, rpmMax: number): Led[] {
  const lit = ledLitCount(rpm, rpmMax);
  return Array.from({ length: LED_COUNT }, (_, i) => ({ color: ledColor(i), on: i < lit }));
}

// ── Lap-distance chart (1200 x 500 view) ──

export const CHART = {
  w: 1200,
  h: 500,
  x0: 58,
  x1: 1186,
  spTop: 30,
  spBot: 170,
  spMin: 50,
  spMax: 340,
  thTop: 198,
  thBot: 248,
  /** Brake bands: [top, bottom] for A then B. */
  bandA: [272, 282] as [number, number],
  bandB: [286, 296] as [number, number],
  gpTop: 322,
  gpBot: 392,
  gz: 357,
  msTop: 418,
  msBot: 478,
  mid: 448,
} as const;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** Lap fraction -> chart x. */
export function chartX(f: number): number {
  return CHART.x0 + clamp(f, 0, 1) * (CHART.x1 - CHART.x0);
}

/** Speed (km/h, clamped to 50..340) -> chart y. */
export function speedY(kmh: number): number {
  const c = clamp(kmh, CHART.spMin, CHART.spMax);
  return CHART.spBot - ((c - CHART.spMin) / (CHART.spMax - CHART.spMin)) * (CHART.spBot - CHART.spTop);
}

/** Throttle (0..100, clamped) -> chart y. */
export function throttleY(pct: number): number {
  const c = clamp(pct, 0, 100);
  return CHART.thBot - (c / 100) * (CHART.thBot - CHART.thTop);
}

/** Symmetric range of the gap lane: ceil(max|gap| * 10) / 10, never below 0.1. */
export function gapRange(gap: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < gap.length; i++) m = Math.max(m, Math.abs(gap[i]));
  return Math.max(0.1, Math.ceil(m * 10 - 1e-9) / 10);
}

/** Gap (s, clamped to +-range; positive = A ahead = above zero) -> chart y. */
export function gapY(g: number, range: number): number {
  const c = clamp(g, -range, range);
  return CHART.gz - (c / range) * ((CHART.gpBot - CHART.gpTop) / 2);
}

/** Value of the +-tick labels on the gap lane. */
export function gapTickValue(range: number): number {
  return range >= 1 ? 1 : 0.5;
}

/** "x,y x,y ..." polyline for an array spread evenly over the lap fraction. */
export function polylinePoints(values: ArrayLike<number>, yOf: (v: number) => number): string {
  const n = values.length;
  const parts: string[] = [];
  for (let i = 0; i < n; i++) {
    const x = chartX(n > 1 ? i / (n - 1) : 0);
    parts.push(`${x.toFixed(1)},${yOf(values[i]).toFixed(1)}`);
  }
  return parts.join(" ");
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Closed-rectangle SVG sub-path. */
export function rectPath(r: Rect): string {
  return `M${r.x.toFixed(1)} ${r.y.toFixed(1)}h${r.w.toFixed(1)}v${r.h.toFixed(1)}h${(-r.w).toFixed(1)}z`;
}

/** Consecutive samples where `arr[i] > 0` become one rectangle in the given band (min width 2). */
export function brakeRuns(arr: ArrayLike<number>, band: readonly [number, number]): Rect[] {
  const n = arr.length;
  const out: Rect[] = [];
  let i0 = -1;
  for (let i = 0; i <= n; i++) {
    const on = i < n && arr[i] > 0;
    if (on && i0 < 0) i0 = i;
    if (!on && i0 >= 0) {
      const xa = chartX(n > 1 ? i0 / (n - 1) : 0);
      const xb = chartX(n > 1 ? (i - 1) / (n - 1) : 0);
      out.push({ x: xa, y: band[0], w: Math.max(2, xb - xa), h: band[1] - band[0] });
      i0 = -1;
    }
  }
  return out;
}

export const MINI_SLOTS = 25;

/** Outline box of mini-sector slot `index` (full lane height). */
export function miniSlotRect(index: number): Rect {
  const sw = (CHART.x1 - CHART.x0) / MINI_SLOTS;
  return { x: CHART.x0 + index * sw + 2, y: CHART.msTop + 1, w: sw - 4, h: CHART.msBot - CHART.msTop - 2 };
}

/**
 * Bar for a decided slot: above the midline for an A win, below for a B win,
 * height proportional to margin / maxMargin (minimum 3).
 */
export function miniBarRect(index: number, winner: "a" | "b", margin: number, maxMargin: number): Rect {
  const slot = miniSlotRect(index);
  const half = (CHART.msBot - CHART.msTop) / 2 - 3;
  const ratio = maxMargin > 0 ? margin / maxMargin : 0;
  const h = Math.max(3, ratio * half);
  return { x: slot.x, y: winner === "a" ? CHART.mid - h : CHART.mid, w: slot.w, h };
}

/** Largest margin across the mini-sectors (falls back to 1 so ratios stay finite). */
export function maxMargin(minis: readonly { margin: number }[]): number {
  let m = 0;
  for (const s of minis) m = Math.max(m, s.margin);
  return m > 0 ? m : 1;
}
