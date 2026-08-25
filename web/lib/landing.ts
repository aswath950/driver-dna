/**
 * Pure helpers for the landing page — standings-bar geometry, session labels,
 * and stat formatting.
 *
 * Kept free of React/DOM/fetch so the scaling and fallback logic can be unit
 * tested directly. The interesting cases are all degenerate inputs: an empty
 * standings list, a season where nobody has scored yet, and drivers whose team
 * has no colour on record. Each of those reaches this module in production the
 * first time a fresh season is hydrated.
 */

export const FALLBACK_TEAM_COLOR = "var(--f1-red)";

/**
 * Smallest bar width, in percent, for a driver with a non-zero score. Without
 * a floor, a driver on 1 point next to a leader on 400 renders as a bar too
 * thin to see, which reads as "no data" rather than "very few points".
 */
export const MIN_VISIBLE_BAR_PCT = 1.5;

export interface StandingLike {
  position: number;
  /** Serialised Postgres NUMERIC — arrives as a string like "248.00". */
  points: string | number;
  driver: {
    code: string;
    full_name: string;
    current_team?: { name: string; color_hex?: string | null } | null;
  };
}

export interface StandingBar {
  position: number;
  code: string;
  fullName: string;
  teamName: string | null;
  points: number;
  /** Bar width as a percentage of the leader's points, 0–100. */
  pct: number;
  color: string;
}

/**
 * Parse a points value that may arrive as a NUMERIC string.
 *
 * Postgres serialises NUMERIC columns as JSON strings, so `points` is "248.00",
 * not 248. Arithmetic on the raw value yields NaN, which propagates into the
 * bar width and collapses every bar to zero.
 */
export function parsePoints(value: string | number | null | undefined): number {
  if (typeof value === "number") return Number.isFinite(value) ? value : 0;
  if (typeof value !== "string") return 0;
  const parsed = Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

/**
 * Turn standings rows into bar geometry, widest first.
 *
 * Widths are scaled against the highest score in the returned slice, so the
 * leader always fills the track and the rest read as a proportion of the
 * leader rather than of some invisible absolute maximum.
 */
export function toStandingBars(
  rows: readonly StandingLike[],
  limit = 10,
): StandingBar[] {
  const slice = rows.slice(0, Math.max(0, limit));
  if (slice.length === 0) return [];

  const scored = slice.map((row) => ({ row, points: parsePoints(row.points) }));
  const max = Math.max(...scored.map((s) => s.points));

  return scored.map(({ row, points }) => ({
    position: row.position,
    code: row.driver.code,
    fullName: row.driver.full_name,
    teamName: row.driver.current_team?.name ?? null,
    points,
    // Pre-season every driver is on zero. Guard the divide, and render a row of
    // empty tracks rather than NaN-width bars.
    pct: max <= 0 ? 0 : Math.max(MIN_VISIBLE_BAR_PCT, (points / max) * 100),
    color: row.driver.current_team?.color_hex || FALLBACK_TEAM_COLOR,
  }));
}

export interface EventLike {
  id: number;
  name: string;
  round: number;
  start_date?: string | null;
}

/**
 * Most recent rounds first.
 *
 * The API returns events ordered by `round` ascending, and `events.round`
 * stores the OpenF1 *meeting_key* rather than a sequential round number — so
 * sorting on it is only incidentally chronological. Sort on `start_date`
 * instead, falling back to `round` for rows the ETL left undated, and put
 * undated events last so they never displace a real result.
 */
export function pickRecentEvents<T extends EventLike>(
  events: readonly T[],
  limit = 6,
): T[] {
  return [...events]
    .sort((a, b) => {
      if (a.start_date && b.start_date) {
        return a.start_date < b.start_date ? 1 : a.start_date > b.start_date ? -1 : 0;
      }
      if (a.start_date) return -1;
      if (b.start_date) return 1;
      return b.round - a.round;
    })
    .slice(0, Math.max(0, limit));
}

const SESSION_TYPE_LABELS: Record<string, string> = {
  FP1: "Practice 1",
  FP2: "Practice 2",
  FP3: "Practice 3",
  Q: "Qualifying",
  SQ: "Sprint Qualifying",
  S: "Sprint",
  R: "Race",
};

export function sessionTypeLabel(type: string): string {
  return SESSION_TYPE_LABELS[type] ?? type;
}

/** Call-to-action text for the featured session, e.g. "Monaco Grand Prix · Race". */
export function featuredCtaLabel(session: {
  event_name: string;
  type: string;
}): string {
  return `${session.event_name} · ${sessionTypeLabel(session.type)}`;
}

/**
 * Compact thousands formatting for the stat strip — 100800 → "100.8k".
 *
 * Lap-row counts run into six figures and would otherwise dominate the pill
 * they sit in.
 */
export function formatCount(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  if (value < 1000) return String(value);
  if (value < 1_000_000) {
    const k = value / 1000;
    // Drop the decimal once it stops adding information (1000 → "1k").
    return `${k >= 100 || Number.isInteger(k) ? Math.round(k) : k.toFixed(1)}k`;
  }
  return `${(value / 1_000_000).toFixed(1)}M`;
}
