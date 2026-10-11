/** Pure formatters for the ghost lap replay. */

const MINUS = "−"; // U+2212, matches the prototypes' typography

/** Seconds -> "m:ss.sss" (e.g. 78.2 -> "1:18.200"). */
export function formatLapTime(s: number): string {
  if (!Number.isFinite(s)) return "—";
  const totalMs = Math.round(Math.max(0, s) * 1000);
  const m = Math.floor(totalMs / 60000);
  const rem = totalMs - m * 60000;
  const sec = Math.floor(rem / 1000);
  const ms = rem - sec * 1000;
  return `${m}:${String(sec).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

/** Seconds -> "0.123" (unsigned, 3 dp). */
export function formatGap(s: number): string {
  if (!Number.isFinite(s)) return "—";
  return Math.abs(s).toFixed(3);
}

/** Signed delta: "−0.123" (U+2212) when negative, "+0.123" otherwise (zero is "+0.000"). */
export function formatSignedDelta(dt: number): string {
  if (!Number.isFinite(dt)) return "—";
  const text = Math.abs(dt).toFixed(3);
  return dt < 0 && Number(text) !== 0 ? `${MINUS}${text}` : `+${text}`;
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

/** ("Australian Grand Prix", 2026, "Q") -> "Australian GP 2026 · Qualifying". */
export function sessionLabel(eventName: string, year: number, sessionType: string): string {
  const event = eventName.replace(/ Grand Prix$/, " GP");
  const type = SESSION_TYPE_LABELS[sessionType] ?? sessionType;
  return `${event} ${year} · ${type}`;
}
