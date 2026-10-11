/** Parsing/validation of the ghost page's `?a=&b=&view=` deep-link, and the inverse. */

import { VIEW_IDS, type ViewId } from "./types";

type Raw = string | string[] | undefined;

function first(v: Raw): string | undefined {
  return Array.isArray(v) ? v[0] : v;
}

function parseId(v: Raw, valid: ReadonlySet<number>): number | null {
  const s = first(v);
  if (s === undefined || !/^\d+$/.test(s)) return null;
  const n = Number(s);
  return valid.has(n) ? n : null;
}

export function parseView(v: Raw): ViewId {
  const s = first(v);
  return VIEW_IDS.find((id) => id === s) ?? "broadcast";
}

/**
 * Resolve the initial driver pair and view from search params. A driver id is
 * only accepted when it is in `driverIds`; otherwise A and B default to the
 * first two drivers (B skips whatever A is, so defaults never collide).
 * An explicit valid A === B is kept so the page can show its guard message.
 */
export function resolveGhostSelection(
  driverIds: readonly number[],
  params: { a?: Raw; b?: Raw; view?: Raw },
): { a: number; b: number; view: ViewId } {
  const valid = new Set(driverIds);
  const a = parseId(params.a, valid) ?? driverIds.find((id) => id !== parseId(params.b, valid)) ?? driverIds[0];
  const b = parseId(params.b, valid) ?? driverIds.find((id) => id !== a) ?? driverIds[0];
  return { a, b, view: parseView(params.view) };
}

export function ghostSearch(a: number, b: number, view: ViewId): string {
  return `?a=${a}&b=${b}&view=${view}`;
}
