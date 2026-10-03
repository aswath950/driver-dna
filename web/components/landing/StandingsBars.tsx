import type { StandingBar } from "@/lib/landing";

/**
 * Championship standings as proportional bars in real team colours.
 *
 * Plain divs rather than a chart library: the landing page is the one route
 * that must stay light, and Plotly is ~3 MB. Position, name, and points are
 * rendered as text — the bar is decoration, never the only carrier of meaning.
 */
export function StandingsBars({ bars }: { bars: StandingBar[] }) {
  if (bars.length === 0) {
    return (
      <p className="text-sm text-white/50">
        No championship points recorded for this season yet.
      </p>
    );
  }

  return (
    <ol className="flex flex-col gap-2">
      {bars.map((bar) => (
        <li key={bar.code} className="flex items-center gap-2 sm:gap-3">
          <span className="w-5 shrink-0 text-right text-xs tabular-nums text-white/40">
            {bar.position}
          </span>

          <span className="w-10 shrink-0 font-bold tracking-wide">{bar.code}</span>

          <span className="hidden w-40 shrink-0 truncate text-sm text-white/60 lg:block">
            {bar.teamName ?? bar.fullName}
          </span>

          <span className="h-5 min-w-0 flex-1 bg-white/5">
            <span
              className="block h-full"
              style={{ width: `${bar.pct}%`, backgroundColor: bar.color }}
            />
          </span>

          <span className="w-14 shrink-0 text-right text-sm font-semibold tabular-nums">
            {bar.points}
          </span>
        </li>
      ))}
    </ol>
  );
}
