/**
 * Landing — the hook.
 *
 * One call to /api/v1/featured answers both of the landing page's questions:
 * which session is worth deep-linking into, and what honest numbers can we put
 * on screen. The primary action jumps straight to a fully-populated race
 * dashboard, so a first-time visitor is one click from real analytics instead
 * of picking their way through season → event → session → drivers → Load.
 *
 * The featured session is chosen server-side (telemetry cached, then races,
 * then most recent) and is guaranteed to have lap data, so the dashboard it
 * links to cannot 503.
 */

import Link from "next/link";
import { apiServer, type EventOut, type StandingRowOut } from "@/lib/api";
import { Card } from "@/components/ui/Card";
import { StatPill } from "@/components/ui/StatPill";
import { StandingsBars } from "@/components/landing/StandingsBars";
import { RACE_PICKER_PATH } from "@/lib/session-nav";
import {
  featuredCtaLabel,
  formatCount,
  pickRecentEvents,
  toStandingBars,
} from "@/lib/landing";

export const dynamic = "force-dynamic";

const PRIMARY_LINK =
  "border-2 border-[var(--f1-red)] bg-[var(--f1-red)] px-4 py-2 text-sm font-semibold " +
  "uppercase tracking-widest shadow-[3px_3px_0_var(--f1-red)] " +
  "hover:shadow-[5px_5px_0_var(--f1-red)] transition-shadow";

const SECONDARY_LINK =
  "border-2 border-white/40 px-4 py-2 text-sm font-semibold uppercase " +
  "tracking-widest text-white/80 hover:border-white hover:text-white transition-colors";

export default async function HomePage() {
  // A failure here is the backend being down, not a missing row — the endpoint
  // returns 200 with a null session on an un-hydrated database.
  const featured = await apiServer.getFeatured().catch(() => null);
  const season = featured?.stats.latest_season_year ?? null;

  // Deliberately sequential: the season to chart is whichever one actually has
  // hydrated data, which only /featured knows. Asking /seasons instead is the
  // bug this replaces — it returns the newest season row even when it's empty.
  const [standings, events] = season
    ? await Promise.all([
        apiServer.getStandings(season).catch(() => [] as StandingRowOut[]),
        // A full season is ~24 rows; fetch the calendar and sort by date here,
        // because the API can only order by `round` (an OpenF1 meeting_key).
        apiServer.listEvents(season, 50).catch(() => null),
      ])
    : [[] as StandingRowOut[], null];

  const bars = toStandingBars(standings, 10);
  const session = featured?.session ?? null;
  const stats = featured?.stats ?? null;
  const recentEvents: EventOut[] = pickRecentEvents(events?.data ?? [], 6);

  return (
    <div className="flex flex-col gap-6">
      {/* ── Hero ── */}
      <header className="flex flex-col gap-4">
        <div>
          <p className="text-xs uppercase tracking-widest text-[var(--f1-red)]">
            F1 telemetry analytics
          </p>
          <h1 className="mt-2 text-4xl font-bold tracking-tight sm:text-5xl">
            Driver DNA
          </h1>
          <p className="mt-2 max-w-2xl text-white/60">
            Per-lap telemetry, tyre degradation, undercut detection and an
            LLM race analyst — over real Formula 1 session data.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {session ? (
            <Link href={`/race/${session.session_id}`} className={PRIMARY_LINK}>
              Open {featuredCtaLabel(session)} →
            </Link>
          ) : null}
          <Link href={RACE_PICKER_PATH} className={SECONDARY_LINK}>
            Browse all sessions
          </Link>
        </div>

        {session ? (
          <p className="text-xs text-white/40">
            {session.circuit_name}
            {session.circuit_country ? ` · ${session.circuit_country}` : ""} ·{" "}
            {formatCount(session.lap_count)} laps · {session.driver_count} drivers
            {session.has_telemetry ? " · telemetry cached" : ""}
          </p>
        ) : null}
      </header>

      {/* ── Championship standings ── */}
      {featured === null ? (
        <Card title="Backend offline">
          <p className="text-white/80">
            Could not reach the API. Start it with{" "}
            <code className="bg-black/40 px-1">make backend</code>.
          </p>
        </Card>
      ) : season === null ? (
        <Card title="No data yet">
          <p className="text-white/80">
            The database has no hydrated sessions. Seed one with{" "}
            <code className="bg-black/40 px-1">
              make hydrate YEAR=2026 GP=&quot;Monaco Grand Prix&quot; SESSION=R
            </code>
            .
          </p>
        </Card>
      ) : (
        <Card title={`${season} championship`}>
          <StandingsBars bars={bars} />
        </Card>
      )}

      {/* ── Stat strip ── */}
      {stats ? (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <StatPill label="Sessions" value={formatCount(stats.sessions_with_lap_data)} />
          <StatPill label="Lap records" value={formatCount(stats.total_laps)} />
          <StatPill label="Drivers" value={formatCount(stats.drivers)} />
          <StatPill
            label="Telemetry cached"
            value={formatCount(stats.sessions_with_telemetry)}
          />
        </div>
      ) : null}

      {/* ── Recent events ── */}
      {recentEvents.length > 0 ? (
        <section className="flex flex-col gap-3">
          <h2 className="text-sm uppercase tracking-widest text-white/50">
            Recent rounds
          </h2>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {recentEvents.map((e) => (
              <Link key={e.id} href={`/event/${e.id}`}>
                <Card className="hover:translate-x-[-2px] hover:translate-y-[-2px] transition-transform">
                  <div className="text-lg font-semibold">{e.name}</div>
                  {e.start_date ? (
                    <div className="mt-2 text-xs text-white/40">{e.start_date}</div>
                  ) : null}
                </Card>
              </Link>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}
