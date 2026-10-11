import { redirect } from "next/navigation";
import Link from "next/link";
import { RACE_PICKER_PATH } from "@/lib/session-nav";
import { apiServer } from "@/lib/api";
import { resolveGhostSelection } from "@/lib/ghost/params";
import type { GhostPickerDriver } from "@/lib/ghost/types";
import { Card } from "@/components/ui/Card";
import { GhostLapClient } from "@/components/ghost/GhostLapClient";

export default async function GhostLapPage({
  params,
  searchParams,
}: {
  params: { sessionId: string };
  searchParams: { a?: string | string[]; b?: string | string[]; view?: string | string[] };
}) {
  const sid = Number(params.sessionId);
  if (!Number.isInteger(sid) || sid <= 0) redirect(RACE_PICKER_PATH);

  const [session, leaderboard] = await Promise.all([
    apiServer.getSession(sid).catch(() => null),
    apiServer.getLeaderboard(sid).catch(() => []),
  ]);

  // Stale/dead session URL: fall back to the picker like the race dashboard does.
  if (!session) redirect(RACE_PICKER_PATH);

  const drivers: GhostPickerDriver[] = leaderboard.map((r) => ({
    id: r.driver.id,
    code: r.driver.code,
    full_name: r.driver.full_name,
    team_name: r.team?.name ?? null,
  }));

  if (drivers.length < 2) {
    return (
      <div className="flex flex-col gap-4">
        <Link href={`/race/${sid}`} className="text-xs text-white/50 transition-colors hover:text-white/80">
          ← Race dashboard
        </Link>
        <Card>
          <p className="text-sm text-white/70">
            Ghost lap replay needs at least two drivers with results in this session.
          </p>
        </Card>
      </div>
    );
  }

  const { a, b, view } = resolveGhostSelection(
    drivers.map((d) => d.id),
    searchParams,
  );

  return <GhostLapClient sessionId={sid} drivers={drivers} initialA={a} initialB={b} initialView={view} />;
}
