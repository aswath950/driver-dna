import { formatGap, formatSignedDelta } from "@/lib/ghost/format";
import { nearestAt, valueAt, type SectorCell } from "@/lib/ghost/replay";
import type { GhostDriver } from "@/lib/ghost/types";
import { RevLights } from "./RevLights";
import { SpeedGauge } from "./SpeedGauge";

interface Props {
  driver: GhostDriver;
  /** The driver's lap fraction. */
  f: number;
  isLead: boolean;
  /** |gap| in seconds, shown on the trailing car's pill. */
  gapS: number;
  cells: [SectorCell, SectorCell, SectorCell];
  /** Extra classes (grid ordering from the parent). */
  className?: string;
}

const LABEL = "text-[10px] uppercase tracking-[0.14em] text-white/60";

export function CockpitPanel({ driver, f, isLead, gapS, cells, className }: Props) {
  const speed = valueAt(driver.speed, f);
  const throttle = Math.round(valueAt(driver.throttle, f));
  const braking = nearestAt(driver.brake, f) > 0;
  const gear = nearestAt(driver.gear, f);

  return (
    <section
      aria-label={`${driver.full_name} cockpit`}
      className={`flex min-w-0 flex-col border-2 border-[var(--f1-red)] bg-[#1a1a1a] shadow-[4px_4px_0_var(--f1-red)] ${className ?? ""}`}
    >
      <div aria-hidden="true" className="h-1.5" style={{ background: driver.color }} />
      <div className="flex flex-col gap-4 p-4">
        <div className="flex items-center gap-3.5">
          <span className="text-[44px] font-bold leading-none tabular-nums" style={{ color: driver.color }}>
            {driver.car_number}
          </span>
          <div className="flex min-w-0 flex-col gap-0.5">
            <span className="text-xl font-bold tracking-[0.06em]">{driver.code}</span>
            <span className="truncate text-[13px] text-white/70">
              {driver.full_name}
              {driver.team_name ? ` · ${driver.team_name}` : ""}
            </span>
          </div>
          <span
            className={
              "ml-auto px-[9px] py-[5px] text-xs font-bold uppercase tracking-[0.08em] tabular-nums " +
              (isLead ? "bg-white text-[#111111]" : "text-white shadow-[inset_0_0_0_2px_rgba(255,255,255,0.4)]")
            }
          >
            {isLead ? "Ahead" : `+${formatGap(gapS)}`}
          </span>
        </div>

        <SpeedGauge speed={speed} color={driver.color} />
        <RevLights rpm={valueAt(driver.rpm, f)} rpmMax={driver.rpm_max} />

        <div className="grid grid-cols-[76px_minmax(0,1fr)] gap-3.5">
          <div className="flex flex-col items-center justify-center gap-0.5 border-2 border-white/40 py-2">
            <span className={LABEL}>Gear</span>
            <span className="text-[44px] font-bold leading-none tabular-nums">{gear}</span>
          </div>
          <div className="flex flex-col justify-center gap-3">
            <div className="flex flex-col gap-[5px]">
              <div className="flex justify-between text-[11px] uppercase tracking-[0.12em] text-white/60">
                <span>Throttle</span>
                <span className="tabular-nums text-white">{throttle}%</span>
              </div>
              <div aria-hidden="true" className="h-2.5 bg-[#2a2a2a]">
                <div className="h-full" style={{ width: `${throttle}%`, background: driver.color }} />
              </div>
            </div>
            <div className="flex flex-col gap-[5px]">
              <div className="flex justify-between text-[11px] uppercase tracking-[0.12em] text-white/60">
                <span>Brake</span>
                <span className="text-white">{braking ? "On" : "Off"}</span>
              </div>
              <div aria-hidden="true" className="h-2.5 bg-[#2a2a2a]">
                <div className="h-full bg-[#E8002D]" style={{ width: braking ? "100%" : "0%" }} />
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 border-t border-white/10 pt-3.5">
          {cells.map((c, i) => (
            <div
              key={i}
              className={
                "flex flex-col gap-0.5 px-[9px] py-[7px] " +
                (c.best
                  ? "bg-[rgba(139,92,246,0.2)] shadow-[inset_0_0_0_1px_#8B5CF6]"
                  : "bg-transparent shadow-[inset_0_0_0_1px_rgba(255,255,255,0.14)]")
              }
            >
              <span className={LABEL}>{`S${i + 1}`}</span>
              <span className={"text-base font-bold tabular-nums " + (c.passed ? "text-white" : "text-white/45")}>
                {c.time == null ? "—" : c.time.toFixed(3)}
              </span>
              <span className="min-h-[15px] text-[11px] tabular-nums text-white/70">
                {c.delta == null ? "" : formatSignedDelta(c.delta)}
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
