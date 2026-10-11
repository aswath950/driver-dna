import clsx from "clsx";
import type { BroadcastModel, SectorCellModel } from "@/lib/ghost/broadcast";

const OVL_BASE =
  "m-[10px] border border-white/20 bg-[rgba(17,17,17,0.94)] min-[760px]:absolute min-[760px]:m-0";
const LABEL = "text-[10px] uppercase tracking-[0.14em] text-white/[0.62]";

export function GapTower({ tower }: { tower: BroadcastModel["tower"] }) {
  return (
    <div className={clsx(OVL_BASE, "min-w-0 min-[760px]:right-[14px] min-[760px]:top-[14px] min-[760px]:min-w-[240px]")}>
      <div className={clsx(LABEL, "flex justify-between gap-4 border-b border-white/[0.12] px-3 py-[9px]")}>
        <span>Live gap</span>
        {tower.onTrackM != null && <span className="tabular-nums">{tower.onTrackM} m on track</span>}
      </div>
      {tower.rows.map((r) => (
        <div
          key={r.pos}
          className="grid grid-cols-[22px_4px_minmax(0,1fr)_auto] items-center gap-[10px] px-3 py-[9px]"
        >
          <span className="text-[15px] font-bold tabular-nums">{r.pos}</span>
          <span className="h-[26px] w-1" style={{ background: r.color }} />
          <span className="flex flex-col gap-px">
            <span className="text-base font-bold tracking-[0.05em]">{r.code}</span>
            <span className="text-[11px] tabular-nums text-white/[0.62]">{r.speed} km/h</span>
          </span>
          <span className="text-[17px] font-bold tabular-nums">{r.gap}</span>
        </div>
      ))}
    </div>
  );
}

function cellStyle(c: SectorCellModel) {
  return clsx(
    c.bold ? "font-bold" : "font-medium",
    c.tone === "pending" && "text-white/45",
    c.tone === "best" && "text-white",
    c.tone === "slow" && "text-white/[0.62]",
  );
}

export function LapTimeBox({ model }: { model: BroadcastModel }) {
  return (
    <div
      className={clsx(
        OVL_BASE,
        "mt-0 min-w-0 px-3 pb-3 pt-[10px] min-[760px]:bottom-[14px] min-[760px]:right-[14px] min-[760px]:min-w-[260px]",
      )}
    >
      <div className="flex items-baseline justify-between gap-4">
        <span className={LABEL}>Lap time</span>
        <span className="text-[28px] font-bold tabular-nums">{model.clock}</span>
      </div>
      <div className={clsx(LABEL, "mt-2 grid grid-cols-[44px_repeat(3,minmax(0,1fr))] gap-[10px]")}>
        <span />
        <span>S1</span>
        <span>S2</span>
        <span>S3</span>
      </div>
      {model.sectors.map((r) => (
        <div
          key={r.code}
          className="mt-[5px] grid grid-cols-[44px_repeat(3,minmax(0,1fr))] gap-[10px] text-[13px] tabular-nums"
        >
          <span className="font-bold" style={{ color: r.color }}>
            {r.code}
          </span>
          {r.cells.map((c, i) => (
            <span key={i} className={cellStyle(c)}>
              {c.text}
            </span>
          ))}
        </div>
      ))}
    </div>
  );
}
