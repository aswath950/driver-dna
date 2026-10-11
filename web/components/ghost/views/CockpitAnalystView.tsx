"use client";

import { formatGap } from "@/lib/ghost/format";
import {
  decidedMiniSectors,
  replayDuration,
  replayState,
  sectorCells,
  sectorMarkers,
} from "@/lib/ghost/replay";
import type { GhostViewProps } from "@/lib/ghost/types";
import { CockpitPanel } from "../cockpit/CockpitPanel";
import { LapDistanceChart } from "../cockpit/LapDistanceChart";
import { TrackMap } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

const CARD = "border-2 border-[var(--f1-red)] bg-[#1a1a1a] shadow-[4px_4px_0_var(--f1-red)]";
const H2 = "m-0 text-xs font-bold uppercase tracking-[0.14em] text-white/80";

export function CockpitAnalystView({ payload }: GhostViewProps) {
  const duration = replayDuration(payload);
  const clock = useReplayClock({ duration, loop: true, holdS: 2.5 });
  const s = replayState(payload, clock.tau);
  const d = decidedMiniSectors(payload.mini_sectors, s.fTrail);
  const { driver_a: a, driver_b: b, sector_fractions: sf } = payload;
  const lead = s.leader === "a" ? a : b;

  const cellsA = sectorCells(a, b, s.fA, s.fB, sf);
  const cellsB = sectorCells(b, a, s.fB, s.fA, sf);

  return (
    <div className="flex flex-col gap-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 xl:grid-cols-[minmax(0,1fr)_minmax(260px,340px)_minmax(0,1fr)]">
        <CockpitPanel driver={a} f={s.fA} isLead={s.aAhead} gapS={s.gapS} cells={cellsA} className="order-1" />

        <section aria-labelledby="ckx-map" className={`${CARD} order-2 flex min-w-0 flex-col gap-3 p-3.5 lg:order-3 lg:col-span-2 xl:order-2 xl:col-span-1`}>
          <div className="flex flex-wrap items-baseline justify-between gap-x-3">
            <h2 id="ckx-map" className={H2}>Track dominance</h2>
            <span className="text-[13px] tabular-nums text-white/70">
              {a.code} {d.tallyA} · {b.code} {d.tallyB} · {d.decided} of 25 decided
            </span>
          </div>
          <div className="mx-auto flex w-full max-w-[420px] flex-col gap-3 xl:max-w-none">
            <TrackMap
              payload={payload}
              viewW={360}
              viewH={540}
              pad={30}
              allowRotate
              fA={s.fA}
              fB={s.fB}
              tau={clock.tau}
              fTrail={s.fTrail}
              dominance="decided"
              trackWidth={16}
              carRadius={8}
              className="bg-[#141414]"
              ariaLabel={`Track map of ${payload.circuit_name}, coloured by who was quicker in each decided mini-sector`}
            />
            <div aria-live="off" className="flex flex-col gap-1 border border-white/20 bg-[#111111] px-3 py-2.5">
              <span className="text-[10px] uppercase tracking-[0.14em] text-white/60">Gap</span>
              <span className="text-[30px] font-bold leading-none tabular-nums">{formatGap(s.gapS)}s</span>
              <span className="text-xs font-bold" style={{ color: lead.color }}>
                {lead.code} ahead
              </span>
              {s.gapM != null && (
                <span className="text-xs tabular-nums text-white/70">{Math.round(s.gapM)} m on track</span>
              )}
            </div>
          </div>
        </section>

        <CockpitPanel driver={b} f={s.fB} isLead={!s.aAhead} gapS={s.gapS} cells={cellsB} className="order-3 lg:order-2 xl:order-3" />
      </div>

      <TransportBar clock={clock} duration={duration} markers={sectorMarkers(payload)} idPrefix="cockpit" />

      <section aria-labelledby="ckx-trace" className={`${CARD} flex min-w-0 flex-col gap-3 p-4`}>
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <h2 id="ckx-trace" className={H2}>Telemetry and mini-sectors by lap distance</h2>
          <div className="flex flex-wrap gap-x-3.5 gap-y-1.5 text-xs text-white/80">
            <LegendItem color={a.color} label={a.full_name} />
            <LegendItem color={b.color} label={b.full_name} />
            <LegendItem color="#ffffff" label="Gap" />
          </div>
        </div>
        <LapDistanceChart
          payload={payload}
          fA={s.fA}
          fB={s.fB}
          fLead={s.fLead}
          gapSigned={s.gapSigned}
          decided={d}
        />
        <p className="m-0 text-[11px] tabular-nums text-white/60 sm:hidden">
          Decided {a.code} {d.tallyA} · {b.code} {d.tallyB}
        </p>
      </section>
    </div>
  );
}

function LegendItem({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden="true" className="h-0.5 w-4" style={{ background: color }} />
      {label}
    </span>
  );
}
