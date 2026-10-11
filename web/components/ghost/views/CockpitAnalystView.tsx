"use client";

import { formatGap } from "@/lib/ghost/format";
import { decidedMiniSectors, replayDuration, replayState, sectorMarkers } from "@/lib/ghost/replay";
import type { GhostViewProps } from "@/lib/ghost/types";
import { TrackMap } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

/** Placeholder: GL-5 replaces this with the cockpit panels, dominance map and telemetry chart. */
export function CockpitAnalystView({ payload }: GhostViewProps) {
  const duration = replayDuration(payload);
  const clock = useReplayClock({ duration, loop: true, holdS: 2.5 });
  const s = replayState(payload, clock.tau);
  const d = decidedMiniSectors(payload.mini_sectors, s.fTrail);
  const { driver_a: a, driver_b: b } = payload;

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Mini-sector dominance map"
        className="mx-auto w-full max-w-sm border-2 border-[var(--f1-red)] bg-[#0c0c0c] shadow-[4px_4px_0_var(--f1-red)]"
      >
        <TrackMap
          payload={payload}
          viewW={420}
          viewH={560}
          pad={40}
          allowRotate
          fA={s.fA}
          fB={s.fB}
          tau={clock.tau}
          dominance="decided"
          showTags={false}
          trackWidth={16}
          carRadius={9}
          ariaLabel={`Track map of ${payload.circuit_name}, coloured by who was quicker in each decided mini-sector`}
        />
      </section>
      <p className="text-sm tabular-nums text-white/70">
        {formatGap(s.gapS)}s · {a.code} quicker in {d.tallyA} · {b.code} quicker in {d.tallyB} ({d.decided} of 25 decided)
      </p>
      <TransportBar clock={clock} duration={duration} markers={sectorMarkers(payload)} idPrefix="cockpit" />
    </div>
  );
}
