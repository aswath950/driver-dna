"use client";

import { formatGap } from "@/lib/ghost/format";
import { replayDuration, replayState, sectorMarkers } from "@/lib/ghost/replay";
import type { GhostViewProps } from "@/lib/ghost/types";
import { TrackMap } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

/** Placeholder: GL-4 replaces this with the full Broadcast view. */
export function BroadcastView({ payload }: GhostViewProps) {
  const duration = replayDuration(payload);
  const clock = useReplayClock({ duration, loop: true, holdS: 2.5 });
  const s = replayState(payload, clock.tau);
  const lead = s.leader === "a" ? payload.driver_a : payload.driver_b;

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Ghost lap replay"
        className="border-2 border-[var(--f1-red)] bg-[#0c0c0c] shadow-[4px_4px_0_var(--f1-red)]"
      >
        <TrackMap
          payload={payload}
          viewW={1200}
          viewH={620}
          pad={46}
          fA={s.fA}
          fB={s.fB}
          tau={clock.tau}
          ariaLabel={`Track map of ${payload.circuit_name} with both cars`}
        />
      </section>
      <p className="text-sm tabular-nums text-white/70">
        {lead.code} leads by {formatGap(s.gapS)}s
        {s.gapM != null ? ` · ${Math.round(s.gapM)} m on track` : ""}
      </p>
      <TransportBar clock={clock} duration={duration} markers={sectorMarkers(payload)} idPrefix="broadcast" />
    </div>
  );
}
