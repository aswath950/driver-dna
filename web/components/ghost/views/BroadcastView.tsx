"use client";

import { useMemo } from "react";
import { broadcastModel } from "@/lib/ghost/broadcast";
import { replayDuration, replayState, sectorMarkers } from "@/lib/ghost/replay";
import type { GhostViewProps } from "@/lib/ghost/types";
import { GapTower, LapTimeBox } from "../broadcast/Overlays";
import { TrackMap } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

const GRID_BG: React.CSSProperties = {
  backgroundImage:
    "linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px)",
  backgroundSize: "40px 40px",
};

/** Template A: the whole lap on a big map with a live timing tower. */
export function BroadcastView({ payload }: GhostViewProps) {
  const duration = replayDuration(payload);
  const clock = useReplayClock({ duration, loop: true, holdS: 2.5 });
  const s = replayState(payload, clock.tau);
  const model = broadcastModel(payload, clock.tau);
  const markers = useMemo(() => sectorMarkers(payload), [payload]);

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Ghost lap replay"
        className="flex flex-col gap-3 border-2 border-[var(--f1-red)] bg-[#0c0c0c] p-3 shadow-[4px_4px_0_var(--f1-red)] xl:flex-row xl:p-4"
        style={GRID_BG}
      >
        <div className="min-w-0 flex-1 xl:self-center">
          <TrackMap
            payload={payload}
            viewW={1200}
            viewH={620}
            pad={46}
            fA={s.fA}
            fB={s.fB}
            tau={clock.tau}
            dominance="none"
            ariaLabel={`Track map of ${payload.circuit_name} with both cars`}
          />
        </div>
        {/* Beside the map at xl, below it otherwise, so the timing graphics never cover a car. */}
        <div className="flex flex-col gap-3 lg:flex-row xl:w-[260px] xl:shrink-0 xl:flex-col xl:justify-between">
          <GapTower tower={model.tower} />
          <LapTimeBox model={model} />
        </div>
      </section>
      <TransportBar clock={clock} duration={duration} markers={markers} idPrefix="broadcast" />
    </div>
  );
}
