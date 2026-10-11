"use client";

import { formatLapTime } from "@/lib/ghost/format";
import { replayDuration, replayState } from "@/lib/ghost/replay";
import type { GhostViewProps } from "@/lib/ghost/types";
import { TrackMap } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

/** Placeholder: GL-6 replaces this with the zooming, auto-pausing story view. */
export function StoryView({ payload }: GhostViewProps) {
  const duration = replayDuration(payload);
  const stopAt = duration + 1;
  const clock = useReplayClock({
    duration,
    loop: false,
    stopAt,
    stops: payload.moments.map((m) => m.t_exit + 0.1),
  });
  const s = replayState(payload, clock.tau);
  const { driver_a: a, driver_b: b } = payload;
  const winner = a.lap_time <= b.lap_time ? a : b;

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Ghost lap story"
        className="border-2 border-[var(--f1-red)] bg-[#0c0c0c] shadow-[4px_4px_0_var(--f1-red)]"
      >
        <TrackMap
          payload={payload}
          viewW={960}
          viewH={480}
          pad={40}
          fA={s.fA}
          fB={s.fB}
          tau={clock.tau}
          ariaLabel={`Track map of ${payload.circuit_name} with both cars`}
        />
      </section>
      <p className="text-sm tabular-nums text-white/70">
        {winner.code} fastest by {Math.abs(a.lap_time - b.lap_time).toFixed(3)}s ({formatLapTime(a.lap_time)} vs{" "}
        {formatLapTime(b.lap_time)}) · {payload.moments.length} key moments
      </p>
      <TransportBar clock={clock} duration={duration} scrubEnd={stopAt} idPrefix="story" />
    </div>
  );
}
