"use client";

import { useMemo, useState } from "react";
import { blendBox, zoomBox } from "@/lib/ghost/geometry";
import { replayDuration, replayState, decidedMiniSectors } from "@/lib/ghost/replay";
import {
  activeMomentIndex,
  cornerSourceNote,
  gainerColor,
  gapStripGeometry,
  insightIndex,
  momentCount,
  momentMarkers,
  momentWeights,
  winnerLoser,
} from "@/lib/ghost/story";
import type { GhostViewProps } from "@/lib/ghost/types";
import { FinalCard } from "../story/FinalCard";
import { GapStrip } from "../story/GapStrip";
import { InsightCard } from "../story/InsightCard";
import { MomentList } from "../story/MomentList";
import { TrackMap, useTrackProjection } from "../TrackMap";
import { TransportBar } from "../TransportBar";
import { useReplayClock } from "../useReplayClock";

const VIEW_W = 960;
const VIEW_H = 480;
const PAD = 40;
const ZOOM_MARGIN = 75;
const FULL = { x: 0, y: 0, w: VIEW_W, h: VIEW_H };
const CHIP = "border border-white/20 bg-[rgba(17,17,17,0.94)]";

export function StoryView({ payload, sessionLabel }: GhostViewProps) {
  const { driver_a: a, driver_b: b, moments } = payload;
  const cornerNote = cornerSourceNote(payload.corner_source);
  const duration = replayDuration(payload);
  const scrubEnd = duration + 1;
  const [autoPause, setAutoPause] = useState(true);

  const clock = useReplayClock({
    duration,
    loop: false,
    stopAt: scrubEnd,
    stops: autoPause ? moments.map((m) => m.t_exit + 0.1) : [],
  });
  const tau = clock.tau;

  const { xs, ys } = useTrackProjection(payload.track, VIEW_W, VIEW_H, PAD);
  const boxes = useMemo(
    () => moments.map((m) => zoomBox(xs, ys, m.start_fraction, m.end_fraction, VIEW_W, VIEW_H, ZOOM_MARGIN)),
    [moments, xs, ys],
  );
  const stripGeo = useMemo(() => gapStripGeometry(payload.gap, moments), [payload.gap, moments]);
  const markers = useMemo(() => momentMarkers(moments, scrubEnd, a, b), [moments, scrubEnd, a, b]);
  const { winner, loser, delta } = winnerLoser(a, b);
  const mini = useMemo(() => decidedMiniSectors(payload.mini_sectors, 1), [payload.mini_sectors]);

  const s = replayState(payload, tau);
  const weights = momentWeights(moments, tau);
  const active = activeMomentIndex(weights);
  const viewBox = blendBox(FULL, boxes, weights);
  const pausedAt = !clock.playing && clock.stoppedAt >= 0 ? clock.stoppedAt : -1;
  const ins = insightIndex(moments, tau, pausedAt, active);
  const showFinal = tau >= duration + 0.5;
  const leader = s.leader === "a" ? a : b;

  const highlights =
    active >= 0
      ? [
          {
            f0: moments[active].start_fraction,
            f1: moments[active].end_fraction,
            color: gainerColor(moments[active], a, b) + "73",
            width: 18,
          },
        ]
      : undefined;

  const chips = (capCls: string, gapCls: string) => (
    <>
      <div className={`${CHIP} ${capCls} px-2.5 py-1.5 text-xs font-bold uppercase tracking-[0.1em]`}>
        {active >= 0 ? `Moment ${active + 1} of ${moments.length} · ${moments[active].title}` : "Full lap"}
      </div>
      <div className={`${CHIP} ${gapCls} flex items-baseline gap-2 px-2.5 py-1.5`}>
        <span className="text-xs font-bold tracking-[0.08em]" style={{ color: leader.color }}>
          {leader.code}
        </span>
        <span className="text-lg font-bold tabular-nums">+{Math.abs(s.gapSigned).toFixed(3)}</span>
      </div>
    </>
  );

  const goTo = (i: number) => {
    clock.seek(Math.max(0, moments[i].t_enter - 1.5));
    clock.play();
  };

  return (
    <div className="flex flex-col gap-5">
      <header className="flex flex-col gap-1.5">
        <h2 className="m-0 text-[clamp(24px,4vw,40px)] font-bold leading-[1.05] tracking-tight">
          How {winner.last_name} beat {loser.last_name} by {delta.toFixed(3)}s
        </h2>
        <p className="m-0 text-sm text-white/70">
          {sessionLabel} · {momentCount(moments.length)}
        </p>
        {cornerNote && <p className="m-0 text-xs text-white/50">{cornerNote}</p>}
      </header>

      <div className="flex flex-wrap gap-5">
        <section
          aria-label="Lap map"
          className="flex min-w-0 flex-[3_1_560px] flex-col self-start border-2 border-[var(--f1-red)] bg-[#0c0c0c] shadow-[4px_4px_0_var(--f1-red)]"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 pt-2.5 sm:hidden">
            {chips("", "")}
          </div>
          <TrackMap
            payload={payload}
            viewW={VIEW_W}
            viewH={VIEW_H}
            pad={PAD}
            fA={s.fA}
            fB={s.fB}
            tau={tau}
            viewBox={viewBox}
            trackWidth={18}
            carRadius={10}
            highlights={highlights}
            ariaLabel={`Track map of ${payload.circuit_name} that zooms into each key moment`}
          >
            <div className="hidden sm:block">
              {chips("absolute left-3 top-3 max-w-[55%]", "absolute right-3 top-3")}
            </div>
          </TrackMap>
          <GapStrip geo={stripGeo} a={a} b={b} fLead={s.fLead} gap={s.gapSigned} />
        </section>

        <div className="flex min-w-0 flex-[1_1_300px] flex-col gap-4">
          {showFinal ? (
            <FinalCard
              a={a}
              b={b}
              winner={winner}
              delta={delta}
              tallyA={mini.tallyA}
              tallyB={mini.tallyB}
              onRestart={clock.restart}
            />
          ) : (
            <InsightCard
              moment={ins >= 0 ? moments[ins] : null}
              index={ins}
              a={a}
              b={b}
              hasCornerMap={payload.corner_source !== "none"}
              paused={pausedAt >= 0}
              onContinue={clock.play}
              onReplay={() => goTo(ins)}
            />
          )}
          {moments.length > 0 ? (
            <MomentList
              moments={moments}
              current={showFinal ? -1 : ins}
              a={a}
              b={b}
              autoPause={autoPause}
              onAutoPause={setAutoPause}
              onGo={goTo}
            />
          ) : null}
        </div>
      </div>

      <TransportBar clock={clock} duration={duration} scrubEnd={scrubEnd} markers={markers} idPrefix="story" />
    </div>
  );
}
