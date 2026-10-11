"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  initialClock,
  pause as pauseFn,
  play as playFn,
  restart as restartFn,
  seek as seekFn,
  setRate as setRateFn,
  tick,
  toggle as toggleFn,
  type ClockConfig,
  type ClockState,
} from "@/lib/ghost/clock";

/** Minimum gap between state updates (~30 fps). */
const FRAME_MS = 33;

export interface ReplayClock extends ClockState {
  play: () => void;
  pause: () => void;
  toggle: () => void;
  /** Scrub: clamps and pauses. */
  seek: (tau: number) => void;
  /** tau = 0 and play. */
  restart: () => void;
  setRate: (rate: number) => void;
}

export type ReplayClockOptions = ClockConfig & { autoPlay?: boolean };

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * requestAnimationFrame-driven replay clock over the pure reducer in
 * `lib/ghost/clock.ts`. State updates are throttled to one per 33 ms and the
 * loop only runs while playing; it is cancelled on pause/unmount, so
 * StrictMode's double mount leaves exactly one live loop.
 *
 * Auto-play starts after mount (not in the first render, to keep SSR and
 * hydration identical) and is off when the user prefers reduced motion.
 */
export function useReplayClock(options: ReplayClockOptions): ReplayClock {
  const { autoPlay, ...config } = options;
  const cfgRef = useRef<ClockConfig>(config);
  cfgRef.current = config;

  const [state, setState] = useState<ClockState>(() => initialClock());
  const stateRef = useRef(state);

  const commit = useCallback((next: ClockState) => {
    if (next === stateRef.current) return;
    stateRef.current = next;
    setState(next);
  }, []);

  // Auto-play once, after mount.
  const autoPlayWanted = autoPlay ?? true;
  useEffect(() => {
    if (autoPlayWanted && !prefersReducedMotion()) commit(playFn(stateRef.current));
    // Mount-only on purpose: later autoPlay changes must not restart playback.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const playing = state.playing;
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let prev: number | undefined;
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      if (prev === undefined) {
        prev = now;
        return;
      }
      const el = now - prev;
      if (el < FRAME_MS) return;
      prev = now;
      commit(tick(stateRef.current, el, cfgRef.current));
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [playing, commit]);

  const play = useCallback(() => commit(playFn(stateRef.current)), [commit]);
  const pause = useCallback(() => commit(pauseFn(stateRef.current)), [commit]);
  const toggle = useCallback(() => commit(toggleFn(stateRef.current, cfgRef.current)), [commit]);
  const seek = useCallback((tau: number) => commit(seekFn(stateRef.current, tau, cfgRef.current)), [commit]);
  const restart = useCallback(() => commit(restartFn(stateRef.current)), [commit]);
  const setRate = useCallback((rate: number) => commit(setRateFn(stateRef.current, rate)), [commit]);

  return useMemo(
    () => ({ ...state, play, pause, toggle, seek, restart, setRate }),
    [state, play, pause, toggle, seek, restart, setRate],
  );
}
