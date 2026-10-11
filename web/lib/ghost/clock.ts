/**
 * Pure replay-clock reducer. `useReplayClock` drives `tick` from
 * requestAnimationFrame; everything else is a user action. No React/DOM here
 * so every transition is unit-testable.
 */

export interface ClockState {
  tau: number;
  playing: boolean;
  rate: number;
  /** Index into `cfg.stops` the clock auto-paused on, or -1. */
  stoppedAt: number;
}

export interface ClockConfig {
  /** Replay length in seconds. */
  duration: number;
  /** Loop mode wraps to 0 after `duration + holdS`; otherwise stop at `stopAt`. */
  loop: boolean;
  /** Pause at the end before wrapping, loop mode only (default 2.5 s). */
  holdS?: number;
  /** Non-loop end time (default `duration`). */
  stopAt?: number;
  /** Times that auto-pause playback when crossed (`prev < s <= next`). */
  stops?: readonly number[];
}

export const DEFAULT_HOLD_S = 2.5;
export const MAX_DT_MS = 100;

export function initialClock(playing = false, rate = 1): ClockState {
  return { tau: 0, playing, rate, stoppedAt: -1 };
}

function endOf(cfg: ClockConfig): number {
  return cfg.loop ? cfg.duration + (cfg.holdS ?? DEFAULT_HOLD_S) : (cfg.stopAt ?? cfg.duration);
}

export function tick(state: ClockState, dtMs: number, cfg: ClockConfig): ClockState {
  if (!state.playing) return state;
  const dt = Math.min(Math.max(dtMs, 0), MAX_DT_MS);
  const prev = state.tau;
  const next = prev + (dt / 1000) * state.rate;

  const stops = cfg.stops ?? [];
  let hit = -1;
  for (let i = 0; i < stops.length; i++) {
    const s = stops[i];
    if (prev < s && s <= next && (hit < 0 || s < stops[hit])) hit = i;
  }
  if (hit >= 0) return { ...state, tau: stops[hit], playing: false, stoppedAt: hit };

  if (cfg.loop) {
    if (next > endOf(cfg)) return { ...state, tau: 0, stoppedAt: -1 };
  } else {
    const stopAt = cfg.stopAt ?? cfg.duration;
    if (next >= stopAt) return { ...state, tau: stopAt, playing: false, stoppedAt: -1 };
  }
  return { ...state, tau: next, stoppedAt: -1 };
}

export function play(state: ClockState): ClockState {
  return { ...state, playing: true, stoppedAt: -1 };
}

export function pause(state: ClockState): ClockState {
  return { ...state, playing: false };
}

export function restart(state: ClockState): ClockState {
  return { ...state, tau: 0, playing: true, stoppedAt: -1 };
}

/** Pause if playing; otherwise play, restarting from 0 when a non-loop clock sits at its end. */
export function toggle(state: ClockState, cfg: ClockConfig): ClockState {
  if (state.playing) return pause(state);
  if (!cfg.loop && state.tau >= (cfg.stopAt ?? cfg.duration) - 1e-9) return restart(state);
  return play(state);
}

/** Scrub: clamp into [0, end] and pause. */
export function seek(state: ClockState, tau: number, cfg: ClockConfig): ClockState {
  const end = cfg.loop ? cfg.duration : (cfg.stopAt ?? cfg.duration);
  const clamped = Math.max(0, Math.min(end, Number.isFinite(tau) ? tau : 0));
  return { ...state, tau: clamped, playing: false, stoppedAt: -1 };
}

export function setRate(state: ClockState, rate: number): ClockState {
  return { ...state, rate };
}
