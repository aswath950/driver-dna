import { describe, expect, it } from "vitest";
import {
  initialClock,
  pause,
  play,
  restart,
  seek,
  setRate,
  tick,
  toggle,
  type ClockConfig,
  type ClockState,
} from "./clock";

const loopCfg: ClockConfig = { duration: 10, loop: true };
const flatCfg: ClockConfig = { duration: 10, loop: false };
const playing = (tau: number, rate = 1): ClockState => ({ tau, playing: true, rate, stoppedAt: -1 });

describe("tick", () => {
  it("does nothing while paused", () => {
    const s = initialClock();
    expect(tick(s, 50, loopCfg)).toBe(s);
  });

  it("advances by dt * rate", () => {
    expect(tick(playing(1), 50, loopCfg).tau).toBeCloseTo(1.05, 9);
    expect(tick(playing(1, 2), 50, loopCfg).tau).toBeCloseTo(1.1, 9);
    expect(tick(playing(1, 0.5), 50, loopCfg).tau).toBeCloseTo(1.025, 9);
  });

  it("clamps dt to 100 ms", () => {
    expect(tick(playing(1), 5000, loopCfg).tau).toBeCloseTo(1.1, 9);
    expect(tick(playing(1), -40, loopCfg).tau).toBe(1);
  });

  it("loop mode holds past the end then wraps to 0", () => {
    const hold = tick(playing(11.9), 100, loopCfg); // 12.0 <= 10 + 2.5
    expect(hold.tau).toBeCloseTo(12.0, 9);
    expect(hold.playing).toBe(true);
    const wrapped = tick(playing(12.45), 100, loopCfg); // 12.55 > 12.5
    expect(wrapped.tau).toBe(0);
    expect(wrapped.playing).toBe(true);
  });

  it("loop mode honours a custom hold", () => {
    const cfg = { ...loopCfg, holdS: 1 };
    expect(tick(playing(10.95), 100, cfg).tau).toBe(0);
    expect(tick(playing(10.8), 100, cfg).tau).toBeCloseTo(10.9, 9);
  });

  it("non-loop mode clamps at the duration and pauses", () => {
    const s = tick(playing(9.95), 100, flatCfg);
    expect(s.tau).toBe(10);
    expect(s.playing).toBe(false);
    expect(s.stoppedAt).toBe(-1);
  });

  it("non-loop mode clamps at stopAt when given", () => {
    const cfg = { ...flatCfg, stopAt: 11 };
    expect(tick(playing(10.5), 100, cfg).tau).toBeCloseTo(10.6, 9);
    const end = tick(playing(10.95), 100, cfg);
    expect(end.tau).toBe(11);
    expect(end.playing).toBe(false);
  });

  it("pauses on a stop when it falls in prev < s <= next", () => {
    const cfg = { ...flatCfg, stops: [3, 6] };
    const s = tick(playing(2.95), 100, cfg);
    expect(s).toEqual({ tau: 3, playing: false, rate: 1, stoppedAt: 0 });
    // landing exactly on the stop counts
    expect(tick(playing(2.9), 100, cfg).stoppedAt).toBe(0);
  });

  it("does not re-trigger the stop it is resumed from", () => {
    const cfg = { ...flatCfg, stops: [3] };
    const paused = tick(playing(2.95), 100, cfg);
    const resumed = tick(play(paused), 50, cfg);
    expect(resumed.playing).toBe(true);
    expect(resumed.tau).toBeCloseTo(3.05, 9);
    expect(resumed.stoppedAt).toBe(-1);
  });

  it("picks the earliest stop when several are crossed in one tick", () => {
    const cfg = { ...flatCfg, stops: [5.05, 5.02] };
    expect(tick(playing(5), 100, cfg)).toMatchObject({ tau: 5.02, stoppedAt: 1 });
  });

  it("a stop beats the end clamp", () => {
    const cfg = { ...flatCfg, stops: [10] };
    expect(tick(playing(9.95), 100, cfg)).toMatchObject({ tau: 10, playing: false, stoppedAt: 0 });
  });
});

describe("user actions", () => {
  it("play / pause / setRate", () => {
    expect(play(initialClock()).playing).toBe(true);
    expect(pause(playing(2)).playing).toBe(false);
    expect(setRate(initialClock(), 2).rate).toBe(2);
    expect(play({ ...initialClock(), stoppedAt: 2 }).stoppedAt).toBe(-1);
  });

  it("restart goes to 0 and plays", () => {
    expect(restart({ tau: 7, playing: false, rate: 2, stoppedAt: 1 })).toEqual({
      tau: 0,
      playing: true,
      rate: 2,
      stoppedAt: -1,
    });
  });

  it("seek clamps and pauses", () => {
    expect(seek(playing(3), 5, flatCfg)).toMatchObject({ tau: 5, playing: false });
    expect(seek(playing(3), -2, flatCfg).tau).toBe(0);
    expect(seek(playing(3), 99, flatCfg).tau).toBe(10);
    expect(seek(playing(3), 99, { ...flatCfg, stopAt: 11 }).tau).toBe(11);
    expect(seek(playing(3), 99, loopCfg).tau).toBe(10);
    expect(seek(playing(3), NaN, flatCfg).tau).toBe(0);
  });

  it("toggle flips play/pause", () => {
    expect(toggle(playing(2), loopCfg).playing).toBe(false);
    expect(toggle({ ...initialClock(), tau: 2 }, loopCfg)).toMatchObject({ tau: 2, playing: true });
  });

  it("toggle at the end of a non-loop clock restarts from 0", () => {
    const end: ClockState = { tau: 10, playing: false, rate: 1, stoppedAt: -1 };
    expect(toggle(end, flatCfg)).toMatchObject({ tau: 0, playing: true });
    const stopEnd = { ...flatCfg, stopAt: 11 };
    expect(toggle({ ...end, tau: 10 }, stopEnd)).toMatchObject({ tau: 10, playing: true });
    expect(toggle({ ...end, tau: 11 }, stopEnd)).toMatchObject({ tau: 0, playing: true });
  });

  it("toggle at the end of a loop clock just plays", () => {
    const end: ClockState = { tau: 10, playing: false, rate: 1, stoppedAt: -1 };
    expect(toggle(end, loopCfg)).toMatchObject({ tau: 10, playing: true });
  });
});
