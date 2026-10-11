import { describe, expect, it } from "vitest";
import { makePayload } from "../fixtures";
import { buildCardModel, frameState, CARD_H, CARD_W } from "./cardModel";

const payload = makePayload();
const model = buildCardModel(payload, "Australian GP 2026 · Qualifying", "driverdna.test");

describe("buildCardModel", () => {
  it("is 1080 x 1920 with projected points inside the map box", () => {
    expect(model.w).toBe(CARD_W);
    expect(model.h).toBe(CARD_H);
    expect(model.xs).toHaveLength(1000);
    const { box } = model;
    for (let i = 0; i < model.xs.length; i += 50) {
      expect(model.xs[i]).toBeGreaterThanOrEqual(box.x);
      expect(model.xs[i]).toBeLessThanOrEqual(box.x + box.w);
      expect(model.ys[i]).toBeGreaterThanOrEqual(box.y);
      expect(model.ys[i]).toBeLessThanOrEqual(box.y + box.h);
    }
  });
  it("builds subtitle, footer and one segment per mini-sector in the winner colour", () => {
    expect(model.subtitle).toBe("Australian GP 2026 · Qualifying · fastest laps");
    expect(model.host).toBe("driverdna.test");
    expect(model.footerRight).toBe("Build your own ghost lap");
    expect(model.segments).toHaveLength(25);
    expect(model.segments[0].color).toBe(payload.driver_a.color);
    expect(model.segments[4].color).toBe(payload.driver_b.color);
  });
});

describe("frameState", () => {
  it("shows the leader line with metres mid-lap", () => {
    const f = frameState(model, payload, 40);
    expect(f.finished).toBe(false);
    expect(f.leadLine).toBe("Aaa ahead");
    expect(f.leadColor).toBe(payload.driver_a.color);
    expect(f.meters).toMatch(/^\d+ m on track$/);
    expect(f.gapText.startsWith("+")).toBe(true);
    expect(f.delta).toBe("—");
    expect(f.progress).toBeCloseTo(40 / 80.8, 6);
  });
  it("hides the metres when lap length is null", () => {
    const p = makePayload({ lap_length_m: null });
    const m = buildCardModel(p, "x", "h");
    expect(frameState(m, p, 40).meters).toBe("");
  });
  it("clamps speed bar widths to 0..100 on the 0-350 scale", () => {
    const p = makePayload();
    p.driver_a.speed = p.driver_a.speed.map(() => 700);
    p.driver_b.speed = p.driver_b.speed.map(() => 175);
    const m = buildCardModel(p, "x", "h");
    const f = frameState(m, p, 30);
    expect(f.speeds[0].widthPct).toBe(100);
    expect(f.speeds[1].widthPct).toBeCloseTo(50, 6);
    expect(f.speeds[1].kmh).toBe(175);
  });
  it("final frame: all decided, A faster gives a negative delta", () => {
    const f = frameState(model, payload, model.duration);
    expect(f.finished).toBe(true);
    expect(f.decided.every(Boolean)).toBe(true);
    expect(f.delta).toBe("−0.800");
    expect(f.leadLine).toBe("Aaa faster");
    expect(f.meters).toBe("Final");
    expect(f.times.every((t) => t.done)).toBe(true);
  });
  it("positive delta when B is faster", () => {
    const p = makePayload();
    const [a, b] = [p.driver_a, p.driver_b];
    p.driver_a = { ...b, color: a.color, code: a.code, last_name: a.last_name };
    p.driver_b = { ...a, color: b.color, code: b.code, last_name: b.last_name };
    p.gap = p.driver_a.t.map((ta, i) => p.driver_b.t[i] - ta);
    const m = buildCardModel(p, "x", "h");
    expect(frameState(m, p, m.duration).delta).toBe("+0.800");
  });
  it("decides mini-sectors progressively", () => {
    const f = frameState(model, payload, 0);
    expect(f.decided.every((d) => !d)).toBe(true);
    const mid = frameState(model, payload, 40);
    expect(mid.decided.some(Boolean)).toBe(true);
    expect(mid.decided.every(Boolean)).toBe(false);
  });
});
