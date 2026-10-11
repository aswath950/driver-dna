import { describe, expect, it } from "vitest";
import {
  CHART,
  brakeRuns,
  chartX,
  gapRange,
  gapTickValue,
  gapY,
  gaugeArcPath,
  gaugeTicksPath,
  gaugeTrackPath,
  ledColor,
  ledLitCount,
  ledState,
  maxMargin,
  miniBarRect,
  miniSlotRect,
  polylinePoints,
  rectPath,
  speedY,
  throttleY,
} from "./cockpit";

describe("gauge", () => {
  it("full track matches the prototype's background arc", () => {
    expect(gaugeTrackPath()).toBe("M43.43 156.57 A80 80 0 1 1 156.57 156.57");
  });

  it("sets the large-arc flag only past 180 degrees (frac > 2/3)", () => {
    expect(gaugeArcPath(0.5)).toContain("A80 80 0 0 1");
    expect(gaugeArcPath(2 / 3 - 0.01)).toContain("A80 80 0 0 1");
    expect(gaugeArcPath(0.7)).toContain("A80 80 0 1 1");
  });

  it("clamps to a small stub and to the full sweep", () => {
    expect(gaugeArcPath(-1)).toBe(gaugeArcPath(0.004));
    expect(gaugeArcPath(0)).toBe(gaugeArcPath(0.004));
    expect(gaugeArcPath(5)).toBe(gaugeArcPath(1));
    expect(gaugeArcPath(NaN)).toBe(gaugeArcPath(0.004));
  });

  it("half sweep ends at the top of the dial", () => {
    // 135 + 135 = 270 deg -> (100, 20)
    expect(gaugeArcPath(0.5)).toMatch(/100\.00 20\.00$/);
  });

  it("draws 8 ticks (0..350 every 50)", () => {
    expect(gaugeTicksPath().match(/M/g)).toHaveLength(8);
  });
});

describe("rev LEDs", () => {
  it("lights none at the bottom of the window and all at the limiter", () => {
    expect(ledLitCount(12000 - 2600, 12000)).toBe(0);
    expect(ledLitCount(12000, 12000)).toBe(15);
  });

  it("rounds and clamps", () => {
    expect(ledLitCount(12000 - 1300, 12000)).toBe(8); // 7.5 -> 8
    expect(ledLitCount(5000, 12000)).toBe(0);
    expect(ledLitCount(20000, 12000)).toBe(15);
    expect(ledLitCount(NaN, 12000)).toBe(0);
  });

  it("colours 5 green, 5 red, 5 purple", () => {
    const colours = Array.from({ length: 15 }, (_, i) => ledColor(i));
    expect(colours.slice(0, 5)).toEqual(Array(5).fill("#2BD46B"));
    expect(colours.slice(5, 10)).toEqual(Array(5).fill("#E8002D"));
    expect(colours.slice(10)).toEqual(Array(5).fill("#8B5CF6"));
  });

  it("ledState marks the first `lit` LEDs on", () => {
    const leds = ledState(12000 - 1300, 12000);
    expect(leds.filter((l) => l.on)).toHaveLength(8);
    expect(leds.slice(0, 8).every((l) => l.on)).toBe(true);
    expect(leds[8].on).toBe(false);
  });
});

describe("chart scales", () => {
  it("maps fractions across the plot width and clamps", () => {
    expect(chartX(0)).toBe(CHART.x0);
    expect(chartX(1)).toBe(CHART.x1);
    expect(chartX(-1)).toBe(CHART.x0);
    expect(chartX(2)).toBe(CHART.x1);
    expect(chartX(0.5)).toBeCloseTo((CHART.x0 + CHART.x1) / 2);
  });

  it("clamps speed to 50..340", () => {
    expect(speedY(340)).toBe(CHART.spTop);
    expect(speedY(50)).toBe(CHART.spBot);
    expect(speedY(400)).toBe(CHART.spTop);
    expect(speedY(0)).toBe(CHART.spBot);
    expect(speedY(195)).toBeCloseTo((CHART.spTop + CHART.spBot) / 2);
  });

  it("maps throttle 0..100 with clamping", () => {
    expect(throttleY(100)).toBe(CHART.thTop);
    expect(throttleY(0)).toBe(CHART.thBot);
    expect(throttleY(150)).toBe(CHART.thTop);
    expect(throttleY(-5)).toBe(CHART.thBot);
  });

  it("builds a polyline with one point per sample", () => {
    const pts = polylinePoints([50, 340], speedY).split(" ");
    expect(pts).toEqual([`${CHART.x0.toFixed(1)},${CHART.spBot.toFixed(1)}`, `${CHART.x1.toFixed(1)},${CHART.spTop.toFixed(1)}`]);
  });
});

describe("gap lane", () => {
  it("rounds the max |gap| up to a tenth", () => {
    expect(gapRange([0, 0.31, -0.42])).toBeCloseTo(0.5);
    expect(gapRange([0.5, -0.5])).toBeCloseTo(0.5);
    expect(gapRange([0.951])).toBeCloseTo(1.0);
    expect(gapRange([0.96])).toBeCloseTo(1.0);
    expect(gapRange([1.01])).toBeCloseTo(1.1);
  });

  it("has a floor so an all-zero gap does not divide by zero", () => {
    expect(gapRange([0, 0])).toBeCloseTo(0.1);
    expect(gapRange([])).toBeCloseTo(0.1);
  });

  it("draws A ahead above zero, symmetric and clamped", () => {
    expect(gapY(0, 1)).toBe(CHART.gz);
    expect(gapY(1, 1)).toBe(CHART.gpTop);
    expect(gapY(-1, 1)).toBe(CHART.gpBot);
    expect(gapY(5, 1)).toBe(CHART.gpTop);
    expect(gapY(0.5, 1)).toBeLessThan(CHART.gz);
  });

  it("picks 0.5 or 1 for the tick label", () => {
    expect(gapTickValue(0.6)).toBe(0.5);
    expect(gapTickValue(1.1)).toBe(1);
  });
});

describe("brake runs", () => {
  it("returns no rectangles when never braking", () => {
    expect(brakeRuns([0, 0, 0], CHART.bandA)).toEqual([]);
  });

  it("merges consecutive samples and handles a run at the very end", () => {
    const arr = [0, 1, 1, 0, 0, 1, 1];
    const runs = brakeRuns(arr, CHART.bandA);
    expect(runs).toHaveLength(2);
    expect(runs[0].x).toBeCloseTo(chartX(1 / 6));
    expect(runs[0].w).toBeCloseTo(chartX(2 / 6) - chartX(1 / 6));
    expect(runs[1].x).toBeCloseTo(chartX(5 / 6));
    expect(runs[1].x + runs[1].w).toBeCloseTo(CHART.x1);
    expect(runs[0].y).toBe(CHART.bandA[0]);
    expect(runs[0].h).toBe(CHART.bandA[1] - CHART.bandA[0]);
  });

  it("gives a single-sample run a minimum width of 2", () => {
    const runs = brakeRuns([0, 1, 0, 0], CHART.bandB);
    expect(runs).toHaveLength(1);
    expect(runs[0].w).toBe(2);
  });

  it("serialises rectangles to a path", () => {
    expect(rectPath({ x: 1, y: 2, w: 3, h: 4 })).toBe("M1.0 2.0h3.0v4.0h-3.0z");
  });
});

describe("mini-sector bars", () => {
  it("slots tile the plot width", () => {
    const first = miniSlotRect(0);
    const last = miniSlotRect(24);
    expect(first.x).toBeCloseTo(CHART.x0 + 2);
    expect(last.x + last.w).toBeCloseTo(CHART.x1 - 2);
  });

  it("A wins grow up from the midline, B wins grow down", () => {
    const a = miniBarRect(3, "a", 0.05, 0.1);
    const b = miniBarRect(3, "b", 0.05, 0.1);
    expect(a.y + a.h).toBeCloseTo(CHART.mid);
    expect(b.y).toBe(CHART.mid);
    expect(a.h).toBeCloseTo(b.h);
    expect(a.x).toBe(b.x);
  });

  it("scales height with margin / max and floors at 3", () => {
    const half = (CHART.msBot - CHART.msTop) / 2 - 3;
    expect(miniBarRect(0, "a", 0.1, 0.1).h).toBeCloseTo(half);
    expect(miniBarRect(0, "a", 0.05, 0.1).h).toBeCloseTo(half / 2);
    expect(miniBarRect(0, "a", 0.0001, 0.1).h).toBe(3);
    expect(miniBarRect(0, "a", 0, 0).h).toBe(3);
  });

  it("maxMargin never returns zero", () => {
    expect(maxMargin([{ margin: 0.2 }, { margin: 0.05 }])).toBe(0.2);
    expect(maxMargin([{ margin: 0 }])).toBe(1);
    expect(maxMargin([])).toBe(1);
  });
});
