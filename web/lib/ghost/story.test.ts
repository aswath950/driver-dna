import { describe, expect, it } from "vitest";
import {
  activeMomentIndex,
  cornerSourceNote,
  gapStripGeometry,
  gapText,
  insightIndex,
  momentCount,
  momentLabel,
  momentMarkers,
  momentWeight,
  noMomentsText,
  stripDot,
  winnerLoser,
} from "./story";

const M = { t_enter: 10, t_exit: 14 };
const A = { code: "RUS", color: "#00D7B6" };
const B = { code: "NOR", color: "#F47600" };

describe("momentWeight", () => {
  it("is 0 outside the ramps and at the edges", () => {
    expect(momentWeight(M, 0)).toBe(0);
    expect(momentWeight(M, 10 - 1.2)).toBe(0);
    expect(momentWeight(M, 14.8)).toBe(0);
    expect(momentWeight(M, 30)).toBe(0);
  });
  it("is 1 on the plateau", () => {
    expect(momentWeight(M, 10)).toBe(1);
    expect(momentWeight(M, 12)).toBe(1);
    expect(momentWeight(M, 14)).toBe(1);
  });
  it("ramps in monotonically with smoothstep midpoint 0.5", () => {
    expect(momentWeight(M, 10 - 0.6)).toBeCloseTo(0.5, 6);
    expect(momentWeight(M, 9.5)).toBeGreaterThan(momentWeight(M, 9.0));
  });
  it("ramps out over 0.8 s", () => {
    expect(momentWeight(M, 14.4)).toBeCloseTo(0.5, 6);
    expect(momentWeight(M, 14.2)).toBeGreaterThan(momentWeight(M, 14.6));
  });
});

describe("activeMomentIndex", () => {
  it("picks the largest weight above 0.05", () => {
    expect(activeMomentIndex([0.2, 0.7, 0.1])).toBe(1);
  });
  it("is -1 when nothing is above the threshold", () => {
    expect(activeMomentIndex([0, 0.05, 0.01])).toBe(-1);
    expect(activeMomentIndex([])).toBe(-1);
  });
});

describe("insightIndex", () => {
  const ms = [{ t_enter: 5 }, { t_enter: 20 }, { t_enter: 40 }];
  it("prefers the paused moment", () => {
    expect(insightIndex(ms, 21, 0, 1)).toBe(0);
  });
  it("then the active moment", () => {
    expect(insightIndex(ms, 21, -1, 1)).toBe(1);
  });
  it("then the last moment whose t_enter has passed", () => {
    expect(insightIndex(ms, 30, -1, -1)).toBe(1);
    expect(insightIndex(ms, 50, -1, -1)).toBe(2);
  });
  it("falls back to the first before any has started", () => {
    expect(insightIndex(ms, 1, -1, -1)).toBe(0);
  });
  it("is -1 with no moments", () => {
    expect(insightIndex([], 3, -1, -1)).toBe(-1);
  });
});

describe("gapText", () => {
  it("names the leader", () => {
    expect(gapText(0.0824, A, B)).toBe("RUS +0.082");
    expect(gapText(-0.04, A, B)).toBe("NOR +0.040");
  });
  it("is level within 0.0005", () => {
    expect(gapText(0, A, B)).toBe("level");
    expect(gapText(0.0004, A, B)).toBe("level");
    expect(gapText(-0.0004, A, B)).toBe("level");
    expect(gapText(0.0006, A, B)).toBe("RUS +0.001");
  });
});

describe("winnerLoser", () => {
  it("picks the faster driver and the delta", () => {
    const r = winnerLoser({ lap_time: 78.518 }, { lap_time: 79.475 });
    expect(r.winnerKey).toBe("a");
    expect(r.delta).toBeCloseTo(0.957, 6);
    const s = winnerLoser({ lap_time: 80 }, { lap_time: 79.5 });
    expect(s.winnerKey).toBe("b");
    expect(s.winner.lap_time).toBe(79.5);
  });
  it("gives ties to A", () => {
    expect(winnerLoser({ lap_time: 80 }, { lap_time: 80 }).winnerKey).toBe("a");
  });
});

describe("gapStripGeometry", () => {
  const gap = [0, 0.5, 1, 0.5, -0.5];
  const geo = gapStripGeometry(gap, [{ gainer: "a", start_fraction: 0.5, end_fraction: 0.25 }], 1000, 100);
  it("puts zero at mid height and A ahead above", () => {
    expect(geo.zeroY).toBe(50);
    expect(geo.yAt(0)).toBe(50);
    expect(geo.yAt(0.5)).toBeLessThan(50);
    expect(geo.yAt(-0.5)).toBeGreaterThan(50);
  });
  it("keeps the largest gap inside the box", () => {
    expect(geo.yAt(1)).toBeGreaterThan(0);
  });
  it("spans the width in the line and orders zone edges", () => {
    const pts = geo.line.split(" ");
    expect(pts).toHaveLength(5);
    expect(pts[0].startsWith("0.0,")).toBe(true);
    expect(pts[4].startsWith("1000.0,")).toBe(true);
    expect(geo.zones[0]).toMatchObject({ x0: 250, x1: 500, num: "1", centerPct: 37.5 });
  });
  it("has a non-degenerate range for a flat gap", () => {
    expect(gapStripGeometry([0, 0, 0], []).range).toBeGreaterThan(0);
  });
  it("places the dot", () => {
    const d = stripDot(geo, 0.5, 0);
    expect(d.xPct).toBe(50);
    expect(d.yPct).toBe(50);
  });
});

describe("momentMarkers", () => {
  it("positions by t_enter over the scrub end in the gainer colour", () => {
    const mk = momentMarkers(
      [
        { gainer: "a", t_enter: 0 },
        { gainer: "b", t_enter: 40 },
      ] as never,
      80,
      A,
      B,
    );
    expect(mk).toEqual([
      { pct: 0, label: "1", color: A.color },
      { pct: 50, label: "2", color: B.color },
    ]);
  });
});

describe("labels", () => {
  it("formats", () => {
    expect(momentLabel(0)).toBe("Moment 01");
    expect(momentCount(1)).toBe("1 key moment");
    expect(momentCount(4)).toBe("4 key moments");
    expect(momentCount(0)).toBe("0 key moments");
  });

  it("explains an empty Story differently without a corner map", () => {
    expect(noMomentsText(true)).toBe("No decisive moments — these laps are within a few hundredths of a second everywhere");
    expect(noMomentsText(false)).toBe("No key moments — they're measured corner by corner, and this circuit has no corner map yet");
  });
});

describe("cornerSourceNote", () => {
  it("only notes speed-detected corners", () => {
    expect(cornerSourceNote("detected")).toBe("Corners detected from speed: no official corner map for this circuit yet");
    expect(cornerSourceNote("official")).toBeNull();
    expect(cornerSourceNote("none")).toBeNull();
  });
});
