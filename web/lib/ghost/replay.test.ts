import { describe, expect, it } from "vitest";
import {
  currentMiniSector,
  decidedMiniSectors,
  driverSectorTimes,
  fractionAtTime,
  nearestAt,
  pointAt,
  replayDuration,
  replayState,
  sectorCells,
  sectorMarkers,
  trailPoints,
  valueAt,
} from "./replay";
import { makePayload } from "./fixtures";

describe("fractionAtTime", () => {
  const p = makePayload();
  const t = p.driver_a.t;

  it("clamps at the ends", () => {
    expect(fractionAtTime(t, -1)).toBe(0);
    expect(fractionAtTime(t, 0)).toBe(0);
    expect(fractionAtTime(t, t[399])).toBe(1);
    expect(fractionAtTime(t, 1000)).toBe(1);
  });

  it("round-trips with t at every sample", () => {
    for (const i of [1, 17, 200, 398]) {
      expect(fractionAtTime(t, t[i])).toBeCloseTo(i / 399, 9);
    }
  });

  it("interpolates between samples", () => {
    const mid = (t[100] + t[101]) / 2;
    expect(fractionAtTime(t, mid)).toBeCloseTo(100.5 / 399, 9);
  });

  it("guards against a zero denominator (plateau in t)", () => {
    const flat = [0, 1, 1, 1, 2];
    expect(Number.isFinite(fractionAtTime(flat, 1))).toBe(true);
    expect(fractionAtTime(flat, 1.5)).toBeGreaterThan(0.5);
  });
});

describe("valueAt / nearestAt / pointAt", () => {
  const arr = [0, 10, 20, 30];
  it("interpolates and clamps f", () => {
    expect(valueAt(arr, 0)).toBe(0);
    expect(valueAt(arr, 1)).toBe(30);
    expect(valueAt(arr, -5)).toBe(0);
    expect(valueAt(arr, 5)).toBe(30);
    expect(valueAt(arr, 0.5)).toBeCloseTo(15, 9);
    expect(valueAt(arr, 1 / 6)).toBeCloseTo(5, 9);
  });
  it("nearestAt rounds to the closest sample", () => {
    expect(nearestAt(arr, 0.34)).toBe(10);
    expect(nearestAt(arr, 0.9)).toBe(30);
    expect(nearestAt(arr, 2)).toBe(30);
  });
  it("pointAt interpolates both axes", () => {
    expect(pointAt([0, 10], [0, 20], 0.5)).toEqual({ x: 5, y: 10 });
  });
});

describe("trailPoints", () => {
  const p = makePayload();
  const xs = p.track.x;
  const ys = p.track.y;
  const t = p.driver_a.t;

  it("returns 13 points oldest first", () => {
    const pts = trailPoints(xs, ys, t, 20);
    expect(pts).toHaveLength(13);
    // car moves forward along the ellipse: the newest point equals the car position
    const f = fractionAtTime(t, 20);
    expect(pts[12]).toEqual(pointAt(xs, ys, f));
    const fOld = fractionAtTime(t, 20 - 1.2);
    expect(pts[0]).toEqual(pointAt(xs, ys, fOld));
  });

  it("skips samples before the start of the lap", () => {
    expect(trailPoints(xs, ys, t, 0.35)).toHaveLength(4); // 0.35, 0.25, 0.15, 0.05
    expect(trailPoints(xs, ys, t, 0)).toHaveLength(1);
    expect(trailPoints(xs, ys, t, -1)).toHaveLength(0);
  });

  it("honours count and step", () => {
    expect(trailPoints(xs, ys, t, 20, 5, 0.5)).toHaveLength(5);
  });
});

describe("replayState", () => {
  const p = makePayload();

  it("A leads: fA >= fB, gap is |gap(fLead)|, gapM from lap length", () => {
    const s = replayState(p, 40);
    expect(s.aAhead).toBe(true);
    expect(s.leader).toBe("a");
    expect(s.fLead).toBe(s.fA);
    expect(s.fTrail).toBe(s.fB);
    expect(s.fA).toBeGreaterThan(s.fB);
    expect(s.gapSigned).toBeCloseTo(valueAt(p.gap, s.fA), 9);
    expect(s.gapS).toBeCloseTo(Math.abs(s.gapSigned), 9);
    expect(s.gapM).toBeCloseTo((s.fA - s.fB) * 5278, 6);
  });

  it("B leads when its fraction is larger", () => {
    const flipped = makePayload();
    flipped.driver_a.t = p.driver_b.t;
    flipped.driver_b.t = p.driver_a.t;
    flipped.gap = flipped.driver_b.t.map((tb, i) => tb - flipped.driver_a.t[i]);
    const s = replayState(flipped, 40);
    expect(s.aAhead).toBe(false);
    expect(s.leader).toBe("b");
    expect(s.fLead).toBe(s.fB);
    expect(s.gapSigned).toBeLessThan(0);
    expect(s.gapS).toBeGreaterThan(0);
  });

  it("equal fractions count as A ahead; gapM is null without a lap length", () => {
    const s = replayState({ ...p, lap_length_m: null }, 0);
    expect(s.aAhead).toBe(true);
    expect(s.gapM).toBeNull();
    expect(s.gapS).toBe(0);
  });
});

describe("driverSectorTimes / sectorCells", () => {
  const sf: [number, number] = [0.3, 0.7];

  it("prefers official sector times", () => {
    const p = makePayload();
    const d = { ...p.driver_a, sector_times: [20.1, 40.2, 19.7] as [number, number, number] };
    expect(driverSectorTimes(d, sf)).toEqual([20.1, 40.2, 19.7]);
  });

  it("derives sector times from t when official ones are missing", () => {
    const p = makePayload();
    const [s1, s2, s3] = driverSectorTimes(p.driver_a, sf);
    expect(s1).toBeCloseTo(24, 6);
    expect(s2).toBeCloseTo(32, 6);
    expect(s3).toBeCloseTo(24, 6);
    expect(s1 + s2 + s3).toBeCloseTo(80, 6);
  });

  it("marks passed sectors, best and delta", () => {
    const p = makePayload();
    const me = { ...p.driver_a, sector_times: [24, 32, 24] as [number, number, number] };
    const other = { ...p.driver_b, sector_times: [24.3, 31.9, 24.6] as [number, number, number] };

    // me past S1 only, other not yet: best (other hasn't passed), no delta
    let cells = sectorCells(me, other, 0.4, 0.2, sf);
    expect(cells[0]).toEqual({ passed: true, time: 24, best: true, delta: null });
    expect(cells[1]).toEqual({ passed: false, time: null, best: false, delta: null });

    // both past S1 and S2
    cells = sectorCells(me, other, 0.8, 0.75, sf);
    expect(cells[0].best).toBe(true);
    expect(cells[0].delta).toBeCloseTo(-0.3, 9);
    expect(cells[1].best).toBe(false); // 32 > 31.9
    expect(cells[1].delta).toBeCloseTo(0.1, 9);
    expect(cells[2].passed).toBe(false);

    // sector end uses fMe >= end - 1e-9
    expect(sectorCells(me, other, 0.3, 0, sf)[0].passed).toBe(true);
    expect(sectorCells(me, other, 1, 1, sf)[2].passed).toBe(true);
  });

  it("a tie is best for both", () => {
    const p = makePayload();
    const me = { ...p.driver_a, sector_times: [24, 32, 24] as [number, number, number] };
    const cells = sectorCells(me, me, 1, 1, sf);
    expect(cells.every((c) => c.best && c.delta === 0)).toBe(true);
  });
});

describe("decidedMiniSectors / currentMiniSector", () => {
  const p = makePayload();

  it("decides sectors whose end the trailing car has passed", () => {
    const r = decidedMiniSectors(p.mini_sectors, 0.2);
    // ends 0.04, 0.08, ... 0.20 -> first 5 (end <= 0.2 + 1e-6)
    expect(r.decided).toBe(5);
    expect(r.mask.filter(Boolean)).toHaveLength(5);
    expect(r.tallyA).toBe(4); // winner b for j % 5 === 4 -> index 4
    expect(r.tallyB).toBe(1);
  });

  it("is empty at the start and complete at the end", () => {
    expect(decidedMiniSectors(p.mini_sectors, 0).decided).toBe(0);
    const all = decidedMiniSectors(p.mini_sectors, 1);
    expect(all.decided).toBe(25);
    expect(all.tallyA + all.tallyB).toBe(25);
    expect(all.tallyB).toBe(5);
  });

  it("currentMiniSector caps at 24", () => {
    expect(currentMiniSector(0)).toBe(0);
    expect(currentMiniSector(0.5)).toBe(12);
    expect(currentMiniSector(0.999)).toBe(24);
    expect(currentMiniSector(1)).toBe(24);
  });
});

describe("replayDuration / sectorMarkers", () => {
  const p = makePayload();
  it("is the slower lap", () => {
    expect(replayDuration(p)).toBe(80.8);
  });
  it("places S2/S3 at A's time over the duration", () => {
    const [s2, s3] = sectorMarkers(p);
    expect(s2.label).toBe("S2");
    expect(s3.label).toBe("S3");
    expect(s2.pct).toBeCloseTo((24 / 80.8) * 100, 6);
    expect(s3.pct).toBeCloseTo((56 / 80.8) * 100, 6);
  });
});
