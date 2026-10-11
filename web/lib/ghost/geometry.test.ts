import { describe, expect, it } from "vitest";
import {
  applyFit,
  applyFitVec,
  blendBox,
  fitTrack,
  pathFromPoints,
  placeTags,
  projectTrack,
  rectsOverlap,
  smoothstep,
  subPath,
  tagPlacement,
  tagRect,
  zoomBox,
} from "./geometry";
import { makePayload } from "./fixtures";

const track = makePayload().track; // 1000 x 500

describe("fitTrack", () => {
  it("centres the track inside the padded box without rotation", () => {
    const fit = fitTrack(track, 1200, 620, 46);
    expect(fit.rotated).toBe(false);
    // width-limited: (1200 - 92) / 1000 = 1.108 ; height: (620 - 92) / 500 = 1.056 -> height wins
    expect(fit.scale).toBeCloseTo(1.056, 6);
    const proj = projectTrack(track, fit);
    for (let i = 0; i < proj.x.length; i++) {
      expect(proj.x[i]).toBeGreaterThanOrEqual(46 - 1e-6);
      expect(proj.x[i]).toBeLessThanOrEqual(1200 - 46 + 1e-6);
      expect(proj.y[i]).toBeGreaterThanOrEqual(46 - 1e-6);
      expect(proj.y[i]).toBeLessThanOrEqual(620 - 46 + 1e-6);
    }
    // bbox centre sits at the box centre
    const cx = applyFit(fit, track, track.width / 2, track.height / 2);
    expect(cx.x).toBeCloseTo(600, 6);
    expect(cx.y).toBeCloseTo(310, 6);
  });

  it("never rotates unless allowed", () => {
    expect(fitTrack(track, 300, 600, 20).rotated).toBe(false);
  });

  it("rotates 90 degrees clockwise in a portrait box when that gives a larger scale", () => {
    const fit = fitTrack(track, 300, 600, 20, { allowRotate: true });
    expect(fit.rotated).toBe(true);
    expect(fit.scale).toBeCloseTo(0.52, 6); // 260 / 500 (vs 0.26 unrotated)
    const proj = projectTrack(track, fit);
    for (let i = 0; i < proj.x.length; i++) {
      expect(proj.x[i]).toBeGreaterThanOrEqual(20 - 1e-6);
      expect(proj.x[i]).toBeLessThanOrEqual(280 + 1e-6);
      expect(proj.y[i]).toBeGreaterThanOrEqual(20 - 1e-6);
      expect(proj.y[i]).toBeLessThanOrEqual(580 + 1e-6);
    }
    // top-left of the track goes to the top-right of the rotated bbox
    const p = applyFit(fit, track, 0, 0);
    expect(p.x).toBeCloseTo(fit.tx + track.height * fit.scale, 6);
    expect(p.y).toBeCloseTo(fit.ty, 6);
  });

  it("keeps the plain orientation when rotation does not help", () => {
    expect(fitTrack(track, 1200, 600, 20, { allowRotate: true }).rotated).toBe(false);
  });
});

describe("applyFitVec", () => {
  it("passes through without rotation and rotates 90 degrees clockwise with it", () => {
    const plain = fitTrack(track, 1200, 620, 46);
    expect(applyFitVec(plain, 1, 0)).toEqual({ x: 1, y: 0 });
    const rot = fitTrack(track, 300, 600, 20, { allowRotate: true });
    expect(applyFitVec(rot, 1, 0)).toEqual({ x: -0, y: 1 }); // east -> south (y down)
    expect(applyFitVec(rot, 0, 1)).toEqual({ x: -1, y: 0 }); // south -> west
  });
});

describe("path helpers", () => {
  it("pathFromPoints builds open and closed paths", () => {
    expect(pathFromPoints([0, 10], [0, 5])).toBe("M0.0 0.0L10.0 5.0");
    expect(pathFromPoints([0, 10], [0, 5], true)).toBe("M0.0 0.0L10.0 5.0Z");
    expect(pathFromPoints([], [])).toBe("");
  });

  it("subPath takes indices round(f * (n - 1))", () => {
    const xs = [0, 1, 2, 3, 4];
    const ys = [0, 0, 0, 0, 0];
    expect(subPath(xs, ys, 0.25, 0.75)).toBe("M1.0 0.0L2.0 0.0L3.0 0.0");
    expect(subPath(xs, ys, 0, 1)).toBe("M0.0 0.0L1.0 0.0L2.0 0.0L3.0 0.0L4.0 0.0");
    expect(subPath(xs, ys, 0.5, 0.5)).toBe("M2.0 0.0");
    expect(subPath(xs, ys, 0.8, 0.2)).toBe("");
  });
});

describe("zoomBox", () => {
  // a straight horizontal run in a 960 x 480 view
  const xs = Array.from({ length: 101 }, (_, i) => 100 + i * 4); // 100..500
  const ys = Array.from({ length: 101 }, () => 200);

  it("matches the view aspect and contains the sub-path plus margin", () => {
    const b = zoomBox(xs, ys, 0.25, 0.75, 960, 480, 50);
    expect(b.w / b.h).toBeCloseTo(2, 9);
    // sub-path spans x 200..400 -> w = 300 with margin; aspect widens height to 150
    expect(b.w).toBeCloseTo(300, 6);
    expect(b.h).toBeCloseTo(150, 6);
    expect(b.x).toBeCloseTo(150, 6);
    expect(b.y).toBeCloseTo(200 - 75, 6);
  });

  it("widens a tall sub-path to the view aspect", () => {
    const vy = Array.from({ length: 101 }, (_, i) => 50 + i * 3); // 50..350
    const vx = Array.from({ length: 101 }, () => 480);
    const b = zoomBox(vx, vy, 0, 1, 960, 480, 20);
    expect(b.h).toBeCloseTo(340, 6);
    expect(b.w).toBeCloseTo(680, 6);
    expect(b.w / b.h).toBeCloseTo(2, 9);
  });

  it("clamps inside the view", () => {
    const near = zoomBox([10, 20], [10, 20], 0, 1, 960, 480, 5);
    expect(near.x).toBe(0);
    expect(near.y).toBeCloseTo(5, 9); // centred on 15 with h = 20 -> y = 5 (inside)
    const far = zoomBox([950, 960], [470, 480], 0, 1, 960, 480, 10);
    expect(far.x + far.w).toBeCloseTo(960, 6);
    expect(far.y + far.h).toBeCloseTo(480, 6);
  });

  it("caps at the view size", () => {
    const b = zoomBox(xs, ys, 0, 1, 960, 480, 2000);
    expect(b).toEqual({ x: 0, y: 0, w: 960, h: 480 });
  });
});

describe("blendBox / smoothstep", () => {
  const base = { x: 0, y: 0, w: 960, h: 480 };
  const b1 = { x: 100, y: 50, w: 480, h: 240 };
  const b2 = { x: 300, y: 150, w: 240, h: 120 };

  it("returns the base when no weight is active", () => {
    expect(blendBox(base, [b1, b2], [0, 0])).toEqual(base);
  });
  it("reaches the box at weight 1 and interpolates below 1", () => {
    expect(blendBox(base, [b1, b2], [1, 0])).toEqual(b1);
    const half = blendBox(base, [b1], [0.5]);
    expect(half).toEqual({ x: 50, y: 25, w: 720, h: 360 });
  });
  it("normalises by the weight sum above 1", () => {
    const mixed = blendBox(base, [b1, b2], [1, 1]);
    expect(mixed.x).toBeCloseTo((100 + 300) / 2, 9);
    expect(mixed.w).toBeCloseTo((480 + 240) / 2, 9);
  });

  it("smoothstep eases and clamps", () => {
    expect(smoothstep(0)).toBe(0);
    expect(smoothstep(1)).toBe(1);
    expect(smoothstep(0.5)).toBe(0.5);
    expect(smoothstep(0.25)).toBeCloseTo(0.15625, 9);
    expect(smoothstep(-1)).toBe(0);
    expect(smoothstep(2)).toBe(1);
  });
});

describe("tagPlacement", () => {
  it("defaults to up-right and down-left for close cars", () => {
    expect(tagPlacement(50, 50, false).side).toEqual({ h: "right", v: "up" });
    expect(tagPlacement(50, 50, true).side).toEqual({ h: "left", v: "down" });
  });
  it("flips left near the right edge and right near the left edge", () => {
    expect(tagPlacement(95, 50, false).side.h).toBe("left");
    expect(tagPlacement(5, 50, true).side.h).toBe("right");
  });
  it("flips down near the top and up near the bottom", () => {
    expect(tagPlacement(50, 5, false).side.v).toBe("down");
    expect(tagPlacement(50, 95, true).side.v).toBe("up");
  });
  it("returns the matching transform", () => {
    expect(tagPlacement(50, 50, false).transform).toBe("translate(22%, -150%)");
    expect(tagPlacement(50, 50, true).transform).toBe("translate(-120%, 40%)");
    expect(tagPlacement(99, 1, false).transform).toBe("translate(-120%, 40%)");
  });
});

describe("placeTags", () => {
  const W = 339;
  const H = 170;
  const shifted = (p: { x: number; y: number }, side: ReturnType<typeof placeTags>["a"], dy: number) => {
    const r = tagRect(p, side);
    return { ...r, y0: r.y0 + dy, y1: r.y1 + dy };
  };
  const overlaps = (r: ReturnType<typeof placeTags>, a: { x: number; y: number }, b: { x: number; y: number }) =>
    rectsOverlap(shifted(a, r.a, r.dyA), shifted(b, r.b, r.dyB));
  const clipped = (p: { x: number; y: number }, side: ReturnType<typeof placeTags>["a"], dy = 0) => {
    const r = shifted(p, side, dy);
    return r.x0 < 0 || r.y0 < 0 || r.x1 > W || r.y1 > H;
  };

  it("keeps both defaults when far apart", () => {
    const r = placeTags(W, H, { x: 100, y: 100 }, { x: 200, y: 100 }, true);
    expect(r.a).toEqual({ h: "right", v: "up" });
    expect(r.b).toEqual({ h: "right", v: "up" });
  });
  it("separates close cars (leader up-right, trailing down-left)", () => {
    const a = { x: 225, y: 90 };
    const b = { x: 249, y: 97 };
    const r = placeTags(W, H, a, b, false);
    expect(r.b).toEqual({ h: "right", v: "up" });
    expect(r.a).toEqual({ h: "left", v: "down" });
    expect(overlaps(r, a, b)).toBe(false);
  });
  it("separates close cars near the right edge without clipping", () => {
    const a = { x: 310, y: 90 };
    const b = { x: 326, y: 95 };
    const r = placeTags(W, H, a, b, true);
    expect(overlaps(r, a, b)).toBe(false);
    expect(clipped(a, r.a)).toBe(false);
    expect(clipped(b, r.b)).toBe(false);
  });
  it("separates close cars in the top-right corner without clipping", () => {
    const a = { x: 315, y: 12 };
    const b = { x: 328, y: 18 };
    for (const lead of [true, false]) {
      const r = placeTags(W, H, a, b, lead);
      expect(overlaps(r, a, b)).toBe(false);
      expect(clipped(a, r.a, r.dyA)).toBe(false);
      expect(clipped(b, r.b, r.dyB)).toBe(false);
    }
  });
});

describe("placeTags edge flips", () => {
  it("flips a lone tag down when an up tag would leave the top of a short box", () => {
    // 36 px is needed above the car for an up tag; 32 px is not enough.
    const r = placeTags(339, 170, { x: 100, y: 32 }, { x: 250, y: 120 }, true);
    expect(r.a).toEqual({ h: "right", v: "down" });
    expect(r.b).toEqual({ h: "right", v: "up" });
  });
  it("flips a lone tag left when it would leave the right edge", () => {
    const r = placeTags(339, 170, { x: 300, y: 100 }, { x: 60, y: 100 }, true);
    expect(r.a.h).toBe("left");
    expect(r.b.h).toBe("right");
  });
});

describe("rectsOverlap", () => {
  const r = { x0: 0, y0: 0, x1: 10, y1: 10 };
  it("treats touching rects as clear unless a gap is asked for", () => {
    expect(rectsOverlap(r, { x0: 10, y0: 0, x1: 20, y1: 10 })).toBe(false);
    expect(rectsOverlap(r, { x0: 11, y0: 0, x1: 20, y1: 10 }, 2)).toBe(true);
    expect(rectsOverlap(r, { x0: 13, y0: 0, x1: 20, y1: 10 }, 2)).toBe(false);
  });
});
