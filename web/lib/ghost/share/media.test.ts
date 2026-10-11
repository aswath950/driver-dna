import { describe, expect, it } from "vitest";
import { clipFilename, clipTimeline, extensionFor, pickMimeType } from "./media";

describe("pickMimeType", () => {
  it("prefers mp4 h264 first", () => {
    expect(pickMimeType(() => true)).toBe("video/mp4;codecs=avc1.42E01E");
  });
  it("falls through in ticket order", () => {
    expect(pickMimeType((m) => m === "video/mp4")).toBe("video/mp4");
    expect(pickMimeType((m) => m.startsWith("video/webm"))).toBe("video/webm;codecs=vp9");
    expect(pickMimeType((m) => m === "video/webm;codecs=vp8" || m === "video/webm")).toBe(
      "video/webm;codecs=vp8",
    );
    expect(pickMimeType((m) => m === "video/webm")).toBe("video/webm");
  });
  it("returns null when nothing is supported or the probe throws", () => {
    expect(pickMimeType(() => false)).toBeNull();
    expect(
      pickMimeType(() => {
        throw new Error("nope");
      }),
    ).toBeNull();
  });
});

describe("extensionFor", () => {
  it("maps mime to extension", () => {
    expect(extensionFor("video/mp4;codecs=avc1")).toBe("mp4");
    expect(extensionFor("video/webm;codecs=vp9")).toBe("webm");
    expect(extensionFor("")).toBe("webm");
  });
});

describe("clipFilename", () => {
  it("slugifies", () => {
    expect(clipFilename("RUS", "NOR", "Australian Grand Prix", 2026, "mp4")).toBe(
      "ghost-lap-rus-vs-nor-australian-grand-prix-2026.mp4",
    );
    expect(clipFilename("A", "B", "São Paulo  Grand Prix!", 2025, "png")).toBe(
      "ghost-lap-a-vs-b-sao-paulo-grand-prix-2025.png",
    );
  });
});

describe("clipTimeline", () => {
  const tl = clipTimeline(78, 3, 2.5);
  it("total is lap/3 plus the hold", () => {
    expect(tl.total).toBeCloseTo(28.5, 6);
  });
  it("runs at 3x", () => {
    expect(tl.tauAt(0)).toBe(0);
    expect(tl.tauAt(10)).toBe(30);
  });
  it("holds at the end", () => {
    expect(tl.tauAt(26)).toBe(78);
    expect(tl.tauAt(28.5)).toBe(78);
    expect(tl.tauAt(-1)).toBe(0);
  });
});
