import { describe, expect, it } from "vitest";
import { formatGap, formatLapTime, formatSignedDelta, sessionLabel } from "./format";

describe("formatLapTime", () => {
  it("formats m:ss.sss", () => {
    expect(formatLapTime(78.2)).toBe("1:18.200");
    expect(formatLapTime(0)).toBe("0:00.000");
    expect(formatLapTime(5.5)).toBe("0:05.500");
  });
  it("carries rounding into the next second/minute", () => {
    expect(formatLapTime(59.9996)).toBe("1:00.000");
  });
  it("handles non-finite", () => {
    expect(formatLapTime(NaN)).toBe("—");
  });
});

describe("formatGap", () => {
  it("is unsigned with 3 dp", () => {
    expect(formatGap(0.1234)).toBe("0.123");
    expect(formatGap(-0.5)).toBe("0.500");
  });
});

describe("formatSignedDelta", () => {
  it("uses U+2212 for negatives and + otherwise", () => {
    expect(formatSignedDelta(-0.123)).toBe("−0.123");
    expect(formatSignedDelta(-0.123).charCodeAt(0)).toBe(0x2212);
    expect(formatSignedDelta(0.123)).toBe("+0.123");
    expect(formatSignedDelta(0)).toBe("+0.000");
    expect(formatSignedDelta(-0.0001)).toBe("+0.000");
  });
});

describe("sessionLabel", () => {
  it("shortens Grand Prix and maps session types", () => {
    expect(sessionLabel("Australian Grand Prix", 2026, "Q")).toBe("Australian GP 2026 · Qualifying");
    expect(sessionLabel("Monaco Grand Prix", 2025, "FP2")).toBe("Monaco GP 2025 · Practice 2");
    expect(sessionLabel("Miami Grand Prix", 2025, "SQ")).toBe("Miami GP 2025 · Sprint Qualifying");
    expect(sessionLabel("Belgian Grand Prix", 2025, "S")).toBe("Belgian GP 2025 · Sprint");
    expect(sessionLabel("Italian Grand Prix", 2025, "R")).toBe("Italian GP 2025 · Race");
  });
  it("only replaces a trailing Grand Prix and falls back to the raw type", () => {
    expect(sessionLabel("Grand Prix Of Somewhere", 2025, "XX")).toBe("Grand Prix Of Somewhere 2025 · XX");
  });
});
