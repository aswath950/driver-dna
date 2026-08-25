import { describe, it, expect } from "vitest";
import {
  FALLBACK_TEAM_COLOR,
  MIN_VISIBLE_BAR_PCT,
  featuredCtaLabel,
  formatCount,
  parsePoints,
  pickRecentEvents,
  sessionTypeLabel,
  toStandingBars,
  type StandingLike,
} from "./landing";

function row(
  position: number,
  code: string,
  points: string | number,
  color: string | null = "#DC2626",
): StandingLike {
  return {
    position,
    points,
    driver: {
      code,
      full_name: `Driver ${code}`,
      current_team: { name: "Ferrari", color_hex: color },
    },
  };
}

describe("parsePoints", () => {
  it("parses the NUMERIC strings the API actually returns", () => {
    expect(parsePoints("248.00")).toBe(248);
    expect(parsePoints("0.00")).toBe(0);
    expect(parsePoints("7.50")).toBe(7.5);
  });

  it("passes finite numbers through", () => {
    expect(parsePoints(248)).toBe(248);
  });

  it("treats unparseable, null, and non-finite input as zero", () => {
    expect(parsePoints("not a number")).toBe(0);
    expect(parsePoints(null)).toBe(0);
    expect(parsePoints(undefined)).toBe(0);
    expect(parsePoints(Number.NaN)).toBe(0);
    expect(parsePoints(Number.POSITIVE_INFINITY)).toBe(0);
  });
});

describe("toStandingBars", () => {
  it("returns an empty array for no rows", () => {
    expect(toStandingBars([])).toEqual([]);
  });

  it("scales bars against the leader, who fills the track", () => {
    const bars = toStandingBars([row(1, "VER", "200.00"), row(2, "LEC", "100.00")]);
    expect(bars[0]!.pct).toBe(100);
    expect(bars[1]!.pct).toBe(50);
  });

  it("parses string points rather than producing NaN widths", () => {
    const bars = toStandingBars([row(1, "VER", "248.00")]);
    expect(bars[0]!.points).toBe(248);
    expect(Number.isNaN(bars[0]!.pct)).toBe(false);
  });

  it("renders every bar at zero when nobody has scored", () => {
    const bars = toStandingBars([row(1, "VER", "0.00"), row(2, "LEC", "0.00")]);
    expect(bars.map((b) => b.pct)).toEqual([0, 0]);
  });

  it("keeps a low-scoring driver's bar visible", () => {
    const bars = toStandingBars([row(1, "VER", "400.00"), row(2, "LEC", "1.00")]);
    expect(bars[1]!.pct).toBe(MIN_VISIBLE_BAR_PCT);
  });

  it("falls back to the brand colour when the team has none", () => {
    expect(toStandingBars([row(1, "VER", "10", null)])[0]!.color).toBe(FALLBACK_TEAM_COLOR);
    expect(toStandingBars([row(1, "VER", "10", "")])[0]!.color).toBe(FALLBACK_TEAM_COLOR);
  });

  it("handles a driver with no team at all", () => {
    const bars = toStandingBars([
      { position: 1, points: "5.00", driver: { code: "XXX", full_name: "No Team" } },
    ]);
    expect(bars[0]!.teamName).toBeNull();
    expect(bars[0]!.color).toBe(FALLBACK_TEAM_COLOR);
  });

  it("honours the limit and scales against the visible slice", () => {
    const bars = toStandingBars(
      [row(1, "VER", "300"), row(2, "LEC", "150"), row(3, "HAM", "75")],
      2,
    );
    expect(bars).toHaveLength(2);
    expect(bars[1]!.pct).toBe(50);
  });

  it("returns nothing for a non-positive limit", () => {
    expect(toStandingBars([row(1, "VER", "10")], 0)).toEqual([]);
  });
});

describe("pickRecentEvents", () => {
  const ev = (id: number, round: number, start_date: string | null) => ({
    id,
    name: `Event ${id}`,
    round,
    start_date,
  });

  it("returns the newest events first", () => {
    const picked = pickRecentEvents(
      [ev(1, 1279, "2026-03-01"), ev(2, 1281, "2026-08-02"), ev(3, 1280, "2026-05-10")],
      2,
    );
    expect(picked.map((e) => e.id)).toEqual([2, 3]);
  });

  it("does not mutate the input array", () => {
    const input = [ev(1, 1, "2026-01-01"), ev(2, 2, "2026-02-01")];
    pickRecentEvents(input);
    expect(input.map((e) => e.id)).toEqual([1, 2]);
  });

  it("sorts undated events after dated ones", () => {
    const picked = pickRecentEvents([ev(1, 5, null), ev(2, 1, "2026-03-01")], 2);
    expect(picked.map((e) => e.id)).toEqual([2, 1]);
  });

  it("falls back to round order when no event is dated", () => {
    const picked = pickRecentEvents([ev(1, 1279, null), ev(2, 1281, null)], 2);
    expect(picked.map((e) => e.id)).toEqual([2, 1]);
  });

  it("handles empty input and a non-positive limit", () => {
    expect(pickRecentEvents([])).toEqual([]);
    expect(pickRecentEvents([ev(1, 1, "2026-01-01")], 0)).toEqual([]);
  });
});

describe("sessionTypeLabel", () => {
  it("expands the known session codes", () => {
    expect(sessionTypeLabel("R")).toBe("Race");
    expect(sessionTypeLabel("Q")).toBe("Qualifying");
    expect(sessionTypeLabel("SQ")).toBe("Sprint Qualifying");
  });

  it("passes an unknown code through unchanged", () => {
    expect(sessionTypeLabel("XX")).toBe("XX");
  });
});

describe("featuredCtaLabel", () => {
  it("joins the event name and the expanded session type", () => {
    expect(featuredCtaLabel({ event_name: "Monaco Grand Prix", type: "R" })).toBe(
      "Monaco Grand Prix · Race",
    );
  });
});

describe("formatCount", () => {
  it("leaves small numbers alone", () => {
    expect(formatCount(0)).toBe("0");
    expect(formatCount(999)).toBe("999");
  });

  it("abbreviates thousands and millions", () => {
    expect(formatCount(1000)).toBe("1k");
    expect(formatCount(100800)).toBe("101k");
    expect(formatCount(24310)).toBe("24.3k");
    expect(formatCount(2_400_000)).toBe("2.4M");
  });

  it("renders an em dash for missing values", () => {
    expect(formatCount(null)).toBe("—");
    expect(formatCount(undefined)).toBe("—");
    expect(formatCount(Number.NaN)).toBe("—");
  });
});
