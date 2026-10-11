import { describe, expect, it } from "vitest";
import { broadcastModel, sectorCellModel, towerModel } from "./broadcast";
import { makePayload } from "./fixtures";

describe("towerModel", () => {
  it("lists the leader as P1 with 'Leader' and the trailer with +gap", () => {
    const m = towerModel(makePayload(), 40);
    expect(m.rows[0]).toMatchObject({ pos: 1, code: "AAA", gap: "Leader" });
    expect(m.rows[1].pos).toBe(2);
    expect(m.rows[1].code).toBe("BBB");
    expect(m.rows[1].gap).toMatch(/^\+0\.\d{3}$/);
    expect(m.rows[0].speed).toBeGreaterThan(m.rows[1].speed - 1);
  });

  it("flips P1/P2 when B is ahead", () => {
    const base = makePayload();
    const p = makePayload({ gap: base.gap.map((g) => -g) });
    // make B genuinely faster on the clock
    p.driver_b = { ...p.driver_b, t: base.driver_a.t.map((t) => t * 0.98) };
    const m = towerModel(p, 40);
    expect(m.rows[0].code).toBe("BBB");
    expect(m.rows[1].code).toBe("AAA");
    expect(m.rows[0].gap).toBe("Leader");
  });

  it("reports metres on track, and hides them when lap length is null", () => {
    expect(towerModel(makePayload(), 40).onTrackM).toBeGreaterThan(0);
    expect(towerModel(makePayload({ lap_length_m: null }), 40).onTrackM).toBeNull();
  });
});

describe("sector cells", () => {
  it("shows an em dash until passed", () => {
    const m = broadcastModel(makePayload(), 1);
    for (const row of m.sectors) {
      expect(row.cells.map((c) => c.text)).toEqual(["—", "—", "—"]);
      expect(row.cells.every((c) => c.tone === "pending" && !c.bold)).toBe(true);
    }
  });

  it("shows the time once only the leader has passed, not bold", () => {
    // A passes f=0.3 at 24 s; B at 24.24 s
    const m = broadcastModel(makePayload(), 24.1);
    const a = m.sectors[0].cells[0];
    expect(a.text).toBe("24.000");
    expect(a.tone).toBe("best");
    expect(a.bold).toBe(false);
    expect(m.sectors[1].cells[0].text).toBe("—");
  });

  it("makes the faster time bold and the slower dim once both passed", () => {
    const m = broadcastModel(makePayload(), 30);
    const a = m.sectors[0].cells[0];
    const b = m.sectors[1].cells[0];
    expect(a).toMatchObject({ tone: "best", bold: true });
    expect(b).toMatchObject({ tone: "slow", bold: false });
    expect(Number(b.text)).toBeGreaterThan(Number(a.text));
  });

  it("maps cell state directly", () => {
    expect(sectorCellModel({ passed: false, time: null, best: false, delta: null }).text).toBe("—");
    expect(sectorCellModel({ passed: true, time: 20.1234, best: true, delta: -0.1 })).toEqual({
      text: "20.123",
      tone: "best",
      bold: true,
    });
  });
});

describe("clock", () => {
  it("is the leader's elapsed time, capped at the leader's lap time", () => {
    expect(broadcastModel(makePayload(), 61.5).clock).toBe("1:01.500");
    expect(broadcastModel(makePayload(), 80.5).clock).toBe("1:20.000");
  });
});
