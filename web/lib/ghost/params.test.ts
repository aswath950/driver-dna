import { describe, expect, it } from "vitest";
import { ghostSearch, parseView, resolveGhostSelection } from "./params";

const ids = [19, 1, 44, 63];

describe("resolveGhostSelection", () => {
  it("defaults to the first two drivers and the broadcast view", () => {
    expect(resolveGhostSelection(ids, {})).toEqual({ a: 19, b: 1, view: "broadcast" });
  });

  it("accepts valid ids and views", () => {
    expect(resolveGhostSelection(ids, { a: "44", b: "63", view: "story" })).toEqual({ a: 44, b: 63, view: "story" });
  });

  it("rejects ids that are not in the list or not numeric", () => {
    expect(resolveGhostSelection(ids, { a: "999", b: "abc" })).toEqual({ a: 19, b: 1, view: "broadcast" });
    expect(resolveGhostSelection(ids, { a: "1.5", b: "-3" })).toEqual({ a: 19, b: 1, view: "broadcast" });
  });

  it("never defaults B to A", () => {
    expect(resolveGhostSelection(ids, { a: "19" })).toEqual({ a: 19, b: 1, view: "broadcast" });
    expect(resolveGhostSelection(ids, { a: "1" })).toEqual({ a: 1, b: 19, view: "broadcast" });
    expect(resolveGhostSelection(ids, { b: "19" })).toEqual({ a: 1, b: 19, view: "broadcast" });
  });

  it("keeps an explicit valid A === B", () => {
    expect(resolveGhostSelection(ids, { a: "44", b: "44" })).toMatchObject({ a: 44, b: 44 });
  });

  it("takes the first value of repeated params", () => {
    expect(resolveGhostSelection(ids, { a: ["44", "1"], view: ["cockpit", "story"] })).toMatchObject({
      a: 44,
      view: "cockpit",
    });
  });
});

describe("parseView / ghostSearch", () => {
  it("falls back to broadcast", () => {
    expect(parseView("nope")).toBe("broadcast");
    expect(parseView(undefined)).toBe("broadcast");
    expect(parseView("cockpit")).toBe("cockpit");
  });
  it("builds the query string", () => {
    expect(ghostSearch(19, 1, "story")).toBe("?a=19&b=1&view=story");
  });
});
