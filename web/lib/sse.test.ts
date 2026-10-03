import { describe, expect, it } from "vitest";
import { SSEParser, problemDetail, readSSE, type SSEFrame } from "./sse";

function parseAll(chunks: string[]): SSEFrame[] {
  const p = new SSEParser();
  const out = chunks.flatMap((c) => p.push(c));
  return [...out, ...p.end()];
}

function streamOf(chunks: string[]): Response {
  const enc = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const c of chunks) controller.enqueue(enc.encode(c));
      controller.close();
    },
  });
  return new Response(body);
}

describe("SSEParser", () => {
  it("parses data-only frames (pipeline jobs)", () => {
    expect(parseAll(["data: one\n\ndata: [done] exit_code=0\n\n"])).toEqual([
      { event: null, data: "one" },
      { event: null, data: "[done] exit_code=0" },
    ]);
  });

  it("parses named events with JSON data (race chat)", () => {
    expect(parseAll(['event: token\ndata: {"delta":"Hi"}\n\n'])).toEqual([
      { event: "token", data: '{"delta":"Hi"}' },
    ]);
  });

  it("accepts CR, LF and CRLF line endings", () => {
    expect(parseAll(["data: a\r\rdata: b\r\n\r\ndata: c\n\n"]).map((f) => f.data)).toEqual([
      "a",
      "b",
      "c",
    ]);
  });

  it("does not split a CRLF that straddles two chunks into an extra blank line", () => {
    // "data: a\r" | "\ndata: b\r\n\r\n" — the \r\n is one line ending, so a and b
    // belong to the same frame.
    expect(parseAll(["data: a\r", "\ndata: b\r\n\r\n"])).toEqual([{ event: null, data: "a\nb" }]);
  });

  it("reassembles frames split mid-line and mid-field", () => {
    expect(parseAll(["da", "ta: hel", "lo\n", "\n"])).toEqual([{ event: null, data: "hello" }]);
  });

  it("ignores keepalive comments", () => {
    expect(parseAll([": keepalive\n\ndata: x\n\n"])).toEqual([{ event: null, data: "x" }]);
  });

  it("flushes a final frame that has no trailing blank line", () => {
    expect(parseAll(["data: last"])).toEqual([{ event: null, data: "last" }]);
  });
});

describe("readSSE", () => {
  it("reads a chunked response body to the end", async () => {
    const frames: SSEFrame[] = [];
    await readSSE(streamOf(["data: on", "e\n\nda", "ta: two\n\n"]), (f) => frames.push(f));
    expect(frames.map((f) => f.data)).toEqual(["one", "two"]);
  });
});

describe("problemDetail", () => {
  it("prefers detail, then title, then the status", async () => {
    const json = (body: unknown, status: number) =>
      new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/problem+json" } });
    expect(await problemDetail(json({ title: "Too many requests", detail: "slow down" }, 429))).toBe(
      "slow down",
    );
    expect(await problemDetail(json({ title: "Unauthorized" }, 401))).toBe("Unauthorized");
    expect(await problemDetail(new Response("not json", { status: 502 }))).toBe("HTTP 502");
  });
});
