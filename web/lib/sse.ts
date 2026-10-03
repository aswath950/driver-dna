/**
 * Minimal Server-Sent Events reader for fetch() responses.
 *
 * `EventSource` is GET-only and can't send headers, so streams that need a
 * POST body (race chat) or an auth header (pipeline jobs) are read through
 * fetch + this parser instead.
 */

/** One dispatched SSE frame. `event` is null when the frame had no `event:` field. */
export interface SSEFrame {
  event: string | null;
  data: string;
}

/**
 * Incremental parser per the SSE spec: feed decoded text chunks, get back
 * complete frames. Lines may end in CRLF, LF or a bare CR (Python progress
 * bars emit bare CRs), and a CRLF may be split across chunks. Comment lines
 * (`: keepalive`) are ignored; a frame is dispatched on a blank line when it
 * carries at least one `data:` line.
 */
export class SSEParser {
  private buffer = "";
  private event: string | null = null;
  private data: string[] = [];
  private skipLeadingLF = false;

  push(chunk: string): SSEFrame[] {
    const frames: SSEFrame[] = [];
    let text = chunk;
    if (this.skipLeadingLF && text.length > 0) {
      if (text.startsWith("\n")) text = text.slice(1);
      this.skipLeadingLF = false;
    }
    this.buffer += text;
    for (;;) {
      const m = /\r\n|\r|\n/.exec(this.buffer);
      if (!m) break;
      const line = this.buffer.slice(0, m.index);
      this.buffer = this.buffer.slice(m.index + m[0].length);
      // A CR that ends the chunk may be the first half of a CRLF.
      if (m[0] === "\r" && this.buffer.length === 0) this.skipLeadingLF = true;
      this.processLine(line, frames);
    }
    return frames;
  }

  /** Flush whatever is left when the stream ends without a trailing blank line. */
  end(): SSEFrame[] {
    const frames: SSEFrame[] = [];
    if (this.buffer) {
      this.processLine(this.buffer, frames);
      this.buffer = "";
    }
    this.dispatch(frames);
    return frames;
  }

  private processLine(line: string, frames: SSEFrame[]): void {
    if (line === "") {
      this.dispatch(frames);
      return;
    }
    if (line.startsWith(":")) return;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") this.event = value;
    else if (field === "data") this.data.push(value);
  }

  private dispatch(frames: SSEFrame[]): void {
    if (this.data.length > 0) {
      frames.push({ event: this.event, data: this.data.join("\n") });
    }
    this.event = null;
    this.data = [];
  }
}

/** Read an SSE response body to the end, calling `onFrame` for every frame. */
export async function readSSE(
  res: Response,
  onFrame: (frame: SSEFrame) => void,
): Promise<void> {
  if (!res.body) throw new Error("No response body");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SSEParser();
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parser.push(decoder.decode(value, { stream: true })).forEach(onFrame);
  }
  parser.push(decoder.decode()).forEach(onFrame);
  parser.end().forEach(onFrame);
}

/** Human-readable message from a failed response's RFC 7807 problem body. */
export async function problemDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: string; title?: string };
    return body.detail ?? body.title ?? `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}
