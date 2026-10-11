/** Helpers for exporting the share card as video or image. */

/** Preferred recorder MIME types, first supported wins. */
export const MIME_CANDIDATES = [
  "video/mp4;codecs=avc1.42E01E",
  "video/mp4;codecs=avc1",
  "video/mp4",
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
] as const;

export function pickMimeType(isTypeSupported: (mime: string) => boolean): string | null {
  for (const m of MIME_CANDIDATES) {
    try {
      if (isTypeSupported(m)) return m;
    } catch {
      // treat a throwing probe as unsupported
    }
  }
  return null;
}

export function extensionFor(mime: string): "mp4" | "webm" {
  return /mp4/i.test(mime) ? "mp4" : "webm";
}

function slug(s: string): string {
  return s
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** ("RUS","NOR","Australian Grand Prix",2026,"mp4") -> ghost-lap-rus-vs-nor-australian-grand-prix-2026.mp4 */
export function clipFilename(
  codeA: string,
  codeB: string,
  eventName: string,
  year: number,
  ext: string,
): string {
  return `ghost-lap-${slug(codeA)}-vs-${slug(codeB)}-${slug(eventName)}-${year}.${ext}`;
}

export interface ClipTimeline {
  /** Total clip length in wall-clock seconds: duration / speed + hold. */
  total: number;
  /** Replay tau for an elapsed wall-clock time (clamped to 0..duration). */
  tauAt: (elapsed: number) => number;
}

export function clipTimeline(duration: number, speed = 3, holdS = 2.5): ClipTimeline {
  const play = duration / speed;
  return {
    total: play + holdS,
    tauAt: (elapsed) => Math.max(0, Math.min(duration, elapsed * speed)),
  };
}

/** Save a Blob via a temporary <a download>; the object URL is revoked afterwards. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.style.display = "none";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
