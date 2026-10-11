"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { buildCardModel, frameState } from "@/lib/ghost/share/cardModel";
import { clipFilename, clipTimeline, downloadBlob, extensionFor, pickMimeType } from "@/lib/ghost/share/media";
import { renderCard } from "@/lib/ghost/share/renderCard";
import type { GhostLapPayload } from "@/lib/ghost/types";

interface Props {
  payload: GhostLapPayload;
  sessionLabel: string;
}

interface Recording {
  recorder: MediaRecorder;
  chunks: Blob[];
  startedAt: number;
  cancelled: boolean;
  mime: string;
}

type Busy = "idle" | "recording" | "image";

const FRAME_MS = 1000 / 30;

function recordingSupport(): string | null {
  if (typeof MediaRecorder === "undefined") return "Video export is not supported in this browser.";
  if (typeof HTMLCanvasElement === "undefined" || typeof HTMLCanvasElement.prototype.captureStream !== "function")
    return "Video export is not supported in this browser (no canvas capture).";
  return null;
}

const btn =
  "min-h-11 border-2 px-4 text-sm font-bold uppercase tracking-[0.14em] disabled:cursor-not-allowed disabled:opacity-40";

/** Preview canvas + export controls. Mounted only while the modal is open. */
export function SharePanel({ payload, sessionLabel }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fontRef = useRef<string | null>(null);
  const recRef = useRef<Recording | null>(null);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState<Busy>("idle");
  const [percent, setPercent] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const unsupported = useMemo(recordingSupport, []);

  const model = useMemo(
    () => buildCardModel(payload, sessionLabel, window.location.host),
    [payload, sessionLabel],
  );
  const timeline = useMemo(() => clipTimeline(model.duration), [model.duration]);
  const nameFor = useCallback(
    (ext: string) =>
      clipFilename(payload.driver_a.code, payload.driver_b.code, payload.event_name, payload.year, ext),
    [payload],
  );

  // Fonts, then the single rAF loop that drives the preview and the recording.
  useEffect(() => {
    let alive = true;
    let raf = 0;
    let last = 0;
    let t0 = 0;
    let lastPct = -1;
    const stopRecorder = () => {
      const r = recRef.current;
      if (r && r.recorder.state !== "inactive") r.recorder.stop();
    };

    const loop = (now: number) => {
      if (!alive) return;
      raf = requestAnimationFrame(loop);
      if (now - last < FRAME_MS - 1) return;
      last = now;
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      const family = fontRef.current;
      if (!canvas || !ctx || family == null) return;
      const rec = recRef.current;
      let elapsed: number;
      if (rec) {
        elapsed = (performance.now() - rec.startedAt) / 1000;
        const pct = Math.min(100, Math.floor((elapsed / timeline.total) * 100));
        if (pct !== lastPct) {
          lastPct = pct;
          setPercent(pct);
        }
      } else {
        if (t0 === 0) t0 = now;
        elapsed = ((now - t0) / 1000) % timeline.total;
      }
      const tau = timeline.tauAt(Math.min(elapsed, timeline.total));
      renderCard(ctx, model, frameState(model, payload, tau), family);
      if (rec && elapsed >= timeline.total) stopRecorder();
    };

    document.fonts.ready
      .catch(() => undefined)
      .then(() => {
        if (!alive) return;
        fontRef.current = getComputedStyle(document.body).fontFamily || "sans-serif";
        setReady(true);
        raf = requestAnimationFrame(loop);
      });

    return () => {
      alive = false;
      cancelAnimationFrame(raf);
    };
  }, [model, payload, timeline]);

  // Unmount: discard any active recording.
  useEffect(
    () => () => {
      const r = recRef.current;
      if (r) {
        r.cancelled = true;
        if (r.recorder.state !== "inactive") r.recorder.stop();
        r.recorder.stream.getTracks().forEach((t) => t.stop());
        recRef.current = null;
      }
    },
    [],
  );

  const startVideo = () => {
    const canvas = canvasRef.current;
    if (!canvas || recRef.current || unsupported) return;
    setError(null);
    try {
      const stream = canvas.captureStream(30);
      const mime = pickMimeType((m) => MediaRecorder.isTypeSupported(m));
      const recorder = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 8_000_000 } : undefined);
      const rec: Recording = {
        recorder,
        chunks: [],
        startedAt: performance.now(),
        cancelled: false,
        mime: recorder.mimeType || mime || "video/webm",
      };
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) rec.chunks.push(e.data);
      };
      recorder.onerror = () => {
        rec.cancelled = true;
        setError("Recording failed. Try again or download the image instead.");
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        if (recRef.current === rec) recRef.current = null;
        setBusy("idle");
        setPercent(0);
        if (rec.cancelled || rec.chunks.length === 0) return;
        const blob = new Blob(rec.chunks, { type: rec.mime });
        downloadBlob(blob, nameFor(extensionFor(rec.mime)));
      };
      recRef.current = rec;
      setPercent(0);
      setBusy("recording");
      recorder.start(1000);
    } catch (e) {
      recRef.current = null;
      setBusy("idle");
      setError(e instanceof Error ? `Could not start recording: ${e.message}` : "Could not start recording.");
    }
  };

  const cancelVideo = () => {
    const r = recRef.current;
    if (!r) return;
    r.cancelled = true;
    if (r.recorder.state !== "inactive") r.recorder.stop();
  };

  const downloadImage = async () => {
    if (busy !== "idle" || fontRef.current == null) return;
    setError(null);
    setBusy("image");
    try {
      const off = document.createElement("canvas");
      off.width = model.w;
      off.height = model.h;
      const ctx = off.getContext("2d");
      if (!ctx) throw new Error("Canvas is unavailable.");
      renderCard(ctx, model, frameState(model, payload, model.duration), fontRef.current);
      const blob = await new Promise<Blob | null>((resolve) => off.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("The browser could not encode the image.");
      downloadBlob(blob, nameFor("png"));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not create the image.");
    } finally {
      setBusy("idle");
    }
  };

  const recording = busy === "recording";

  return (
    <div className="mt-4 flex flex-col items-center gap-4">
      <canvas
        ref={canvasRef}
        width={model.w}
        height={model.h}
        role="img"
        aria-label={`Share card preview: ${model.a.last} vs ${model.b.last}, ${model.subtitle}`}
        className="block border border-white/20 bg-[#111]"
        style={{ aspectRatio: "9 / 16", width: "min(100%, calc(60vh * 9 / 16))", height: "auto" }}
      />
      {!ready && <p className="text-xs uppercase tracking-[0.14em] text-white/60">Preparing preview…</p>}

      <div className="flex w-full flex-wrap gap-3">
        {recording ? (
          <>
            <button
              type="button"
              onClick={cancelVideo}
              className={`${btn} flex-1 border-white/40 text-white hover:border-white`}
            >
              Cancel
            </button>
            <span role="status" className="flex min-h-11 flex-1 items-center justify-center text-sm font-bold tabular-nums">
              Recording {percent}%
            </span>
          </>
        ) : (
          <>
            <button
              type="button"
              onClick={startVideo}
              disabled={busy !== "idle" || !!unsupported || !ready}
              className={`${btn} flex-1 border-[var(--f1-red)] bg-[var(--f1-red)] text-white`}
            >
              Download video
            </button>
            <button
              type="button"
              onClick={downloadImage}
              disabled={busy !== "idle" || !ready}
              className={`${btn} flex-1 border-white/40 text-white hover:border-white`}
            >
              {busy === "image" ? "Rendering…" : "Download image"}
            </button>
          </>
        )}
      </div>

      {recording && (
        <p className="text-center text-xs uppercase tracking-[0.14em] text-white/70">
          Keep this tab visible while recording
        </p>
      )}
      {unsupported && <p className="text-center text-xs text-white/60">{unsupported}</p>}
      {error && (
        <p role="alert" className="text-center text-sm text-[var(--f1-red)]">
          {error}
        </p>
      )}
    </div>
  );
}
