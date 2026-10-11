"use client";

import clsx from "clsx";
import { formatLapTime } from "@/lib/ghost/format";
import type { TransportMarker } from "@/lib/ghost/replay";
import type { ReplayClock } from "./useReplayClock";

/** Native range thumb width; the track is inset by half of it at each end. */
const THUMB_PX = 16;
const RATES = [0.5, 1, 2] as const;

interface Props {
  clock: ReplayClock;
  /** Replay length in seconds (shown as the total, and the default scrub range). */
  duration: number;
  /** Scrub range end in seconds; defaults to `duration` (Story uses duration + 1). */
  scrubEnd?: number;
  /** Labels above the scrub bar (pct 0..100). Use `sectorMarkers(payload)` for S2/S3. */
  markers?: TransportMarker[];
  /** Unique per view; ids the scrub input/label. */
  idPrefix: string;
}

const ICON_BTN =
  "grid h-12 w-12 shrink-0 place-items-center border-2 p-0 text-white shadow-[3px_3px_0_var(--f1-red)] active:translate-x-[1px] active:translate-y-[1px]";

export function TransportBar({ clock, duration, scrubEnd, markers = [], idPrefix }: Props) {
  const end = scrubEnd ?? duration;
  const safeEnd = end > 0 ? end : 1;
  const scrubId = `${idPrefix}-scrub`;
  const scrubValue = Math.round(Math.min(1, Math.max(0, clock.tau / safeEnd)) * 1000);

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
      <button
        type="button"
        onClick={clock.toggle}
        aria-label={clock.playing ? "Pause the replay" : "Play the replay"}
        className={clsx(ICON_BTN, "border-[var(--f1-red)] bg-[var(--f1-red)]")}
      >
        {clock.playing ? (
          <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
            <rect x="5" y="4" width="5" height="16" />
            <rect x="14" y="4" width="5" height="16" />
          </svg>
        ) : (
          <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true" fill="currentColor">
            <path d="M6 4l14 8-14 8z" />
          </svg>
        )}
      </button>

      <button
        type="button"
        onClick={clock.restart}
        aria-label="Restart the lap"
        className={clsx(ICON_BTN, "border-white/40 bg-transparent")}
      >
        <svg
          width="20"
          height="20"
          viewBox="0 0 24 24"
          aria-hidden="true"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M4 12a8 8 0 1 0 2.4-5.7" />
          <path d="M4 4v5h5" />
        </svg>
      </button>

      <div role="group" aria-label="Playback speed" className="flex gap-2">
        {RATES.map((r) => (
          <button
            key={r}
            type="button"
            onClick={() => clock.setRate(r)}
            aria-pressed={clock.rate === r}
            className={clsx(
              "h-11 min-w-[52px] border-2 px-2.5 text-sm font-bold",
              clock.rate === r
                ? "border-white bg-white text-[#111111]"
                : "border-white/40 bg-transparent text-white",
            )}
          >
            {r}×
          </button>
        ))}
      </div>

      <div className="flex min-w-0 flex-[1_1_300px] flex-col gap-1">
        <label htmlFor={scrubId} className="text-[10px] uppercase tracking-[0.14em] text-white/60">
          Lap progress
        </label>
        {markers.length > 0 ? (
          <div aria-hidden="true" className="relative h-4 text-[10px] uppercase tracking-[0.14em]">
            {markers.map((m) => (
              <span
                key={m.label}
                className="absolute top-0 -translate-x-1/2"
                style={{
                  left: `calc(${THUMB_PX / 2}px + (100% - ${THUMB_PX}px) * ${Math.min(100, Math.max(0, m.pct)) / 100})`,
                  color: m.color ?? "rgba(255,255,255,0.6)",
                }}
              >
                {m.label}
              </span>
            ))}
          </div>
        ) : null}
        <input
          id={scrubId}
          type="range"
          min={0}
          max={1000}
          step={1}
          value={scrubValue}
          onChange={(e) => clock.seek((Number(e.target.value) / 1000) * safeEnd)}
          className="m-0 h-11 w-full cursor-pointer accent-[#E8002D]"
        />
        <div className="flex justify-between text-xs tabular-nums text-white/70">
          <span>{formatLapTime(Math.min(clock.tau, duration))}</span>
          <span>{formatLapTime(duration)}</span>
        </div>
      </div>
    </div>
  );
}
