import clsx from "clsx";
import { gainerColor, gapText } from "@/lib/ghost/story";
import type { GhostDriver, GhostMoment } from "@/lib/ghost/types";

interface Props {
  moments: GhostMoment[];
  /** Index shown as the current step, or -1. */
  current: number;
  a: GhostDriver;
  b: GhostDriver;
  autoPause: boolean;
  onAutoPause: (on: boolean) => void;
  onGo: (index: number) => void;
}

export function MomentList({ moments, current, a, b, autoPause, onAutoPause, onGo }: Props) {
  return (
    <section aria-labelledby="story-moments" className="flex flex-col gap-2.5">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <h2
          id="story-moments"
          className="m-0 text-xs font-bold uppercase tracking-[0.14em] text-white/80"
        >
          Key moments
        </h2>
        <label
          htmlFor="story-autopause"
          className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 text-[13px] text-white/80"
        >
          <input
            id="story-autopause"
            type="checkbox"
            checked={autoPause}
            onChange={(e) => onAutoPause(e.target.checked)}
            className="m-0 h-[18px] w-[18px] cursor-pointer accent-[#E8002D]"
          />
          Auto-pause at moments
        </label>
      </div>
      <div className="flex flex-col gap-2">
        {moments.map((m, i) => {
          const on = i === current;
          return (
            <button
              key={`${m.title}-${i}`}
              type="button"
              onClick={() => onGo(i)}
              aria-current={on ? "step" : undefined}
              className={clsx(
                "grid min-h-[58px] w-full grid-cols-[30px_minmax(0,1fr)_auto] items-center gap-2.5 border-2 px-3 py-2 text-left text-white",
                on ? "border-[var(--f1-red)] bg-[#222222]" : "border-white/20 bg-transparent",
              )}
            >
              <span className="text-[13px] font-bold tabular-nums text-white/60">
                {String(i + 1).padStart(2, "0")}
              </span>
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="text-sm font-bold">{m.title}</span>
                <span className="text-xs tabular-nums text-white/70">
                  Gap {gapText(m.gap_start, a, b)} → {gapText(m.gap_end, a, b)}
                </span>
              </span>
              <span
                className="text-xs font-bold tabular-nums"
                style={{ color: gainerColor(m, a, b) }}
              >
                {m.gainer === "a" ? a.code : b.code} +{m.swing.toFixed(2)}s
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
