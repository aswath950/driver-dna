import type { GhostDriver, GhostMoment } from "@/lib/ghost/types";
import { gapText, momentLabel, noMomentsText } from "@/lib/ghost/story";
import { EYEBROW, PRIMARY_BTN, SECONDARY_BTN } from "./buttons";

interface Props {
  moment: GhostMoment | null;
  index: number;
  a: GhostDriver;
  b: GhostDriver;
  /** The circuit has a corner map; without one no moments can be detected. */
  hasCornerMap: boolean;
  /** Replay is paused on this moment (auto-pause). */
  paused: boolean;
  onContinue: () => void;
  onReplay: () => void;
}

const CARD = "border-2 border-[var(--f1-red)] bg-[#1a1a1a] p-4 shadow-[4px_4px_0_var(--f1-red)]";

export function InsightCard({ moment, index, a, b, hasCornerMap, paused, onContinue, onReplay }: Props) {
  if (!moment) {
    return (
      <section aria-label="Moment insight" aria-live="polite" className={CARD}>
        <p className="text-base font-bold leading-snug">
          {noMomentsText(hasCornerMap)}
        </p>
      </section>
    );
  }
  return (
    <section aria-label="Moment insight" aria-live="polite" className={CARD}>
      <div className="flex flex-col gap-3">
        <div className={EYEBROW}>
          {momentLabel(index)} · {moment.title}
        </div>
        <div className="text-xl font-bold leading-tight">{moment.headline}</div>
        <div className="flex flex-col gap-1">
          <span className="text-[10px] uppercase tracking-[0.14em] text-white/60">{moment.stat_label}</span>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-base font-bold tabular-nums">
            <span>
              <span style={{ color: a.color }}>{a.code}</span> {moment.stat_a} km/h
            </span>
            <span>
              <span style={{ color: b.color }}>{b.code}</span> {moment.stat_b} km/h
            </span>
          </div>
        </div>
        <div className="flex flex-col gap-1">
          <span className="text-[10px] uppercase tracking-[0.14em] text-white/60">Gap through the moment</span>
          <span className="text-base font-bold tabular-nums">
            {gapText(moment.gap_start, a, b)} → {gapText(moment.gap_end, a, b)}
          </span>
        </div>
        <div className="flex flex-wrap gap-2.5">
          {paused ? (
            <button type="button" onClick={onContinue} className={PRIMARY_BTN}>
              Continue
            </button>
          ) : null}
          <button type="button" onClick={onReplay} className={SECONDARY_BTN}>
            Replay moment
          </button>
        </div>
      </div>
    </section>
  );
}
