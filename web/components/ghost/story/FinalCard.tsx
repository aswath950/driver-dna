import { formatLapTime } from "@/lib/ghost/format";
import type { GhostDriver } from "@/lib/ghost/types";
import { EYEBROW, PRIMARY_BTN } from "./buttons";

interface Props {
  a: GhostDriver;
  b: GhostDriver;
  winner: GhostDriver;
  delta: number;
  tallyA: number;
  tallyB: number;
  onRestart: () => void;
}

export function FinalCard({ a, b, winner, delta, tallyA, tallyB, onRestart }: Props) {
  return (
    <section
      aria-label="Moment insight"
      aria-live="polite"
      className="border-2 border-[var(--f1-red)] bg-[#1a1a1a] p-4 shadow-[4px_4px_0_var(--f1-red)]"
    >
      <div className="flex flex-col gap-3">
        <div className={EYEBROW}>Chequered flag</div>
        <div className="text-xl font-bold leading-tight">
          {winner.last_name} finishes {delta.toFixed(3)}s ahead
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-base font-bold tabular-nums">
          <span>
            <span style={{ color: a.color }}>{a.code}</span> {formatLapTime(a.lap_time)}
          </span>
          <span>
            <span style={{ color: b.color }}>{b.code}</span> {formatLapTime(b.lap_time)}
          </span>
        </div>
        <div className="text-sm text-white/80">
          Mini-sectors won: {a.code} {tallyA} · {b.code} {tallyB}
        </div>
        <div>
          <button type="button" onClick={onRestart} className={PRIMARY_BTN}>
            Replay from start
          </button>
        </div>
      </div>
    </section>
  );
}
