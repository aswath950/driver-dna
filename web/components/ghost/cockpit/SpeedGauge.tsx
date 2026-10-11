import { memo } from "react";
import { GAUGE_MAX_KMH, gaugeArcPath, gaugeTicksPath, gaugeTrackPath } from "@/lib/ghost/cockpit";

const TRACK = gaugeTrackPath();
const TICKS = gaugeTicksPath();

interface Props {
  speed: number;
  color: string;
}

/** 270 degree speed dial, 0..350 km/h, with the big number inside. */
export const SpeedGauge = memo(function SpeedGauge({ speed, color }: Props) {
  return (
    <div className="relative mx-auto w-full max-w-[280px]" style={{ aspectRatio: "200 / 170" }}>
      <svg viewBox="0 0 200 170" aria-hidden="true" className="absolute inset-0 block h-full w-full">
        <path d={TRACK} fill="none" stroke="#2a2a2a" strokeWidth={14} />
        <path d={gaugeArcPath(speed / GAUGE_MAX_KMH)} fill="none" stroke={color} strokeWidth={14} />
        <path d={TICKS} fill="none" stroke="rgba(255,255,255,0.35)" strokeWidth={1.5} />
      </svg>
      <div className="absolute inset-x-0 top-[36%] flex flex-col items-center">
        <span className="text-[56px] font-bold leading-none tabular-nums">{Math.round(speed)}</span>
        <span className="text-xs uppercase tracking-[0.14em] text-white/60">km/h</span>
      </div>
    </div>
  );
});
