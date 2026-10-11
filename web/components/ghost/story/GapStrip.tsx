import { stripDot, type GapStripGeometry } from "@/lib/ghost/story";
import type { GhostDriver } from "@/lib/ghost/types";

interface Props {
  geo: GapStripGeometry;
  a: GhostDriver;
  b: GhostDriver;
  /** Leader's lap fraction and the signed gap there. */
  fLead: number;
  gap: number;
}

export function GapStrip({ geo, a, b, fLead, gap }: Props) {
  const { width, height } = geo;
  const dot = stripDot(geo, fLead, gap);
  const headX = Math.min(1, Math.max(0, fLead)) * width;
  const color = (g: "a" | "b") => (g === "a" ? a.color : b.color);
  return (
    <div className="flex flex-col gap-2 border-t border-white/10 bg-[#141414] px-3.5 pb-3.5 pt-3">
      <div className="flex flex-wrap justify-between gap-x-3 gap-y-1 text-[11px] uppercase tracking-[0.14em] text-white/60">
        <span className="font-bold">Gap through the lap</span>
        <span>{a.code} ahead above the line</span>
      </div>
      <div
        role="img"
        aria-label={`Gap between ${a.code} and ${b.code} through the lap, with ${geo.zones.length} key moments shaded`}
        className="relative h-[120px]"
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          aria-hidden="true"
          className="absolute inset-0 block h-full w-full"
        >
          {geo.zones.map((z) => (
            <rect
              key={z.index}
              x={z.x0}
              y={0}
              width={Math.max(0, z.x1 - z.x0)}
              height={height}
              fill={color(z.gainer)}
              fillOpacity={0.16}
            />
          ))}
          <line
            x1={0}
            x2={width}
            y1={geo.zeroY}
            y2={geo.zeroY}
            stroke="rgba(255,255,255,0.35)"
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
          />
          <polyline
            points={geo.line}
            fill="none"
            stroke="#ffffff"
            strokeWidth={2}
            strokeLinejoin="round"
            vectorEffect="non-scaling-stroke"
          />
          <line
            x1={headX}
            x2={headX}
            y1={0}
            y2={height}
            stroke="#E8002D"
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {geo.zones.map((z) => (
          <span
            key={z.index}
            aria-hidden="true"
            className="absolute top-1 -translate-x-1/2 text-[11px] font-bold tabular-nums"
            style={{ left: `${z.centerPct}%`, color: color(z.gainer) }}
          >
            {z.num}
          </span>
        ))}
        <span
          aria-hidden="true"
          className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 border-2 border-[#111111] bg-white"
          style={{ left: `${dot.xPct}%`, top: `${dot.yPct}%` }}
        />
      </div>
    </div>
  );
}
