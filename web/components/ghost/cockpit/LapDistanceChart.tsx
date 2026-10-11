import { memo, useMemo } from "react";
import {
  CHART,
  brakeRuns,
  chartX,
  gapRange,
  gapTickValue,
  gapY,
  maxMargin,
  miniBarRect,
  miniSlotRect,
  polylinePoints,
  rectPath,
  speedY,
  throttleY,
} from "@/lib/ghost/cockpit";
import { currentMiniSector, valueAt, type DecidedMiniSectors } from "@/lib/ghost/replay";
import type { GhostLapPayload } from "@/lib/ghost/types";

const LANE_FILL = "M58 30h1128v140h-1128zM58 198h1128v50h-1128zM58 272h1128v24h-1128zM58 322h1128v70h-1128zM58 418h1128v60h-1128z";
const TITLE = "text-[11px] font-bold tracking-[0.12em] fill-white/60";
const TICK = "text-[10px] fill-white/50";

const vline = (x: number) => `M${x.toFixed(1)} ${CHART.spTop}V${CHART.msBot}`;

/** Everything that does not change per frame. */
const StaticLayer = memo(function StaticLayer({ payload }: { payload: GhostLapPayload }) {
  const { driver_a: a, driver_b: b, sector_fractions: sf } = payload;
  const g = useMemo(() => {
    const range = gapRange(payload.gap);
    const tv = gapTickValue(range);
    const gapPts = polylinePoints(payload.gap, (v) => gapY(v, range));
    // Area fills are split at zero so A-ahead tints above the axis and B-ahead below it.
    const areaA = polylinePoints(payload.gap, (v) => gapY(Math.max(0, v), range));
    const areaB = polylinePoints(payload.gap, (v) => gapY(Math.min(0, v), range));
    const closed = (pts: string) => `${CHART.x0},${CHART.gz} ${pts} ${CHART.x1},${CHART.gz}`;
    return {
      tv,
      gUp: gapY(tv, range),
      gDown: gapY(-tv, range),
      gapPts,
      areaA: closed(areaA),
      areaB: closed(areaB),
      speedA: polylinePoints(a.speed, speedY),
      speedB: polylinePoints(b.speed, speedY),
      thrA: polylinePoints(a.throttle, throttleY),
      thrB: polylinePoints(b.throttle, throttleY),
      brakeA: brakeRuns(a.brake, CHART.bandA).map(rectPath).join(""),
      brakeB: brakeRuns(b.brake, CHART.bandB).map(rectPath).join(""),
      cornerLines: payload.track.corners.map((c) => vline(chartX(c.fraction))).join(""),
      sectorLines: vline(chartX(sf[0])) + vline(chartX(sf[1])),
      s1: chartX(sf[0] / 2),
      s2: chartX((sf[0] + sf[1]) / 2),
      s3: chartX((sf[1] + 1) / 2),
    };
  }, [payload, a, b, sf]);

  return (
    <>
      <path d={LANE_FILL} fill="#141414" />
      <path
        d="M58 49.3H1186M58 97.6H1186M58 145.9H1186M58 223H1186"
        fill="none"
        stroke="rgba(255,255,255,0.08)"
        strokeWidth={1}
      />
      <path d={g.cornerLines} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth={1} />
      <path d={g.sectorLines} fill="none" stroke="rgba(255,255,255,0.4)" strokeWidth={1} strokeDasharray="4 4" />

      <text x={58} y={20} className={TITLE}>SPEED KM/H</text>
      <text x={g.s1} y={20} textAnchor="middle" className={TITLE}>S1</text>
      <text x={g.s2} y={20} textAnchor="middle" className={TITLE}>S2</text>
      <text x={g.s3} y={20} textAnchor="middle" className={TITLE}>S3</text>
      {[300, 200, 100].map((v) => (
        <text key={v} x={50} y={speedY(v)} textAnchor="end" dominantBaseline="middle" className={TICK}>{v}</text>
      ))}

      <text x={58} y={189} className={TITLE}>THROTTLE %</text>
      <text x={50} y={CHART.thTop} textAnchor="end" dominantBaseline="middle" className={TICK}>100</text>
      <text x={50} y={CHART.thBot} textAnchor="end" dominantBaseline="middle" className={TICK}>0</text>

      <text x={58} y={265} className={TITLE}>BRAKE</text>
      <text x={50} y={277} textAnchor="end" dominantBaseline="middle" fill={a.color} className="text-[10px] font-bold">{a.code}</text>
      <text x={50} y={291} textAnchor="end" dominantBaseline="middle" fill={b.color} className="text-[10px] font-bold">{b.code}</text>

      <text x={58} y={313} className={TITLE}>{`GAP S · ${a.code} AHEAD ABOVE 0`}</text>
      <text x={50} y={g.gUp} textAnchor="end" dominantBaseline="middle" className={TICK}>{`+${g.tv.toFixed(1)}`}</text>
      <text x={50} y={CHART.gz} textAnchor="end" dominantBaseline="middle" className={TICK}>0</text>
      <text x={50} y={g.gDown} textAnchor="end" dominantBaseline="middle" className={TICK}>{`−${g.tv.toFixed(1)}`}</text>

      <text x={58} y={409} className={TITLE}>MINI-SECTORS · TIME WON</text>
      <text x={50} y={434} textAnchor="end" dominantBaseline="middle" fill={a.color} className="text-[10px] font-bold">{a.code}</text>
      <text x={50} y={462} textAnchor="end" dominantBaseline="middle" fill={b.color} className="text-[10px] font-bold">{b.code}</text>

      <polyline points={g.speedB} fill="none" stroke={b.color} strokeWidth={1.8} strokeLinejoin="round" />
      <polyline points={g.speedA} fill="none" stroke={a.color} strokeWidth={1.8} strokeLinejoin="round" />
      <polyline points={g.thrB} fill="none" stroke={b.color} strokeWidth={1.5} strokeLinejoin="round" />
      <polyline points={g.thrA} fill="none" stroke={a.color} strokeWidth={1.5} strokeLinejoin="round" />
      <path d={g.brakeA} fill={a.color} />
      <path d={g.brakeB} fill={b.color} />
      <polygon points={g.areaA} fill={a.color} fillOpacity={0.3} />
      <polygon points={g.areaB} fill={b.color} fillOpacity={0.3} />
      <path d={`M58 ${CHART.gz}H1186`} fill="none" stroke="rgba(255,255,255,0.35)" strokeWidth={1} />
      <polyline points={g.gapPts} fill="none" stroke="#ffffff" strokeWidth={1.8} strokeLinejoin="round" />
      <path d={`M58 ${CHART.mid}H1186`} fill="none" stroke="rgba(255,255,255,0.35)" strokeWidth={1} />
    </>
  );
});

interface Props {
  payload: GhostLapPayload;
  fA: number;
  fB: number;
  fLead: number;
  gapSigned: number;
  decided: DecidedMiniSectors;
}

export function LapDistanceChart({ payload, fA, fB, fLead, gapSigned, decided }: Props) {
  const { driver_a: a, driver_b: b, mini_sectors: minis } = payload;
  const range = useMemo(() => gapRange(payload.gap), [payload.gap]);

  const slots = useMemo(() => {
    const mm = maxMargin(minis);
    return minis.map((m, j) => ({
      slot: rectPath(miniSlotRect(j)),
      bar: rectPath(miniBarRect(j, m.winner, m.margin, mm)),
    }));
  }, [minis]);

  let undecidedPath = "";
  let barsA = "";
  let barsB = "";
  minis.forEach((m, j) => {
    if (!decided.mask[j]) undecidedPath += slots[j].slot;
    else if (m.winner === "a") barsA += slots[j].bar;
    else barsB += slots[j].bar;
  });
  const cur = currentMiniSector(fLead);
  const curBox = decided.mask[cur] ? "" : slots[cur]?.slot ?? "";

  const xA = chartX(fA);
  const xB = chartX(fB);
  const xL = chartX(fLead);

  const corners = payload.track.corners;
  const label =
    `Speed, throttle, brake, gap and mini-sector traces for ${a.code} and ${b.code} by lap distance. ` +
    `${decided.tallyA} mini-sectors to ${a.code}, ${decided.tallyB} to ${b.code} so far.`;

  return (
    <div className="relative w-full" style={{ aspectRatio: `${CHART.w} / ${CHART.h}` }}>
      <svg
        viewBox={`0 0 ${CHART.w} ${CHART.h}`}
        role="img"
        aria-label={label}
        className="absolute inset-0 block h-full w-full"
      >
        <StaticLayer payload={payload} />

        <path d={undecidedPath} fill="rgba(255,255,255,0.05)" />
        <path d={barsA} fill={a.color} />
        <path d={barsB} fill={b.color} />
        <path d={curBox} fill="none" stroke="#ffffff" strokeWidth={1.5} />

        <path d={vline(xB)} fill="none" stroke={b.color} strokeWidth={1.5} />
        <path d={vline(xA)} fill="none" stroke={a.color} strokeWidth={1.5} />
        <circle cx={xB} cy={speedY(valueAt(b.speed, fB))} r={5} fill={b.color} stroke="#1a1a1a" strokeWidth={2} />
        <circle cx={xA} cy={speedY(valueAt(a.speed, fA))} r={5} fill={a.color} stroke="#1a1a1a" strokeWidth={2} />
        <circle cx={xB} cy={throttleY(valueAt(b.throttle, fB))} r={4} fill={b.color} stroke="#1a1a1a" strokeWidth={2} />
        <circle cx={xA} cy={throttleY(valueAt(a.throttle, fA))} r={4} fill={a.color} stroke="#1a1a1a" strokeWidth={2} />
        <circle cx={xL} cy={gapY(gapSigned, range)} r={5} fill="#ffffff" stroke="#1a1a1a" strokeWidth={2} />
      </svg>

      {/* Corner numbers as HTML so they stay legible when the SVG scales down. */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        {corners.map((c, i) => (
          <span
            key={`${c.label}-${c.fraction}`}
            className={
              "absolute -translate-x-1/2 -translate-y-1/2 bg-[#1a1a1a] px-0.5 text-[10px] font-medium text-white/60 " +
              (i % 2 === 1 ? "max-sm:hidden" : "")
            }
            style={{ left: `${((chartX(c.fraction) / CHART.w) * 100).toFixed(2)}%`, top: "98%" }}
          >
            {c.label}
          </span>
        ))}
        <div className="absolute right-[1.17%] top-[81%] -translate-y-1/2 text-[11px] font-bold tracking-[0.08em] text-white/60 max-sm:hidden">
          DECIDED <span style={{ color: a.color }}>{a.code} {decided.tallyA}</span> ·{" "}
          <span style={{ color: b.color }}>{b.code} {decided.tallyB}</span>
        </div>
      </div>
    </div>
  );
}
