import { memo, useMemo, type ReactNode } from "react";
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

const LANE_FILL = "M58 30h1128v140h-1128zM58 198h1128v50h-1128zM58 272h1128v28h-1128zM58 322h1128v70h-1128zM58 418h1128v60h-1128z";

const vline = (x: number) => `M${x.toFixed(1)} ${CHART.spTop}V${CHART.msBot}`;

/** Everything that does not change per frame. */
const StaticLayer = memo(function StaticLayer({ payload }: { payload: GhostLapPayload }) {
  const { driver_a: a, driver_b: b, sector_fractions: sf } = payload;
  const g = useMemo(() => {
    const range = gapRange(payload.gap);
    const gapPts = polylinePoints(payload.gap, (v) => gapY(v, range));
    // Area fills are split at zero so A-ahead tints above the axis and B-ahead below it.
    const areaA = polylinePoints(payload.gap, (v) => gapY(Math.max(0, v), range));
    const areaB = polylinePoints(payload.gap, (v) => gapY(Math.min(0, v), range));
    const closed = (pts: string) => `${CHART.x0},${CHART.gz} ${pts} ${CHART.x1},${CHART.gz}`;
    return {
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

  const range = gapRange(payload.gap);
  const tv = gapTickValue(range);
  const label =
    `Speed, throttle, brake, gap and mini-sector traces for ${a.code} and ${b.code} by lap distance. ` +
    `${decided.tallyA} mini-sectors to ${a.code}, ${decided.tallyB} to ${b.code} so far.`;

  // Corner numbers: skip any that would collide with the previous shown one.
  const allCorners = payload.track.corners;
  const corners = useMemo(() => {
    const out: typeof allCorners = [];
    let lastX = -Infinity;
    for (const c of allCorners) {
      const x = chartX(c.fraction);
      if (x - lastX >= MIN_CORNER_GAP) {
        out.push(c);
        lastX = x;
      }
    }
    return out;
  }, [allCorners]);

  const sf = payload.sector_fractions;

  return (
    <div className="max-w-full overflow-x-auto overflow-y-hidden">
      <div className="relative w-full min-w-[640px]" style={{ aspectRatio: `${CHART.w} / ${CHART.h}` }}>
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

        {/* All text is HTML so it keeps its size when the chart scales. */}
        <div aria-hidden="true" className="pointer-events-none absolute inset-0">
          <Txt x={58} y={15} kind="title">SPEED KM/H</Txt>
          <Txt x={chartX(sf[0] / 2)} y={15} kind="title" align="center">S1</Txt>
          <Txt x={chartX((sf[0] + sf[1]) / 2)} y={15} kind="title" align="center">S2</Txt>
          <Txt x={chartX((sf[1] + 1) / 2)} y={15} kind="title" align="center">S3</Txt>
          {[300, 200, 100].map((v) => (
            <Txt key={v} x={50} y={speedY(v)} kind="tick" align="right">{v}</Txt>
          ))}

          <Txt x={58} y={184} kind="title">THROTTLE %</Txt>
          <Txt x={50} y={CHART.thTop} kind="tick" align="right">100</Txt>
          <Txt x={50} y={CHART.thBot} kind="tick" align="right">0</Txt>

          <Txt x={58} y={261} kind="title">BRAKE</Txt>
          <Txt x={50} y={(CHART.bandA[0] + CHART.bandA[1]) / 2} kind="code" align="right" color={a.color}>{a.code}</Txt>
          <Txt x={50} y={(CHART.bandB[0] + CHART.bandB[1]) / 2} kind="code" align="right" color={b.color}>{b.code}</Txt>

          <Txt x={58} y={310} kind="title">{`GAP S · ${a.code} AHEAD ABOVE 0`}</Txt>
          <Txt x={50} y={gapY(tv, range)} kind="tick" align="right">{`+${tv.toFixed(1)}`}</Txt>
          <Txt x={50} y={CHART.gz} kind="tick" align="right">0</Txt>
          <Txt x={50} y={gapY(-tv, range)} kind="tick" align="right">{`−${tv.toFixed(1)}`}</Txt>

          <Txt x={58} y={405} kind="title">MINI-SECTORS · TIME WON</Txt>
          <Txt x={CHART.x1} y={405} kind="title" align="right">
            DECIDED <span style={{ color: a.color }}>{a.code} {decided.tallyA}</span> ·{" "}
            <span style={{ color: b.color }}>{b.code} {decided.tallyB}</span>
          </Txt>
          <Txt x={50} y={434} kind="code" align="right" color={a.color}>{a.code}</Txt>
          <Txt x={50} y={462} kind="code" align="right" color={b.color}>{b.code}</Txt>

          {corners.map((c) => (
            <Txt key={`${c.label}-${c.fraction}`} x={chartX(c.fraction)} y={490} kind="corner" align="center">
              {c.label}
            </Txt>
          ))}
        </div>
      </div>
    </div>
  );
}

/** Minimum spacing (viewBox units, about 16 px at the 640 px minimum width) between corner numbers. */
const MIN_CORNER_GAP = 30;

const KIND_CLASS = {
  title: "text-[11px] font-bold tracking-[0.12em] text-white/60",
  tick: "text-[10px] text-white/50",
  code: "text-[10px] font-bold",
  corner: "bg-[#1a1a1a] px-0.5 text-[10px] font-medium text-white/60",
} as const;

const ALIGN_TX = { left: "0", center: "-50%", right: "-100%" } as const;

/** Single-line HTML label placed at a chart (viewBox) coordinate, vertically centred on y. */
function Txt({
  x,
  y,
  kind,
  align = "left",
  color,
  children,
}: {
  x: number;
  y: number;
  kind: keyof typeof KIND_CLASS;
  align?: keyof typeof ALIGN_TX;
  color?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={`absolute whitespace-nowrap leading-none ${KIND_CLASS[kind]}`}
      style={{
        left: `${((x / CHART.w) * 100).toFixed(2)}%`,
        top: `${((y / CHART.h) * 100).toFixed(2)}%`,
        transform: `translate(${ALIGN_TX[align]}, -50%)`,
        color,
      }}
    >
      {children}
    </span>
  );
}
