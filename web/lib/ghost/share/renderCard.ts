/** Thin Canvas 2D drawing of the share card; all numbers come from cardModel. */

import type { CardModel, FrameState } from "./cardModel";

const RED = "#E8002D";
const DIM = "rgba(255,255,255,0.72)";
const DIMMER = "rgba(255,255,255,0.62)";

function setSpacing(ctx: CanvasRenderingContext2D, px: number) {
  (ctx as unknown as { letterSpacing?: string }).letterSpacing = `${px}px`;
}

function font(ctx: CanvasRenderingContext2D, weight: number, size: number, family: string) {
  ctx.font = `${weight} ${size}px ${family}`;
}

function polyline(ctx: CanvasRenderingContext2D, pts: { x: number; y: number }[]) {
  if (pts.length === 0) return;
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
  ctx.stroke();
}

export function renderCard(
  ctx: CanvasRenderingContext2D,
  model: CardModel,
  frame: FrameState,
  fontFamily: string,
): void {
  const { w, h, layout: L, fonts: F } = model;
  const S = 8 / 3;
  ctx.save();
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  setSpacing(ctx, 0);

  // Background + faint grid.
  ctx.fillStyle = "#111111";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(255,255,255,0.035)";
  ctx.lineWidth = 1;
  const g = 27 * S;
  ctx.beginPath();
  for (let x = 0; x <= w; x += g) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, h);
  }
  for (let y = 0; y <= h; y += g) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(w, y + 0.5);
  }
  ctx.stroke();

  const left = L.padX;
  const innerW = w - 2 * L.padX;

  // Progress bar.
  ctx.fillStyle = "rgba(255,255,255,0.2)";
  ctx.fillRect(left, L.progressY, innerW, L.progressH);
  ctx.fillStyle = RED;
  ctx.fillRect(left, L.progressY, innerW * frame.progress, L.progressH);

  // Wordmark + chip.
  font(ctx, 700, F.wordmark, fontFamily);
  setSpacing(ctx, 0.22 * F.wordmark);
  ctx.fillStyle = "#ffffff";
  ctx.fillText("DRIVER DNA", left, L.wordmarkY);
  const wmW = ctx.measureText("DRIVER DNA").width;
  font(ctx, 700, F.chip, fontFamily);
  setSpacing(ctx, 0.14 * F.chip);
  const chipText = "GHOST LAP";
  const chipTextW = ctx.measureText(chipText).width;
  const chipX = left + wmW + 10 * S;
  const padX = 7 * S;
  const padY = 3 * S;
  ctx.fillStyle = RED;
  ctx.fillRect(chipX, L.wordmarkY - F.wordmark + 2, chipTextW + 2 * padX, F.chip + 2 * padY);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(chipText, chipX + padX, L.wordmarkY - F.wordmark + 2 + padY + F.chip * 0.86);

  // Names.
  font(ctx, 700, F.name, fontFamily);
  setSpacing(ctx, -0.01 * F.name);
  ctx.fillStyle = model.a.color;
  ctx.fillText(model.a.last.toUpperCase(), left, L.nameAY);
  font(ctx, 500, F.vs, fontFamily);
  setSpacing(ctx, 0);
  ctx.fillStyle = DIM;
  ctx.fillText("vs", left, L.vsY);
  const vsW = ctx.measureText("vs").width;
  font(ctx, 700, F.name, fontFamily);
  setSpacing(ctx, -0.01 * F.name);
  ctx.fillStyle = model.b.color;
  ctx.fillText(model.b.last.toUpperCase(), left + vsW + 10 * S, L.nameBY);

  font(ctx, 400, F.subtitle, fontFamily);
  setSpacing(ctx, 0);
  ctx.fillStyle = DIM;
  ctx.fillText(model.subtitle, left, L.subtitleY);

  // Map.
  const xs = model.xs;
  const ys = model.ys;
  const track = xs.map((x, i) => ({ x, y: ys[i] }));
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.strokeStyle = "#2a2a2a";
  ctx.lineWidth = 11 * S;
  polyline(ctx, track);
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = 1.5 * S;
  polyline(ctx, track);
  ctx.lineWidth = 4.5 * S;
  model.segments.forEach((seg, i) => {
    if (!frame.decided[i]) return;
    ctx.strokeStyle = seg.color;
    polyline(ctx, seg.points);
  });
  ctx.lineCap = "butt";
  ctx.strokeStyle = RED;
  ctx.lineWidth = 3 * S;
  ctx.beginPath();
  ctx.moveTo(model.startTick.x1, model.startTick.y1);
  ctx.lineTo(model.startTick.x2, model.startTick.y2);
  ctx.stroke();

  ctx.lineCap = "round";
  ctx.lineWidth = 5 * S;
  ctx.globalAlpha = 0.5;
  ctx.strokeStyle = model.b.color;
  polyline(ctx, frame.trailB);
  ctx.strokeStyle = model.a.color;
  polyline(ctx, frame.trailA);
  ctx.globalAlpha = 1;

  const dot = (p: { x: number; y: number }, color: string) => {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6 * S, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2 * S;
    ctx.strokeStyle = "#111111";
    ctx.stroke();
  };
  dot(frame.dotB, model.b.color);
  dot(frame.dotA, model.a.color);

  const tag = (p: { x: number; y: number }, code: string, color: string, below: boolean) => {
    font(ctx, 700, F.tag, fontFamily);
    setSpacing(ctx, 0.06 * F.tag);
    const tw = ctx.measureText(code).width + 8 * S;
    const th = F.tag + 2 * S + 4 * S;
    const x = below ? p.x - 8 * S - tw : p.x + 7 * S;
    const y = below ? p.y + 6 * S : p.y - 7 * S - th;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, tw, th);
    ctx.fillStyle = "#111111";
    ctx.fillText(code, x + 4 * S, y + th - 3.5 * S);
  };
  tag(frame.dotB, model.b.code, model.b.color, frame.tagBelowB);
  tag(frame.dotA, model.a.code, model.a.color, false);

  // Gap number + suffix.
  font(ctx, 700, F.gap, fontFamily);
  setSpacing(ctx, -0.02 * F.gap);
  ctx.fillStyle = "#ffffff";
  ctx.fillText(frame.gapText, left, L.gapY);
  const gw = ctx.measureText(frame.gapText).width;
  font(ctx, 700, F.gapSuffix, fontFamily);
  setSpacing(ctx, 0);
  ctx.fillStyle = DIM;
  ctx.fillText("s", left + gw + 6 * S, L.gapY);

  // Leader line + metres.
  font(ctx, 700, F.lead, fontFamily);
  setSpacing(ctx, 0.14 * F.lead);
  ctx.fillStyle = frame.leadColor;
  const leadText = frame.leadLine.toUpperCase();
  ctx.fillText(leadText, left, L.leadY);
  if (frame.meters) {
    const lw = ctx.measureText(leadText).width;
    ctx.fillStyle = DIM;
    ctx.fillText(frame.meters.toUpperCase(), left + lw + 10 * S, L.leadY);
  }

  // Speed bars.
  const colCode = 40 * S;
  const colVal = 82 * S;
  const barX = left + colCode + 10 * S;
  const barW = innerW - colCode - colVal - 20 * S;
  frame.speeds.forEach((sp, i) => {
    const y = L.speedY[i];
    font(ctx, 700, F.speedCode, fontFamily);
    setSpacing(ctx, 0.06 * F.speedCode);
    ctx.fillStyle = sp.color;
    ctx.fillText(sp.code, left, y);
    ctx.fillStyle = "rgba(255,255,255,0.12)";
    ctx.fillRect(barX, y - 8 * S - 1, barW, 8 * S);
    ctx.fillStyle = sp.color;
    ctx.fillRect(barX, y - 8 * S - 1, (barW * sp.widthPct) / 100, 8 * S);
    font(ctx, 700, F.speedValue, fontFamily);
    setSpacing(ctx, 0);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "right";
    ctx.fillText(`${sp.kmh} km/h`, left + innerW, y);
    ctx.textAlign = "left";
  });

  // Lap times + delta.
  ctx.fillStyle = "rgba(255,255,255,0.18)";
  ctx.fillRect(left, L.ruleY, innerW, 2);
  const colW = (innerW - 2 * 8 * S) / 3;
  const cols = [
    ...frame.times.map((t) => ({
      label: t.code,
      labelColor: t.color,
      value: t.text,
      valueColor: t.done ? "#ffffff" : DIMMER,
    })),
    { label: "DELTA", labelColor: DIMMER, value: frame.delta, valueColor: "#ffffff" },
  ];
  cols.forEach((c, i) => {
    const x = left + i * (colW + 8 * S);
    font(ctx, 700, F.timeLabel, fontFamily);
    setSpacing(ctx, 0.14 * F.timeLabel);
    ctx.fillStyle = c.labelColor;
    ctx.fillText(c.label, x, L.timesLabelY);
    font(ctx, 700, F.timeValue, fontFamily);
    setSpacing(ctx, 0);
    ctx.fillStyle = c.valueColor;
    ctx.fillText(c.value, x, L.timesValueY);
  });

  // Footer.
  font(ctx, 400, F.footer, fontFamily);
  setSpacing(ctx, 0.14 * F.footer);
  ctx.fillStyle = DIMMER;
  ctx.fillText(model.host.toUpperCase(), left, L.footerY);
  ctx.textAlign = "right";
  ctx.fillText(model.footerRight.toUpperCase(), left + innerW, L.footerY);

  ctx.restore();
}
