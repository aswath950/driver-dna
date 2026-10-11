/** View-model helpers for the Broadcast view (tower rows, lap clock, sector grid). */

import { formatGap, formatLapTime } from "./format";
import { replayState, sectorCells, valueAt, type SectorCell } from "./replay";
import type { GhostDriver, GhostLapPayload } from "./types";

export interface TowerRow {
  pos: 1 | 2;
  code: string;
  color: string;
  /** Rounded km/h. */
  speed: number;
  /** "Leader" for P1, "+0.123" for P2. */
  gap: string;
}

export interface TowerModel {
  /** Whole metres between the cars; null when the lap length is unknown. */
  onTrackM: number | null;
  rows: [TowerRow, TowerRow];
}

export type SectorTone = "pending" | "best" | "slow";

export interface SectorCellModel {
  /** "—" until passed, else seconds to 3 dp. */
  text: string;
  tone: SectorTone;
  /** Bold white only when both drivers have passed and this one is faster. */
  bold: boolean;
}

export interface SectorRowModel {
  code: string;
  color: string;
  cells: [SectorCellModel, SectorCellModel, SectorCellModel];
}

export interface BroadcastModel {
  tower: TowerModel;
  /** Leader's elapsed time, capped at the leader's lap time. */
  clock: string;
  sectors: [SectorRowModel, SectorRowModel];
}

type Driver = Pick<GhostDriver, "code" | "color" | "speed">;

export function towerModel(payload: GhostLapPayload, tau: number): TowerModel {
  const s = replayState(payload, tau);
  const lead: Driver = s.leader === "a" ? payload.driver_a : payload.driver_b;
  const trail: Driver = s.leader === "a" ? payload.driver_b : payload.driver_a;
  return {
    onTrackM: s.gapM == null ? null : Math.round(s.gapM),
    rows: [
      { pos: 1, code: lead.code, color: lead.color, speed: Math.round(valueAt(lead.speed, s.fLead)), gap: "Leader" },
      {
        pos: 2,
        code: trail.code,
        color: trail.color,
        speed: Math.round(valueAt(trail.speed, s.fTrail)),
        gap: `+${formatGap(s.gapS)}`,
      },
    ],
  };
}

export function sectorCellModel(cell: SectorCell): SectorCellModel {
  if (!cell.passed || cell.time == null) return { text: "—", tone: "pending", bold: false };
  return {
    text: cell.time.toFixed(3),
    tone: cell.best ? "best" : "slow",
    bold: cell.best && cell.delta != null,
  };
}

function sectorRow(
  me: GhostDriver,
  other: GhostDriver,
  fMe: number,
  fOther: number,
  fractions: readonly [number, number],
): SectorRowModel {
  const c = sectorCells(me, other, fMe, fOther, fractions);
  return {
    code: me.code,
    color: me.color,
    cells: [sectorCellModel(c[0]), sectorCellModel(c[1]), sectorCellModel(c[2])],
  };
}

export function broadcastModel(payload: GhostLapPayload, tau: number): BroadcastModel {
  const s = replayState(payload, tau);
  const lead = s.leader === "a" ? payload.driver_a : payload.driver_b;
  return {
    tower: towerModel(payload, tau),
    clock: formatLapTime(Math.min(Math.max(tau, 0), lead.lap_time)),
    sectors: [
      sectorRow(payload.driver_a, payload.driver_b, s.fA, s.fB, payload.sector_fractions),
      sectorRow(payload.driver_b, payload.driver_a, s.fB, s.fA, payload.sector_fractions),
    ],
  };
}
