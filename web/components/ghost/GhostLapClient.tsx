"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import clsx from "clsx";
import { ClientApiError, apiClient } from "@/lib/api-client";
import { sessionLabel as buildSessionLabel } from "@/lib/ghost/format";
import { ghostSearch } from "@/lib/ghost/params";
import type { GhostLapPayload, GhostPickerDriver, ViewId } from "@/lib/ghost/types";
import { Button } from "@/components/ui/Button";
import { BroadcastView } from "./views/BroadcastView";
import { CockpitAnalystView } from "./views/CockpitAnalystView";
import { StoryView } from "./views/StoryView";
import { ShareClipModal } from "./share/ShareClipModal";

interface Props {
  sessionId: number;
  drivers: GhostPickerDriver[];
  initialA: number;
  initialB: number;
  initialView: ViewId;
}

type Load =
  | { status: "loading" }
  | { status: "ready"; payload: GhostLapPayload }
  | { status: "error"; message: string };

const VIEWS: { id: ViewId; label: string }[] = [
  { id: "broadcast", label: "Broadcast" },
  { id: "cockpit", label: "Cockpit + Analyst" },
  { id: "story", label: "Story" },
];

const SELECT_CLASS =
  "min-h-[44px] w-full border border-white/20 bg-[var(--bg-2)] px-3 py-2 text-sm text-white focus:outline-none";

const SLOW_MS = 1500;

function errorMessage(e: unknown): string {
  if (e instanceof ClientApiError) return e.detail ?? `Request failed (${e.status})`;
  return "Could not reach the server.";
}

export function GhostLapClient({ sessionId, drivers, initialA, initialB, initialView }: Props) {
  const [a, setA] = useState(initialA);
  const [b, setB] = useState(initialB);
  const [view, setView] = useState<ViewId>(initialView);
  const [load, setLoad] = useState<Load>({ status: "loading" });
  const [slow, setSlow] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [shareOpen, setShareOpen] = useState(false);

  // Keep the URL deep-linkable without a server round trip.
  useEffect(() => {
    const next = `${window.location.pathname}${ghostSearch(a, b, view)}`;
    if (next !== `${window.location.pathname}${window.location.search}`) {
      window.history.replaceState(null, "", next);
    }
  }, [a, b, view]);

  // Fetch the pair; the cleanup aborts so a slow stale response can never overwrite a newer one.
  useEffect(() => {
    if (a === b) return;
    const ctrl = new AbortController();
    setLoad({ status: "loading" });
    setSlow(false);
    const timer = window.setTimeout(() => setSlow(true), SLOW_MS);
    apiClient
      .ghostLap(sessionId, a, b, ctrl.signal)
      .then((payload) => {
        if (!ctrl.signal.aborted) setLoad({ status: "ready", payload });
      })
      .catch((e: unknown) => {
        if (!ctrl.signal.aborted) setLoad({ status: "error", message: errorMessage(e) });
      })
      .finally(() => window.clearTimeout(timer));
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
    };
  }, [sessionId, a, b, attempt]);

  const same = a === b;
  // Ignore a payload that belongs to a previous pair (the effect resets `load` one render late).
  const payload =
    !same && load.status === "ready" && load.payload.driver_a.driver_id === a && load.payload.driver_b.driver_id === b
      ? load.payload
      : null;
  const label = payload ? buildSessionLabel(payload.event_name, payload.year, payload.session_type) : "";

  const viewProps = payload ? { payload, sessionLabel: label } : null;
  const viewKey = `${a}-${b}-${view}`;

  return (
    <div className="flex flex-col gap-5">
      <header className="flex flex-col gap-2">
        <Link href={`/race/${sessionId}`} className="text-xs text-white/50 transition-colors hover:text-white/80">
          ← Race dashboard
        </Link>
        <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
          <div className="min-w-0">
            <h1 className="text-[clamp(26px,4vw,40px)] font-bold leading-[1.05]">
              {payload ? `${payload.driver_a.last_name} vs ${payload.driver_b.last_name}` : "Ghost lap replay"}
            </h1>
            <p className="mt-1 text-sm text-white/70">
              {payload ? `${label} · fastest laps` : "Two fastest laps, replayed together"}
            </p>
          </div>
          <Button type="button" onClick={() => setShareOpen(true)} disabled={!payload} className="min-h-[44px] disabled:opacity-40">
            Share clip
          </Button>
        </div>
      </header>

      <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
        <div className="flex min-w-[150px] flex-1 flex-col gap-1 sm:max-w-[260px]">
          <label htmlFor="ghost-driver-a" className="text-xs uppercase tracking-widest text-white/50">
            Driver A
          </label>
          <select id="ghost-driver-a" value={a} onChange={(e) => setA(Number(e.target.value))} className={SELECT_CLASS}>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>
                {d.code} — {d.full_name}
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          onClick={() => {
            setA(b);
            setB(a);
          }}
          aria-label="Swap drivers"
          className="grid h-11 w-11 shrink-0 place-items-center border-2 border-white/40 text-lg text-white hover:border-white"
        >
          <span aria-hidden="true">⇄</span>
        </button>

        <div className="flex min-w-[150px] flex-1 flex-col gap-1 sm:max-w-[260px]">
          <label htmlFor="ghost-driver-b" className="text-xs uppercase tracking-widest text-white/50">
            Driver B
          </label>
          <select id="ghost-driver-b" value={b} onChange={(e) => setB(Number(e.target.value))} className={SELECT_CLASS}>
            {drivers.map((d) => (
              <option key={d.id} value={d.id}>
                {d.code} — {d.full_name}
              </option>
            ))}
          </select>
        </div>

        <div role="group" aria-label="Replay view" className="flex flex-wrap gap-2">
          {VIEWS.map((v) => (
            <button
              key={v.id}
              type="button"
              aria-pressed={view === v.id}
              onClick={() => setView(v.id)}
              className={clsx(
                "min-h-[44px] border-2 px-3 text-sm font-semibold",
                view === v.id
                  ? "border-[var(--f1-red)] bg-[var(--f1-red)] text-white"
                  : "border-white/40 bg-transparent text-white hover:border-white",
              )}
            >
              {v.label}
            </button>
          ))}
        </div>
      </div>

      {same ? (
        <Message>Pick two different drivers</Message>
      ) : load.status === "loading" ? (
        <Message>
          <span role="status">
            Loading lap data…
            {slow && (
              <span className="mt-2 block text-xs normal-case tracking-normal text-white/50">
                Fetching telemetry from OpenF1 — the first load can take a few seconds
              </span>
            )}
          </span>
        </Message>
      ) : load.status === "error" ? (
        <Message>
          <div role="alert" className="flex flex-col items-center gap-3">
            <span className="normal-case tracking-normal text-white">{load.message}</span>
            <Button type="button" variant="ghost" onClick={() => setAttempt((n) => n + 1)} className="min-h-[44px]">
              Retry
            </Button>
          </div>
        </Message>
      ) : viewProps ? (
        view === "broadcast" ? (
          <BroadcastView key={viewKey} {...viewProps} />
        ) : view === "cockpit" ? (
          <CockpitAnalystView key={viewKey} {...viewProps} />
        ) : (
          <StoryView key={viewKey} {...viewProps} />
        )
      ) : null}

      {payload && (
        <ShareClipModal open={shareOpen} onClose={() => setShareOpen(false)} payload={payload} sessionLabel={label} />
      )}
    </div>
  );
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <div className="grid min-h-[240px] place-items-center border-2 border-[var(--f1-red)] bg-[var(--bg-2)] p-6 text-center text-sm uppercase tracking-[0.14em] text-white/70 shadow-[4px_4px_0_var(--f1-red)]">
      {children}
    </div>
  );
}
