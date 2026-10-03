"use client";

import { useEffect, useRef, useState } from "react";
import { Card } from "@/components/ui/Card";
import { StatPill } from "@/components/ui/StatPill";
import { MODEL_METRICS_REFRESH_EVENT } from "@/components/SidebarClient";
import { apiClient, type EventOut, type SessionOut, type GpScheduleItem } from "@/lib/api-client";
import { env } from "@/lib/env";
import { problemDetail, readSSE } from "@/lib/sse";

const YEARS = [2026, 2025, 2024, 2023];

const SESSION_OPTIONS: { value: string; label: string }[] = [
  { value: "",    label: "All Sessions" },
  { value: "R",   label: "R — Race" },
  { value: "Q",   label: "Q — Qualifying" },
  { value: "S",   label: "S — Sprint" },
  { value: "SQ",  label: "SQ — Sprint Qualifying" },
  { value: "FP1", label: "FP1 — Free Practice 1" },
  { value: "FP2", label: "FP2 — Free Practice 2" },
  { value: "FP3", label: "FP3 — Free Practice 3" },
];

interface EventOption {
  id: number;
  name: string;
  round: number;
}

const TOKEN_STORAGE_KEY = "dna_pipeline_admin_token";

/** Result of the Verify button; `ok: null` while the check is in flight. */
interface TokenCheck {
  ok: boolean | null;
  message: string;
}

// sessionStorage can throw (storage disabled, sandboxed iframes) — never let
// that take the page down.
function loadToken(): string {
  try {
    return window.sessionStorage.getItem(TOKEN_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function saveToken(token: string) {
  try {
    if (token) window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    else window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

/**
 * Run one admin pipeline job (POST + X-Admin-Token) and stream its output.
 *
 * `EventSource` can't send headers, so the stream is read via fetch. The job is
 * killed server-side when the stream closes, so it is aborted on unmount and
 * the tab warns before unloading while a job is running.
 */
function usePipelineJob(base: string, token: string) {
  const [logs, setLogs] = useState("");
  const [running, setRunning] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (!running) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [running]);

  /** Resolves true only when the job finished with exit code 0. */
  async function start(path: string, params?: URLSearchParams): Promise<boolean> {
    const ac = new AbortController();
    abortRef.current = ac;
    setLogs("");
    setRunning(true);
    const append = (line: string) => setLogs((prev) => prev + line + "\n");
    const result = { exitCode: null as number | null };
    try {
      const qs = params ? `?${params}` : "";
      const res = await fetch(`${base}/api/v1/pipeline/${path}${qs}`, {
        method: "POST",
        headers: { "X-Admin-Token": token },
        signal: ac.signal,
      });
      if (!res.ok) {
        append(`[error] ${res.status}: ${await problemDetail(res)}`);
        return false;
      }
      await readSSE(res, (frame) => {
        append(frame.data);
        const m = /^\[done\] exit_code=(-?\d+)/.exec(frame.data);
        if (m) result.exitCode = Number(m[1]);
      });
      if (result.exitCode === null) append("[error] stream ended before the job reported [done]");
      else if (result.exitCode !== 0) append(`[failed] job exited with code ${result.exitCode}`);
      return result.exitCode === 0;
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) append(`[error] ${String(e)}`);
      return false;
    } finally {
      setRunning(false);
    }
  }

  return { logs, running, start };
}

function FetchTelemetryPanel({ base, token }: { base: string; token: string }) {
  const [year, setYear] = useState(YEARS[0]);
  const [events, setEvents] = useState<EventOut[]>([]);
  const [eventId, setEventId] = useState<number | null>(null);
  const [sessions, setSessions] = useState<SessionOut[]>([]);
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [eventsLoading, setEventsLoading] = useState(false);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const job = usePipelineJob(base, token);

  const SELECT_CLASS =
    "border border-white/20 bg-[var(--bg-2)] px-3 py-2 text-sm text-white focus:outline-none disabled:opacity-40";
  const BTN_CLASS =
    "px-4 py-2 text-sm font-semibold bg-[var(--f1-red)] text-white hover:opacity-90 disabled:opacity-40 disabled:cursor-not-allowed transition-opacity";

  // Load events (with real GP names) when year changes
  useEffect(() => {
    setEvents([]);
    setEventId(null);
    setSessions([]);
    setSessionId(null);
    setStatus(null);
    setEventsLoading(true);
    Promise.all([
      apiClient.events(year),
      apiClient.gpSchedule(year).catch((): GpScheduleItem[] => []),
    ])
      .then(([page, schedule]) => {
        const nameByRound = new Map(schedule.map((gp) => [gp.round, gp.name]));
        const enriched = page.data.map((ev) => ({
          ...ev,
          name: nameByRound.get(ev.round) ?? ev.name,
        }));
        setEvents(enriched);
      })
      .catch(() => {})
      .finally(() => setEventsLoading(false));
  }, [year]);

  // Load sessions when event changes
  useEffect(() => {
    if (!eventId) return;
    setSessions([]);
    setSessionId(null);
    setStatus(null);
    setSessionsLoading(true);
    apiClient.sessions(eventId)
      .then(setSessions)
      .catch(() => {})
      .finally(() => setSessionsLoading(false));
  }, [eventId]);

  function loadStatus(id: number) {
    fetch(`${base}/api/v1/pipeline/telemetry-status?session_id=${id}`)
      .then((r) => r.json())
      .then((d) => setStatus(
        d.fetched_at
          ? `Cached at ${d.fetched_at.slice(0, 19).replace("T", " ")}`
          : "Not cached",
      ))
      .catch(() => setStatus(null));
  }

  // Auto-check cache status when session is selected
  useEffect(() => {
    if (!sessionId) { setStatus(null); return; }
    loadStatus(sessionId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, base]);

  async function runFetch() {
    if (!sessionId) return;
    setStatus(null);
    const id = sessionId;
    await job.start("fetch-telemetry", new URLSearchParams({ session_id: String(id) }));
    loadStatus(id);
  }

  const gpDisabled = eventsLoading || events.length === 0;
  const sessionDisabled = !eventId || sessionsLoading || sessions.length === 0;

  return (
    <>
      <div className="flex flex-wrap items-end gap-3">
        {/* Year */}
        <div className="flex flex-col gap-1">
          <label className="text-xs uppercase tracking-widest text-white/50">Year</label>
          <select
            value={year}
            onChange={(e) => setYear(Number(e.target.value))}
            className={SELECT_CLASS}
          >
            {YEARS.map((y) => (
              <option key={y} value={y}>{y}</option>
            ))}
          </select>
        </div>

        {/* Grand Prix */}
        <div className="flex flex-col gap-1 min-w-[260px]">
          <label className="text-xs uppercase tracking-widest text-white/50">
            Grand Prix
            {eventsLoading && <span className="ml-2 text-white/30">Loading…</span>}
          </label>
          <select
            value={eventId ?? ""}
            onChange={(e) => setEventId(Number(e.target.value))}
            disabled={gpDisabled}
            className={SELECT_CLASS}
          >
            <option value="">{eventsLoading ? "Loading…" : "Select GP"}</option>
            {events.map((ev) => (
              <option key={ev.id} value={ev.id}>{ev.name}</option>
            ))}
          </select>
          {!eventsLoading && events.length === 0 && (
            <p className="mt-1 text-xs text-white/40">
              No {year} sessions in database — hydrate them with Download Dataset first.
            </p>
          )}
        </div>

        {/* Session */}
        <div className="flex flex-col gap-1">
          <label className="text-xs uppercase tracking-widest text-white/50">
            Session
            {sessionsLoading && <span className="ml-2 text-white/30">Loading…</span>}
          </label>
          <select
            value={sessionId ?? ""}
            onChange={(e) => setSessionId(Number(e.target.value))}
            disabled={sessionDisabled}
            className={SELECT_CLASS}
          >
            <option value="">{sessionsLoading ? "Loading…" : "Select Session"}</option>
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.type}{s.date_start ? ` (${s.date_start.slice(0, 10)})` : ""}
              </option>
            ))}
          </select>
        </div>

        {/* Fetch button */}
        <button
          onClick={runFetch}
          disabled={job.running || !sessionId || !token}
          className={BTN_CLASS}
        >
          {job.running ? "Fetching…" : "▶ Fetch Telemetry"}
        </button>

        {/* Cache status badge */}
        {status && (
          <span className={`text-xs ${status.startsWith("Cached") ? "text-green-400" : "text-white/40"}`}>
            {status}
          </span>
        )}
      </div>
      <LogBox logs={job.logs} />
    </>
  );
}

interface Stats {
  dataset_rows: number;
  drivers: number;
  laps: number;
  last_updated: string | null;
}

function LogBox({ logs }: { logs: string }) {
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [logs]);
  return (
    <pre
      ref={ref}
      className="mt-3 h-48 overflow-y-auto bg-black/60 px-3 py-2 text-xs text-white/80 whitespace-pre-wrap"
    >
      {logs || <span className="text-white/30">Output will appear here…</span>}
    </pre>
  );
}

export default function PipelinePage() {
  const [stats, setStats] = useState<Stats | null>(null);

  // Hydrate controls
  const [year, setYear] = useState(2026);
  const [events, setEvents] = useState<EventOption[]>([]);
  const [eventsLoading, setEventsLoading] = useState(false);
  const [gp, setGp] = useState("");
  const [session, setSession] = useState("R");

  const base = env.NEXT_PUBLIC_API_BASE;

  // Admin token for the job routes (the backend's PIPELINE_ADMIN_TOKEN). Kept
  // in sessionStorage, i.e. for this tab only, never in the bundle.
  const [token, setToken] = useState("");
  useEffect(() => setToken(loadToken()), []);
  function updateToken(value: string) {
    setToken(value);
    saveToken(value);
    setTokenCheck(null);
  }

  // "Verify" asks the backend whether the token matches, without starting a job.
  const [tokenCheck, setTokenCheck] = useState<TokenCheck | null>(null);
  const checkSeq = useRef(0);
  async function verifyToken() {
    const seq = ++checkSeq.current;
    setTokenCheck({ ok: null, message: "Checking…" });
    let result: TokenCheck;
    try {
      const res = await fetch(`${base}/api/v1/pipeline/verify-token`, {
        headers: { "X-Admin-Token": token },
      });
      if (res.status === 204) result = { ok: true, message: "Token matches." };
      else if (res.status === 401)
        result = { ok: false, message: "Token doesn't match the backend's PIPELINE_ADMIN_TOKEN." };
      else if (res.status === 404)
        result = {
          ok: false,
          message: "The backend has no PIPELINE_ADMIN_TOKEN set, so pipeline jobs are off.",
        };
      else result = { ok: false, message: `${res.status}: ${await problemDetail(res)}` };
    } catch {
      result = { ok: false, message: `Couldn't reach the backend at ${base}.` };
    }
    if (seq === checkSeq.current) setTokenCheck(result); // ignore a check the user has since superseded
  }

  const hydrateJob = usePipelineJob(base, token);
  const trainJob = usePipelineJob(base, token);

  function refreshStats() {
    fetch(`${base}/api/v1/pipeline/stats`)
      .then((r) => r.json())
      .then(setStats)
      .catch(() => null);
  }

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(refreshStats, [base]);

  // Load GP schedule from OpenF1 whenever year changes
  useEffect(() => {
    setEventsLoading(true);
    setGp("");
    fetch(`${base}/api/v1/pipeline/gp-schedule?year=${year}`)
      .then((r) => {
        if (!r.ok) throw new Error(`${r.status}`);
        return r.json();
      })
      .then((list: EventOption[]) => {
        setEvents(list);
        setGp(list[0]?.name ?? "");
      })
      .catch(() => setEvents([]))
      .finally(() => setEventsLoading(false));
  }, [base, year]);

  async function runHydrate() {
    if (!gp) return;
    const params = new URLSearchParams({ year: String(year), gp });
    if (session) params.set("session", session);
    await hydrateJob.start("hydrate", params);
    refreshStats();
  }

  async function runTrain() {
    await trainJob.start("train");
    refreshStats();
    window.dispatchEvent(new CustomEvent(MODEL_METRICS_REFRESH_EVENT));
  }

  const SELECT_CLASS =
    "border border-white/20 bg-[var(--bg-2)] px-3 py-2 text-sm text-white focus:outline-none disabled:opacity-40";
  const BTN_CLASS =
    "px-4 py-2 text-sm font-semibold bg-[var(--f1-red)] text-white hover:opacity-90 disabled:opacity-40 disabled:cursor-not-allowed transition-opacity";

  return (
    <div className="flex flex-col gap-6">
      <h2 className="text-xl font-bold tracking-tight">⚙️ Pipeline &amp; Training</h2>

      <Card>
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1 min-w-[260px]">
            <label
              htmlFor="pipeline-admin-token"
              className="text-xs uppercase tracking-widest text-white/50"
            >
              Admin token
            </label>
            <input
              id="pipeline-admin-token"
              type="password"
              autoComplete="off"
              value={token}
              onChange={(e) => updateToken(e.target.value)}
              placeholder="PIPELINE_ADMIN_TOKEN"
              className={SELECT_CLASS}
            />
          </div>
          <button
            type="button"
            onClick={verifyToken}
            disabled={!token || tokenCheck?.ok === null}
            className="border border-white/20 px-4 py-2 text-sm font-semibold text-white hover:border-white/50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            Verify
          </button>
          {tokenCheck && (
            <p
              role="status"
              className={`text-sm ${
                tokenCheck.ok === null
                  ? "text-white/50"
                  : tokenCheck.ok
                    ? "text-green-400"
                    : "text-red-400"
              }`}
            >
              {tokenCheck.ok === true ? "✓ " : tokenCheck.ok === false ? "✗ " : ""}
              {tokenCheck.message}
            </p>
          )}
          <p className="max-w-md text-xs text-white/40">
            Hydrate, Fetch Telemetry and Train need the backend&apos;s PIPELINE_ADMIN_TOKEN.
            It is kept for this tab only. Leaving the page stops a running job.
          </p>
        </div>
      </Card>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <StatPill label="Dataset rows" value={stats ? stats.dataset_rows.toLocaleString() : "—"} />
        <StatPill label="Drivers" value={stats ? String(stats.drivers) : "—"} />
        <StatPill label="Sessions" value={stats ? String(stats.laps) : "—"} />
        <StatPill
          label="Last updated"
          value={stats?.last_updated ? stats.last_updated.slice(0, 10) : "—"}
        />
      </div>

      {/* Hydrate */}
      <section>
        <h3 className="mb-3 text-base font-semibold">📥 Download Dataset</h3>
        <Card>
          <div className="flex flex-wrap items-end gap-3">
            <div className="flex flex-col gap-1">
              <label className="text-xs uppercase tracking-widest text-white/50">Year</label>
              <select
                value={year}
                onChange={(e) => setYear(Number(e.target.value))}
                className={SELECT_CLASS}
              >
                {YEARS.map((y) => (
                  <option key={y} value={y}>{y}</option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1 min-w-[260px]">
              <label className="text-xs uppercase tracking-widest text-white/50">
                Grand Prix
                {eventsLoading && <span className="ml-2 text-white/30">Loading…</span>}
              </label>
              <select
                value={gp}
                onChange={(e) => setGp(e.target.value)}
                disabled={eventsLoading || events.length === 0}
                className={`${SELECT_CLASS} w-full`}
              >
                {events.length === 0 && !eventsLoading && (
                  <option value="">No events found</option>
                )}
                {events.map((ev) => (
                  <option key={ev.round} value={ev.name}>
                    R{ev.round} — {ev.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label className="text-xs uppercase tracking-widest text-white/50">Session</label>
              <select
                value={session}
                onChange={(e) => setSession(e.target.value)}
                className={SELECT_CLASS}
              >
                {SESSION_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>

            <button
              onClick={runHydrate}
              disabled={hydrateJob.running || !gp || eventsLoading || !token}
              className={BTN_CLASS}
            >
              {hydrateJob.running ? "Running…" : "▶ Hydrate"}
            </button>
          </div>

          <LogBox logs={hydrateJob.logs} />
        </Card>
      </section>

      {/* Fetch Telemetry */}
      <section>
        <h3 className="mb-3 text-base font-semibold">📡 Fetch Telemetry</h3>
        <Card>
          <p className="mb-3 text-sm text-white/60">
            Pre-download all car telemetry for a session so compare charts load instantly
            from the database instead of calling OpenF1 on every request.
          </p>
          <FetchTelemetryPanel base={base} token={token} />
        </Card>
      </section>

      {/* Train */}
      <section>
        <h3 className="mb-3 text-base font-semibold">🧠 Train Model</h3>
        <Card>
          <button
            onClick={runTrain}
            disabled={trainJob.running || !token}
            className={BTN_CLASS}
          >
            {trainJob.running ? "Training…" : "▶ Train"}
          </button>

          <LogBox logs={trainJob.logs} />
        </Card>
      </section>
    </div>
  );
}
