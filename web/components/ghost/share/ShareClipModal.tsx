"use client";

import { useEffect, useId, useRef } from "react";
import type { GhostLapPayload } from "@/lib/ghost/types";
import { SharePanel } from "./SharePanel";

interface Props {
  open: boolean;
  onClose: () => void;
  payload: GhostLapPayload;
  sessionLabel: string;
}

/**
 * Share dialog: live 9:16 card preview with video / image download. The panel
 * is mounted only while open, so closing stops every loop and recording.
 */
export function ShareClipModal({ open, onClose, payload, sessionLabel }: Props) {
  const titleId = useId();
  const closeRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        onCloseRef.current();
      } else if (e.key === "Tab") {
        // Keep focus inside the dialog.
        const items = Array.from(
          dialogRef.current?.querySelectorAll<HTMLElement>("button:not([disabled])") ?? [],
        );
        if (items.length === 0) {
          e.preventDefault();
          return;
        }
        const first = items[0];
        const last = items[items.length - 1];
        const active = document.activeElement;
        if (!dialogRef.current?.contains(active)) {
          e.preventDefault();
          first.focus();
        } else if (e.shiftKey && active === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && active === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus();
    };
  }, [open]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 grid place-items-center bg-black/70 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="max-h-[calc(100dvh-2rem)] w-full max-w-md overflow-y-auto border-2 border-[var(--f1-red)] bg-[var(--bg-2)] p-5 shadow-[4px_4px_0_var(--f1-red)]"
      >
        <div className="flex items-start justify-between gap-4">
          <h2 id={titleId} className="text-lg font-bold">
            Share clip
          </h2>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="grid h-11 w-11 place-items-center border-2 border-white/40 text-xl leading-none text-white hover:border-white"
          >
            ×
          </button>
        </div>
        <p className="mt-1 text-sm text-white/60">
          {payload.driver_a.last_name} vs {payload.driver_b.last_name} · {sessionLabel}
        </p>
        <SharePanel payload={payload} sessionLabel={sessionLabel} />
      </div>
    </div>
  );
}
