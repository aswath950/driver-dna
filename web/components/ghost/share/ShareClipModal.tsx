"use client";

import { useEffect, useId, useRef } from "react";
import type { GhostLapPayload } from "@/lib/ghost/types";

interface Props {
  open: boolean;
  onClose: () => void;
  payload: GhostLapPayload;
  sessionLabel: string;
}

/**
 * Placeholder dialog; GL-7 replaces the body with the 9:16 share card. The
 * dialog behaviour (role, Esc, backdrop, focus in/out) is final.
 */
export function ShareClipModal({ open, onClose, payload, sessionLabel }: Props) {
  const titleId = useId();
  const closeRef = useRef<HTMLButtonElement>(null);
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
        // The close button is the only focusable control: keep focus inside the dialog.
        e.preventDefault();
        closeRef.current?.focus();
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
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="w-full max-w-md border-2 border-[var(--f1-red)] bg-[var(--bg-2)] p-5 shadow-[4px_4px_0_var(--f1-red)]"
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
        <p className="mt-6 text-center text-sm uppercase tracking-[0.14em] text-white/70">Coming soon</p>
      </div>
    </div>
  );
}
