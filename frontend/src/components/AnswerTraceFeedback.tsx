"use client";

import { useState } from "react";
import { submitTraceFeedback } from "@/services/api";

interface Props {
  traceId?: string | null;
}

export default function AnswerTraceFeedback({ traceId }: Props) {
  const [status, setStatus] = useState<"idle" | "sent" | "error">("idle");

  if (!traceId) return null;

  const send = async (positive: boolean) => {
    setStatus("idle");
    try {
      await submitTraceFeedback({ trace_id: traceId, positive });
      setStatus("sent");
    } catch {
      setStatus("error");
    }
  };

  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate">
      <span>Was this helpful?</span>
      <button
        type="button"
        onClick={() => send(true)}
        className="px-2 py-1 rounded border border-line hover:bg-paper-dim"
        disabled={status === "sent"}
      >
        Yes
      </button>
      <button
        type="button"
        onClick={() => send(false)}
        className="px-2 py-1 rounded border border-line hover:bg-paper-dim"
        disabled={status === "sent"}
      >
        No
      </button>
      {status === "sent" && <span className="text-accent">Thanks — recorded.</span>}
      {status === "error" && (
        <span className="text-amber">Feedback unavailable (Langfuse not configured).</span>
      )}
    </div>
  );
}
