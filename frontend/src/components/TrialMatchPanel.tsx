"use client";

import { useMemo, useState } from "react";
import TrialCard from "@/components/TrialCard";
import type { TrialMatch } from "@/services/api";

interface Props {
  trials: TrialMatch[];
}

const COMPLETED_STATUSES = new Set([
  "completed",
  "terminated",
  "withdrawn",
  "suspended",
]);

function isCompleted(trial: TrialMatch): boolean {
  const status = (trial.status || "").toLowerCase().trim();
  return COMPLETED_STATUSES.has(status) || trial.fit_label === "completed";
}

function isRecruiting(trial: TrialMatch): boolean {
  const status = (trial.status || "").toLowerCase();
  return status.includes("recruiting") || status === "enrolling by invitation";
}

export default function TrialMatchPanel({ trials }: Props) {
  const [showCompleted, setShowCompleted] = useState(false);

  const { active, completed } = useMemo(() => {
    const activeList: TrialMatch[] = [];
    const completedList: TrialMatch[] = [];
    for (const t of trials) {
      if (isCompleted(t)) completedList.push(t);
      else activeList.push(t);
    }
    activeList.sort((a, b) => {
      const ra = isRecruiting(a) ? 1 : 0;
      const rb = isRecruiting(b) ? 1 : 0;
      if (rb !== ra) return rb - ra;
      return (b.match_score ?? 0) - (a.match_score ?? 0);
    });
    return { active: activeList, completed: completedList };
  }, [trials]);

  const display = showCompleted ? [...active, ...completed] : active;
  if (!trials.length) return null;

  return (
    <div className="bg-surface border border-line rounded-[10px] p-5 shadow-card">
      <div className="font-mono text-[10.5px] tracking-wider uppercase text-slate mb-1">
        Clinical trial matches
      </div>
      <p className="text-xs text-slate-soft mb-4">
        Recruiting and open trials shown first. Fit scores use age and eligibility
        when patient details are available — not an enrollment guarantee.
      </p>
      {completed.length > 0 && (
        <button
          type="button"
          onClick={() => setShowCompleted((v) => !v)}
          className="text-xs text-accent hover:underline mb-3"
        >
          {showCompleted
            ? "Hide completed trials"
            : `Show ${completed.length} completed / closed trial(s)`}
        </button>
      )}
      {!display.length ? (
        <p className="text-sm text-slate">
          No actively recruiting trials in this list.{" "}
          {completed.length > 0 && !showCompleted && (
            <button
              type="button"
              className="text-accent hover:underline"
              onClick={() => setShowCompleted(true)}
            >
              View closed trials
            </button>
          )}
        </p>
      ) : (
        <div className="flex flex-col gap-3">
          {display.map((trial) => (
            <TrialCard key={trial.nct_id || trial.title} trial={trial} />
          ))}
        </div>
      )}
    </div>
  );
}
