"use client";

interface Trial {
  nct_id: string;
  title: string;
  status: string;
  phase: string;
  eligibility: string;
  locations: string[];
  url: string;
  match_score?: number;
  match_reasons?: string[];
  blockers?: string[];
  fit_label?: "likely_eligible" | "unclear" | "likely_ineligible" | "completed";
}

interface Props {
  trial: Trial;
}

const FIT_LABELS: Record<string, string> = {
  likely_eligible: "Likely eligible",
  unclear: "Unclear fit",
  likely_ineligible: "Likely ineligible",
  completed: "Not recruiting",
};

const FIT_BAR: Record<string, string> = {
  likely_eligible: "bg-gradient-to-r from-accent to-[#5fd8c4]",
  unclear: "bg-gradient-to-r from-amber to-[#e0b45f]",
  likely_ineligible: "bg-slate-soft",
  completed: "bg-slate-soft",
};

const STATUS_TONE: Record<string, string> = {
  RECRUITING: "bg-accent-soft text-accent",
  "ACTIVE, NOT RECRUITING": "bg-[#2f6f7a1a] text-[#2f6f7a]",
  COMPLETED: "bg-paper-dim text-slate",
  TERMINATED: "bg-danger-soft text-danger",
};

export default function TrialCard({ trial }: Props) {
  const statusTone =
    STATUS_TONE[trial.status?.toUpperCase()] || "bg-paper-dim text-slate";
  const fit = trial.fit_label || "unclear";
  const fitPct =
    typeof trial.match_score === "number"
      ? Math.round(trial.match_score * 100)
      : null;

  return (
    <div className="bg-surface border border-line rounded-[10px] p-4 px-[18px]">
      <div className="flex justify-between items-start gap-2.5">
        <span className="font-mono text-[10px] px-2 py-[3px] rounded-full bg-accent-soft text-accent font-semibold whitespace-nowrap">
          {trial.phase || "—"}
        </span>
        <span className="font-mono text-[10.5px] text-slate-soft">
          {trial.nct_id}
        </span>
      </div>

      <h3 className="font-display text-[15px] font-semibold mt-2.5 leading-snug">
        {trial.title}
      </h3>

      <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
        <span
          className={`font-mono text-[10px] px-2 py-0.5 rounded-full ${statusTone}`}
        >
          {trial.status}
        </span>
        {trial.fit_label && (
          <span className="font-mono text-[10px] text-slate">
            {FIT_LABELS[fit]}
          </span>
        )}
      </div>

      {fitPct != null && (
        <div className="mt-3.5">
          <div className="flex justify-between font-mono text-[10.5px] text-slate mb-1.5">
            <span>Eligibility fit</span>
            <span>{fitPct}%</span>
          </div>
          <div className="h-[5px] bg-paper-dim rounded-full overflow-hidden">
            <div
              className={`h-full rounded-full ${FIT_BAR[fit]}`}
              style={{ width: `${fitPct}%` }}
            />
          </div>
        </div>
      )}

      {(trial.match_reasons?.length ?? 0) > 0 && (
        <ul className="mt-3 text-xs text-accent list-none space-y-1">
          {trial.match_reasons!.map((r) => (
            <li key={r} className="flex gap-1.5">
              <span>✓</span>
              <span>{r}</span>
            </li>
          ))}
        </ul>
      )}

      {(trial.blockers?.length ?? 0) > 0 && (
        <ul className="mt-2 text-xs text-danger list-none space-y-1">
          {trial.blockers!.map((b) => (
            <li key={b} className="flex gap-1.5">
              <span>✕</span>
              <span>{b}</span>
            </li>
          ))}
        </ul>
      )}

      {trial.eligibility && (
        <p className="mt-3 text-xs text-slate line-clamp-2 leading-relaxed">
          {trial.eligibility}
        </p>
      )}

      {trial.locations?.length > 0 && (
        <div className="text-[11.5px] text-slate-soft mt-3 flex items-center gap-1.5">
          {trial.locations.slice(0, 3).join(" · ")}
          {trial.locations.length > 3 && ` · +${trial.locations.length - 3}`}
        </div>
      )}

      {trial.url && (
        <a
          href={trial.url}
          target="_blank"
          rel="noopener noreferrer"
          className="mt-3 inline-block text-xs text-accent hover:underline"
        >
          View on ClinicalTrials.gov →
        </a>
      )}
    </div>
  );
}
