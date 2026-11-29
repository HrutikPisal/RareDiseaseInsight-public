"use client";

interface PatientContext {
  age?: number | null;
  sex?: string | null;
  diagnosed_disease?: string | null;
  symptoms?: string[];
  current_treatment?: string[];
  disease_stage?: string | null;
  time_since_diagnosis?: string | null;
  concerns?: string[];
  source?: string;
}

interface Props {
  context: PatientContext | Record<string, unknown> | null | undefined;
}

function Chip({ label }: { label: string }) {
  return (
    <span className="inline-block bg-accent-soft text-accent text-xs px-2 py-0.5 rounded-full mr-1 mb-1">
      {label}
    </span>
  );
}

export default function PatientContextPanel({ context }: Props) {
  const ctx = context as PatientContext | null;
  if (!ctx || Object.keys(ctx).length === 0) return null;

  const hasContent =
    ctx.age != null ||
    ctx.sex ||
    ctx.diagnosed_disease ||
    (ctx.symptoms?.length ?? 0) > 0 ||
    (ctx.current_treatment?.length ?? 0) > 0 ||
    (ctx.concerns?.length ?? 0) > 0;

  if (!hasContent) return null;

  return (
    <div className="bg-surface border border-line rounded-[10px] p-5 shadow-card">
      <div className="font-mono text-[10.5px] tracking-wider uppercase text-slate mb-2">
        Patient context
      </div>
      <p className="text-xs text-slate-soft mb-3">
        Extracted from your question or uploaded document (session only).
      </p>
      <dl className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
        {ctx.age != null && (
          <div>
            <dt className="text-slate text-xs">Age</dt>
            <dd className="text-ink">{ctx.age}</dd>
          </div>
        )}
        {ctx.sex && (
          <div>
            <dt className="text-slate text-xs">Sex</dt>
            <dd className="text-ink capitalize">{ctx.sex}</dd>
          </div>
        )}
        {ctx.diagnosed_disease && (
          <div className="sm:col-span-2">
            <dt className="text-slate text-xs">Diagnosed disease</dt>
            <dd className="text-ink">{ctx.diagnosed_disease}</dd>
          </div>
        )}
      </dl>
      {(ctx.symptoms?.length ?? 0) > 0 && (
        <div className="mt-3">
          <p className="text-xs text-slate mb-1">Symptoms</p>
          {ctx.symptoms!.map((s) => (
            <Chip key={s} label={s} />
          ))}
        </div>
      )}
      {(ctx.current_treatment?.length ?? 0) > 0 && (
        <div className="mt-3">
          <p className="text-xs text-slate mb-1">Current treatment</p>
          {ctx.current_treatment!.map((t) => (
            <Chip key={t} label={t} />
          ))}
        </div>
      )}
      {(ctx.concerns?.length ?? 0) > 0 && (
        <div className="mt-3">
          <p className="text-xs text-slate mb-1">Concerns</p>
          {ctx.concerns!.map((c) => (
            <Chip key={c} label={c} />
          ))}
        </div>
      )}
    </div>
  );
}
