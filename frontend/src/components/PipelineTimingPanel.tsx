"use client";

import type { AgentRunMetric, QuerySyncResponse } from "@/services/api";

interface Props {
  result: QuerySyncResponse;
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${ms} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

export default function PipelineTimingPanel({ result }: Props) {
  const metrics = result.agent_metrics ?? [];
  const totalMs = result.pipeline_duration_ms;
  if (!metrics.length && totalMs == null) return null;

  const sorted = [...metrics].sort((a, b) => b.duration_ms - a.duration_ms);

  return (
    <div className="font-mono text-[11px] text-slate-soft mb-3.5 bg-paper-dim/60 border border-line rounded-lg px-3 py-2.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {totalMs != null && (
          <span>
            Pipeline{" "}
            <span className="text-ink font-medium">{formatMs(totalMs)}</span>
          </span>
        )}
        {result.crag_corrective_loops != null && result.crag_corrective_loops > 0 && (
          <span>CRAG loops {result.crag_corrective_loops}</span>
        )}
        {result.crag_confidence != null && (
          <span>
            CRAG conf {(result.crag_confidence * 100).toFixed(0)}%
          </span>
        )}
      </div>
      {sorted.length > 0 && (
        <ul className="mt-2 space-y-0.5">
          {sorted.slice(0, 8).map((m: AgentRunMetric) => (
            <li key={m.agent} className="flex justify-between gap-2">
              <span>
                {m.agent}
                {m.skipped ? " (skipped)" : ""}
              </span>
              <span className="text-ink shrink-0">{formatMs(m.duration_ms)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
