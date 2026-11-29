"use client";

import type { QuerySyncResponse } from "@/services/api";

interface Props {
  result: QuerySyncResponse;
}

export default function DiseaseMatchCard({ result }: Props) {
  const name = result.disease_name;
  if (!name) return null;

  // match_score from the backend is a vector distance (0 = exact match, larger = worse),
  // not a similarity fraction — invert it so higher always reads as a better match.
  const scorePct =
    result.match_score != null
      ? Math.round((1 / (1 + result.match_score)) * 100)
      : null;

  const glyph = name
    .split(/\s+/)
    .slice(0, 2)
    .map((w) => w[0])
    .join("");

  return (
    <div className="flex gap-3.5 p-4 px-[18px] bg-surface border border-line rounded-[10px] shadow-card">
      <div className="w-11 h-11 rounded-lg bg-paper-dim flex items-center justify-center shrink-0 font-display text-lg font-semibold text-accent">
        {glyph}
      </div>
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="font-display text-[17px] font-semibold">{name}</h2>
          {result.is_seed_disease && (
            <span className="font-mono text-[10px] bg-accent-soft text-accent px-2 py-0.5 rounded-full">
              Seed corpus
            </span>
          )}
          {result.status === "not_found" && (
            <span className="font-mono text-[10px] bg-amber-soft text-amber px-2 py-0.5 rounded-full">
              Not found
            </span>
          )}
        </div>
        {result.synonyms && (
          <p className="text-[12.5px] text-slate mt-1.5 leading-relaxed">
            Synonyms: {result.synonyms}
          </p>
        )}
        <div className="font-mono text-[11px] text-slate mt-1 flex flex-wrap gap-x-3 gap-y-0.5">
          {result.match_method && (
            <span>Match: {result.match_method.replace(/_/g, " ")}</span>
          )}
          {scorePct != null && (
            <span
              title="Similarity to the disease index entry—not clinical accuracy of the answer."
            >
              Index match · {scorePct}%
            </span>
          )}
          {result.query_route && (
            <span title="How the question was classified for retrieval and synthesis">
              Query type: {result.query_route.replace(/_/g, " ")}
            </span>
          )}
        </div>
        {result.is_seed_disease &&
          result.qdrant_sources?.length === 0 &&
          (result.pubmed_sources?.length ?? 0) > 0 && (
            <p className="mt-2.5 text-xs text-amber bg-amber-soft border border-[#b8842a3d] rounded-lg px-3 py-2">
              Corpus embed in progress — using live PubMed for this query.
            </p>
          )}
      </div>
    </div>
  );
}
