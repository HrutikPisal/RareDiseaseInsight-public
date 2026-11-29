"use client";

import type { QuerySyncResponse } from "@/services/api";

interface Props {
  result: QuerySyncResponse;
}

export default function AnswerCoverageBanner({ result }: Props) {
  if (result.llm_error === "crag_abstain") return null;
  const tier = result.catalog_tier;
  if (tier !== "catalog" && result.retrieval_mode !== "live") return null;

  const thin = (result.verification_flags ?? []).includes("thin_evidence");
  const docs = result.doc_count ?? 0;

  return (
    <div className="mb-4 flex items-start gap-2.5 bg-amber-soft border border-[#b8842a3d] rounded-[10px] px-4 py-3">
      <p className="text-[13px] text-amber">
        <span className="font-semibold">Live retrieval mode.</span> This disease is covered from
        live PubMed and registry connectors{docs > 0 ? ` (${docs} source chunks)` : ""}, not the
        offline seed corpus.
        {thin && " Source count was low — treat details as preliminary and verify independently."}
      </p>
    </div>
  );
}
