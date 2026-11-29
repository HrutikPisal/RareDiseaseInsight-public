"use client";

import type { QuerySyncResponse } from "@/services/api";
import {
  BANNER_CLAIM_EXAMPLE_LIMIT,
  countMeaningfulClaims,
  FOOTER_CLAIM_EXAMPLE_LIMIT,
  pickClaimExamples,
  riskFlagsForBanner,
} from "@/utils/verificationClaimDisplay";

interface Props {
  result: QuerySyncResponse;
}

export default function EvidenceVerificationFooter({ result }: Props) {
  const flags = result.hallucination_flags ?? [];
  const verificationFlags = result.verification_flags ?? [];
  const unsupported = result.unsupported_claims ?? [];
  const hasMeta =
    result.llm_provider ||
    result.llm_error ||
    flags.length > 0 ||
    verificationFlags.length > 0 ||
    unsupported.length > 0 ||
    result.evidence_verification_skipped != null;

  const verificationSkipped =
    result.llm_error === "crag_abstain" ||
    result.evidence_verification_skipped === true ||
    result.verification_status === "skipped";

  const bannerWouldShowExamples =
    result.llm_error !== "crag_abstain" &&
    riskFlagsForBanner(verificationFlags).length > 0 &&
    pickClaimExamples(unsupported, BANNER_CLAIM_EXAMPLE_LIMIT).length > 0;

  const footerExamples = pickClaimExamples(
    unsupported,
    FOOTER_CLAIM_EXAMPLE_LIMIT,
    bannerWouldShowExamples ? BANNER_CLAIM_EXAMPLE_LIMIT : 0
  );

  const meaningfulCount = countMeaningfulClaims(unsupported);

  if (!hasMeta) return null;

  return (
    <div className="font-mono text-xs text-slate border-t border-line pt-4 mt-5 space-y-2">
      {result.llm_provider && (
        <p>
          Synthesized with{" "}
          <span className="font-medium text-ink">{result.llm_provider}</span>
        </p>
      )}
      {result.llm_error === "crag_abstain" && (
        <p className="text-slate">
          Low retrieval confidence — no fully cited synthesis was generated. Use
          sources and trial cards above to verify details.
        </p>
      )}
      {result.llm_error && result.llm_error !== "crag_abstain" && (
        <p className="text-danger">
          LLM error: {result.llm_error}. Check API keys in `.env`.
        </p>
      )}
      {(result.evidence_verification_skipped != null ||
        result.verification_status ||
        result.llm_error === "crag_abstain") && (
        <p>Evidence verification: {verificationSkipped ? "skipped" : "applied"}</p>
      )}
      {verificationFlags.length > 0 && (
        <p className="text-amber">Verification flags: {verificationFlags.join(", ")}</p>
      )}
      {unsupported.length > 0 && (
        <div className="text-amber bg-amber-soft border border-[#b8842a3d] rounded-lg px-3 py-2 font-body">
          <p className="font-medium mb-1 font-mono text-xs">
            Unsupported or removed claims
            {meaningfulCount > 0 && (
              <span className="font-normal text-slate">
                {" "}
                ({meaningfulCount} with displayable text)
              </span>
            )}
          </p>
          {bannerWouldShowExamples && footerExamples.length === 0 && (
            <p className="text-xs text-slate mb-1">
              See examples in the review banner above.
            </p>
          )}
          {footerExamples.length > 0 && (
            <ul className="list-disc list-inside space-y-0.5">
              {footerExamples.map((claim) => (
                <li key={claim}>{claim}</li>
              ))}
            </ul>
          )}
        </div>
      )}
      {flags.length > 0 && (
        <p className="text-amber">
          {flags.length} citation flag(s) — rate{" "}
          {((result.hallucination_rate ?? 0) * 100).toFixed(1)}%
        </p>
      )}
    </div>
  );
}
