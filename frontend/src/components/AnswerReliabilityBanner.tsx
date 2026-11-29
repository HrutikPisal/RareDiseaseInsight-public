"use client";

import type { QuerySyncResponse } from "@/services/api";
import {
  BANNER_CLAIM_EXAMPLE_LIMIT,
  pickClaimExamples,
  primaryRiskFlag,
  RISK_FLAG_USER_MESSAGES,
  riskFlagsForBanner,
} from "@/utils/verificationClaimDisplay";

interface Props {
  result: QuerySyncResponse;
}

export default function AnswerReliabilityBanner({ result }: Props) {
  if (result.llm_error === "crag_abstain") return null;
  const riskFlags = riskFlagsForBanner(result.verification_flags);
  if (riskFlags.length === 0) return null;

  const top = primaryRiskFlag(result.verification_flags);
  const primaryLine =
    top && RISK_FLAG_USER_MESSAGES[top]
      ? RISK_FLAG_USER_MESSAGES[top]
      : "A grounding check flagged issues with this answer.";

  const unsupported = result.unsupported_claims ?? [];
  const examples = pickClaimExamples(unsupported, BANNER_CLAIM_EXAMPLE_LIMIT);
  const removedNote =
    unsupported.length > 0
      ? "Some sentences were removed from the answer because they did not match retrieved sources."
      : null;

  const verificationStatus = result.verification_status;

  return (
    <div className="mb-4 flex items-start gap-2.5 bg-danger-soft border border-[#b3452f3d] rounded-[10px] px-4 py-3">
      <svg
        className="w-[18px] h-[18px] text-danger shrink-0 mt-0.5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
      >
        <path d="M12 9v4M12 17h.01" />
        <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z" />
      </svg>
      <div>
        <p className="text-sm font-semibold text-danger">Review before use</p>
        <p className="text-[13px] text-danger/90 mt-0.5">{primaryLine}</p>
        {removedNote && (
          <p className="text-[13px] text-danger/85 mt-1">{removedNote}</p>
        )}
        <p className="text-[12px] text-danger/80 mt-1">
          Confirm important details against primary literature or a clinician before
          relying on this response.
        </p>
        {examples.length > 0 && (
          <div className="mt-2">
            <p className="text-[12px] font-medium text-danger/90">
              Examples of removed or unsupported wording
            </p>
            <ul className="text-[12px] text-danger/85 mt-1 list-disc pl-4 space-y-1">
              {examples.map((ex) => (
                <li key={ex}>{ex}</li>
              ))}
            </ul>
          </div>
        )}
        {verificationStatus && verificationStatus !== "skipped" && (
          <p className="text-[11px] text-danger/70 mt-2 font-mono">
            Evidence verification: {verificationStatus}
          </p>
        )}
      </div>
    </div>
  );
}
