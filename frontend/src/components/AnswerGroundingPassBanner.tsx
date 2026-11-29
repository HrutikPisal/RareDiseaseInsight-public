"use client";

import type { QuerySyncResponse } from "@/services/api";

interface Props {
  result: QuerySyncResponse;
}

export default function AnswerGroundingPassBanner({ result }: Props) {
  if (result.evidence_verification_skipped) return null;
  if (result.verification_status !== "pass") return null;

  return (
    <div className="mb-4 flex items-start gap-2.5 bg-[#e8f5ee] border border-[#2d6a4f3d] rounded-[10px] px-4 py-3">
      <svg
        className="w-[18px] h-[18px] text-[#2d6a4f] shrink-0 mt-0.5"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
      >
        <path d="M20 6 9 17l-5-5" />
      </svg>
      <div>
        <p className="text-sm font-semibold text-[#2d6a4f]">Grounded / evidence verified</p>
        <p className="text-[13px] text-[#2d6a4f]/90 mt-0.5">
          Automated checks on citations, guidelines, consistency, and safety
          passed for this answer. This is not a substitute for clinical
          judgment—confirm important decisions with primary sources and your
          care team.
        </p>
      </div>
    </div>
  );
}
