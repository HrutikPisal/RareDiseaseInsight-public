/** Normalize unsupported claim snippets for banner/footer display. */

export const MIN_MEANINGFUL_CLAIM_CHARS = 20;
export const MIN_MEANINGFUL_CLAIM_WORDS = 4;
export const DEFAULT_CLAIM_PREVIEW_MAX = 140;
export const BANNER_CLAIM_EXAMPLE_LIMIT = 2;
export const FOOTER_CLAIM_EXAMPLE_LIMIT = 5;

const CHUNK_CITE = /\[CHUNK:[^\]]+\]/gi;
const HEADING_LINE = /^#+\s*/;

export function normalizeClaimText(raw: string): string {
  let t = raw.replace(CHUNK_CITE, " ").replace(/\*\*/g, "");
  t = t.replace(HEADING_LINE, "");
  const dashSplit = t.match(/^(.{0,120}?)\s+-\s+(.+)$/);
  if (dashSplit && dashSplit[2]?.trim()) {
    t = dashSplit[2];
  }
  t = t.replace(/^[\s\-–—*•]+/, "").replace(/\s+/g, " ").trim();
  if (/^#+\s/.test(raw.trim()) && /[\-–—]\s*$/.test(t)) {
    return "";
  }
  return t;
}

export function isMeaningfulClaim(text: string): boolean {
  const t = normalizeClaimText(text);
  if (!t) return false;
  if (/^[\.\-–—\u2026\s]+$/.test(t)) return false;
  if (!/[a-zA-Z]/.test(t)) return false;
  const words = t.split(/\s+/).filter(Boolean);
  if (t.length >= MIN_MEANINGFUL_CLAIM_CHARS) return true;
  if (words.length >= MIN_MEANINGFUL_CLAIM_WORDS) return true;
  return false;
}

export function formatClaimPreview(
  text: string,
  maxLen: number = DEFAULT_CLAIM_PREVIEW_MAX
): string {
  const t = normalizeClaimText(text);
  if (!t) return "";
  if (t.length <= maxLen) return t;
  const slice = t.slice(0, maxLen);
  const lastSpace = slice.lastIndexOf(" ");
  const cut = lastSpace > maxLen * 0.5 ? slice.slice(0, lastSpace) : slice;
  return `${cut.trim()}…`;
}

export function countMeaningfulClaims(claims: string[]): number {
  return claims.filter(isMeaningfulClaim).length;
}

export function pickClaimExamples(
  claims: string[],
  limit: number,
  skip = 0
): string[] {
  const out: string[] = [];
  for (const raw of claims) {
    if (!isMeaningfulClaim(raw)) continue;
    const preview = formatClaimPreview(raw);
    if (!preview) continue;
    if (skip > 0) {
      skip -= 1;
      continue;
    }
    if (!out.includes(preview)) out.push(preview);
    if (out.length >= limit) break;
  }
  return out;
}

/** Highest-priority risk flag for banner copy (first match wins). */
export const RISK_FLAG_PRIORITY = [
  "claim_source_mismatch",
  "uncited_medical_claims",
  "high_hallucination_rate",
  "high_trust_violation",
  "investigational_presented_as_established",
  "guideline_conflict",
  "internal_contradiction",
  "treatment_status_misclassified",
  "missing_urgency_language",
  "low_retrieval_confidence",
  "missing_citations",
] as const;

export const RISK_FLAG_USER_MESSAGES: Record<string, string> = {
  missing_citations: "The answer did not cite any of the retrieved sources.",
  high_hallucination_rate:
    "Several citations may not support the statements they were attached to.",
  uncited_medical_claims:
    "Some medical statements were not tied to a citation.",
  high_trust_violation:
    "A high-stakes claim was not backed by a high-trust source in context.",
  claim_source_mismatch:
    "One or more cited statements did not match the text in the linked source chunks.",
  low_retrieval_confidence:
    "Retrieval confidence was low when this answer was generated.",
  investigational_presented_as_established:
    "Investigational therapies may have been described like established standard care.",
  guideline_conflict:
    "Treatment guidance may conflict with higher-trust registry sources in context.",
  internal_contradiction:
    "The answer described the same therapy inconsistently in different sections.",
  treatment_status_misclassified:
    "Therapy status (investigational vs established) may have been misclassified.",
  missing_urgency_language:
    "Acute or transplant-related topics were discussed without urgent-care context.",
};

export function primaryRiskFlag(
  verificationFlags: string[] | undefined
): string | null {
  const set = new Set(verificationFlags ?? []);
  for (const id of RISK_FLAG_PRIORITY) {
    if (set.has(id)) return id;
  }
  return null;
}

export function riskFlagsForBanner(
  verificationFlags: string[] | undefined
): string[] {
  return (verificationFlags ?? []).filter((f) => f in RISK_FLAG_USER_MESSAGES);
}
