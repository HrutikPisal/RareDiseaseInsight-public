/** User-visible loading copy for query flows (env-overridable). */

export const QUERY_LOADING_RESEARCH =
  process.env.NEXT_PUBLIC_QUERY_LOADING_RESEARCH ??
  "Searching literature and synthesizing answer...";

export const QUERY_LOADING_PATIENT_SAFETY =
  process.env.NEXT_PUBLIC_QUERY_LOADING_PATIENT_SAFETY ??
  "Reviewing your message for urgent safety concerns...";
