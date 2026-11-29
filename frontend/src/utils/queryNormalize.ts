/** Mirror backend normalize_user_query for consistent API payloads. */

const UNICODE_WS = /[\u00a0\u1680\u2000-\u200b\u202f\u205f\u3000\t\n\r\f\v]+/g;

export function normalizeQueryForApi(raw: string): string {
  return raw.replace(UNICODE_WS, " ").replace(/\s+/g, " ").trim();
}
