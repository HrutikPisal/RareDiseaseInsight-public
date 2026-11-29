/** Map FastAPI error JSON bodies to user-visible messages. */

export function formatApiErrorDetail(data: unknown): string {
  if (!data || typeof data !== "object") return "";
  const detail = (data as { detail?: unknown }).detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (first && typeof first === "object" && "msg" in first) {
      return String((first as { msg?: string }).msg ?? "");
    }
  }
  return "";
}

export function apiErrorMessage(data: unknown, fallback: string, status: number): string {
  return formatApiErrorDetail(data) || `${fallback} (${status})`;
}
