const DEFAULT_MS = Number(process.env.NEXT_PUBLIC_API_FETCH_TIMEOUT_MS ?? "90000");

export function apiFetchTimeoutMs(): number {
  return Number.isFinite(DEFAULT_MS) && DEFAULT_MS > 0 ? DEFAULT_MS : 90000;
}

export async function fetchWithTimeout(
  input: RequestInfo | URL,
  init?: RequestInit,
  timeoutMs: number = apiFetchTimeoutMs()
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request timed out after ${timeoutMs}ms`);
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}
