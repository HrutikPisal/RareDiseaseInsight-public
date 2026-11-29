"use client";

import { FormEvent, useEffect, useState } from "react";
import { TopBar, View, Hero } from "@/components/ui";
import { fetchRecentTraces, type RecentTrace } from "@/services/api";

const KEY_STORAGE = "rdi_admin_key";

export default function AdminTracesPage() {
  const [adminKey, setAdminKey] = useState("");
  const [traces, setTraces] = useState<RecentTrace[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let stored = "";
    try {
      stored = sessionStorage.getItem(KEY_STORAGE) ?? "";
    } catch {
      stored = "";
    }
    if (stored) setAdminKey(stored);
    loadTraces(stored);
    // Load once on open so a missing key shows the API error instead of a blank page.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadTraces = async (key: string) => {
    setLoading(true);
    setError("");
    try {
      const data = await fetchRecentTraces(key);
      setTraces(data.traces ?? []);
    } catch (err) {
      setTraces([]);
      setError(err instanceof Error ? err.message : "Could not load traces");
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const key = adminKey.trim();
    if (!key) return;
    try {
      sessionStorage.setItem(KEY_STORAGE, key);
    } catch {
      /* ignore */
    }
    loadTraces(key);
  };

  return (
    <>
      <TopBar title="Admin traces" subtitle="requires an admin key" />
      <View>
        <Hero
          title="Recent traces"
          lede="Enter the admin API key for this session. It stays in this browser tab and is not stored in the app."
        />

        <form onSubmit={handleSubmit} className="mt-6 flex flex-wrap gap-2.5 max-w-lg">
          <label htmlFor="admin-key" className="sr-only">
            Admin API key
          </label>
          <input
            id="admin-key"
            type="password"
            autoComplete="off"
            value={adminKey}
            onChange={(event) => setAdminKey(event.target.value)}
            placeholder="Admin API key"
            className="flex-1 min-w-[220px] border border-line bg-surface rounded-lg px-3 py-2 text-sm text-ink"
          />
          <button
            type="submit"
            disabled={loading || !adminKey.trim()}
            className="bg-ink text-white px-5 py-2 rounded-lg text-sm font-semibold hover:bg-[#26324a] disabled:opacity-60"
          >
            {loading ? "Loading..." : "Load traces"}
          </button>
        </form>

        {error && (
          <p
            role="alert"
            className="mt-4 text-sm text-danger bg-danger-soft border border-[#b3452f3d] rounded-lg px-4 py-3 max-w-lg"
          >
            {error}
          </p>
        )}

        {!error && !loading && traces.length === 0 && (
          <p className="mt-6 text-sm text-slate-soft">No traces loaded.</p>
        )}

        {traces.length > 0 && (
          <ul className="mt-6 flex flex-col gap-2.5 max-w-3xl">
            {traces.map((trace) => (
              <li
                key={trace.trace_id}
                className="bg-surface border border-line rounded-[10px] px-4 py-3"
              >
                <p className="text-sm text-ink">{trace.question}</p>
                <p className="mt-1 font-mono text-[11px] text-slate">
                  {trace.query_route || "unknown route"} · {trace.status}
                  {trace.duration_ms != null ? ` · ${trace.duration_ms} ms` : ""}
                </p>
              </li>
            ))}
          </ul>
        )}
      </View>
    </>
  );
}
