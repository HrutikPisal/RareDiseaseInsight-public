"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import { TopBar, View, Hero } from "@/components/ui";
import DiseaseCatalogSearch from "@/components/DiseaseCatalogSearch";
import {
  addToWatchlist,
  fetchDigest,
  fetchSubscriptionsForEmail,
  triggerDigest,
  type DigestPayload,
} from "@/services/api";

const EMAIL_STORAGE_KEY = "rdi_watchlist_email";

function loadLocalEmail(): string {
  if (typeof window === "undefined") return "";
  try {
    return localStorage.getItem(EMAIL_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

function saveLocalEmail(email: string) {
  localStorage.setItem(EMAIL_STORAGE_KEY, email);
}

export default function WatchlistPage() {
  const [email, setEmail] = useState("");
  const [disease, setDisease] = useState("");
  const [subscriptions, setSubscriptions] = useState<string[]>([]);
  const [digestByDisease, setDigestByDisease] = useState<
    Record<string, DigestPayload | null>
  >({});
  const [loading, setLoading] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refreshSubscriptions = useCallback(async (forEmail: string) => {
    if (!forEmail.trim()) {
      setSubscriptions([]);
      return;
    }
    try {
      const res = await fetchSubscriptionsForEmail(forEmail.trim());
      setSubscriptions(res.diseases);
    } catch {
      setSubscriptions([]);
    }
  }, []);

  useEffect(() => {
    const storedEmail = loadLocalEmail();
    if (storedEmail) {
      setEmail(storedEmail);
      refreshSubscriptions(storedEmail);
    }
  }, [refreshSubscriptions]);

  const refreshDigest = useCallback(async (diseaseName: string) => {
    try {
      const res = await fetchDigest(diseaseName);
      setDigestByDisease((prev) => ({
        ...prev,
        [diseaseName]: res.digest,
      }));
    } catch {
      setDigestByDisease((prev) => ({ ...prev, [diseaseName]: null }));
    }
  }, []);

  useEffect(() => {
    subscriptions.forEach((d) => {
      refreshDigest(d);
    });
  }, [subscriptions, refreshDigest]);

  const handleSubscribe = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setMessage(null);
    if (!email.trim() || !disease.trim()) return;

    setLoading("subscribe");
    try {
      const result = await addToWatchlist(disease.trim(), email.trim());
      saveLocalEmail(email.trim());
      await refreshSubscriptions(email.trim());
      setMessage(`Subscribed to ${result.disease} research updates.`);
      setDisease("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Subscribe failed");
    } finally {
      setLoading(null);
    }
  };

  const handleGenerateDigest = async (diseaseName: string) => {
    setError(null);
    setMessage(null);
    setLoading(diseaseName);
    try {
      await triggerDigest(diseaseName, false);
      await refreshDigest(diseaseName);
      setMessage(`Digest generated for ${diseaseName}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Digest generation failed");
    } finally {
      setLoading(null);
    }
  };

  return (
    <>
      <TopBar
        title="Your watchlist"
        subtitle="weekly and daily digest subscriptions"
      />
      <View>
        <Hero
          title="Your watchlist"
          lede="Subscribe to research digests summarizing new literature and trial status changes for each disease below."
        />

        <form
          onSubmit={handleSubscribe}
          className="mt-6 bg-surface border border-line rounded-[10px] p-5 shadow-card space-y-4 max-w-lg"
        >
          <div>
            <label htmlFor="email" className="block text-xs text-slate mb-1">
              Email
            </label>
            <input
              id="email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full border border-line rounded-lg px-3.5 py-2 text-sm bg-paper-dim focus:outline-none focus:ring-1 focus:ring-accent"
              placeholder="you@example.com"
            />
          </div>
          <DiseaseCatalogSearch
            value={disease}
            onChange={setDisease}
            disabled={loading === "subscribe"}
            required
            showFeaturedChips
          />
          <button
            type="submit"
            disabled={loading === "subscribe"}
            className="bg-ink text-white px-5 py-2 rounded-lg text-sm font-semibold hover:bg-[#26324a] disabled:opacity-60"
          >
            {loading === "subscribe" ? "Subscribing..." : "Subscribe"}
          </button>
        </form>

        {message && (
          <p className="mt-4 text-sm text-accent bg-accent-soft border border-[#0f7a6c3d] rounded-lg px-4 py-2 max-w-lg">
            {message}
          </p>
        )}
        {error && (
          <p className="mt-4 text-sm text-danger bg-danger-soft border border-[#b3452f3d] rounded-lg px-4 py-2 max-w-lg">
            {error}
          </p>
        )}

        <div className="font-mono text-[10.5px] tracking-wider uppercase text-slate mt-9 mb-2">
          Your subscriptions
        </div>
        {subscriptions.length === 0 ? (
          <p className="text-slate-soft text-sm">No subscriptions yet.</p>
        ) : (
          <div className="flex flex-col gap-2.5">
            {subscriptions.map((d) => {
              const digest = digestByDisease[d];
              return (
                <div
                  key={d}
                  className="bg-surface border border-line rounded-[10px] p-4 px-[18px]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 mb-2">
                    <h3 className="font-display font-semibold text-[15px]">{d}</h3>
                    <button
                      type="button"
                      onClick={() => handleGenerateDigest(d)}
                      disabled={loading === d}
                      className="font-mono text-[10.5px] text-accent border border-line rounded-full px-2.5 py-1 hover:border-accent disabled:opacity-50"
                    >
                      {loading === d ? "Generating..." : "Generate digest now"}
                    </button>
                  </div>
                  {digest?.generated_at && (
                    <p className="text-xs text-slate-soft mb-2">
                      Last updated:{" "}
                      {new Date(digest.generated_at * 1000).toLocaleString()}
                      {digest.doc_count != null && ` · ${digest.doc_count} sources`}
                    </p>
                  )}
                  {digest?.new_since_last && digest.new_since_last.length > 0 && (
                    <ul className="text-xs text-amber bg-amber-soft border border-[#b8842a3d] rounded-lg px-3 py-2 mb-3 list-disc list-inside">
                      {digest.new_since_last.map((item) => (
                        <li key={item}>{item}</li>
                      ))}
                    </ul>
                  )}
                  {digest?.digest ? (
                    <p className="text-sm text-slate whitespace-pre-wrap leading-relaxed line-clamp-[12]">
                      {digest.digest}
                    </p>
                  ) : (
                    <p className="text-sm text-slate-soft">
                      No digest stored yet. Click generate to run the pipeline.
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </View>
    </>
  );
}
