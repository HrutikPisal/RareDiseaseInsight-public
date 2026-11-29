"use client";

import { FormEvent, useState } from "react";
import TrialCard from "@/components/TrialCard";
import DiseaseCatalogSearch from "@/components/DiseaseCatalogSearch";
import { TopBar, View, Hero } from "@/components/ui";
import { fetchTrials, type TrialsResponse } from "@/services/api";

export default function TrialsPage() {
  const [disease, setDisease] = useState("");
  const [result, setResult] = useState<TrialsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadTrials = async (name: string) => {
    if (!name.trim()) return;
    setLoading(true);
    setError("");
    try {
      const data = await fetchTrials(name.trim());
      setResult(data);
    } catch {
      setError("Failed to load trials. Is the API running on port 8000?");
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    loadTrials(disease);
  };

  return (
    <>
      <TopBar
        title="Trials on file"
        subtitle="catalog diseases — stored trials plus live ClinicalTrials.gov"
      />
      <View>
        <Hero
          title="Trials on file"
          lede="Trials for the selected disease from the local store when available, with live ClinicalTrials.gov fallback for catalog diseases. Eligibility fit is not calculated on this page."
        />

        <form onSubmit={handleSubmit} className="mt-6 flex flex-wrap gap-2.5 max-w-xl">
          <div className="flex-1 min-w-[220px]">
            <DiseaseCatalogSearch
              value={disease}
              onChange={setDisease}
              disabled={loading}
              placeholder="Search disease for trials"
            />
          </div>
          <button
            type="submit"
            disabled={loading || !disease.trim()}
            className="self-end bg-ink text-white px-5 py-2 rounded-lg text-sm font-semibold hover:bg-[#26324a] disabled:opacity-60"
          >
            {loading ? "Loading..." : "Load trials"}
          </button>
        </form>

        {error && <p className="text-danger text-sm mt-4">{error}</p>}

        {result && (
          <div className="mt-7">
            <p className="text-sm text-slate mb-4">
              {result.message}{" "}
              {result.resolved_name && (
                <span>
                  Resolved: <strong className="text-ink">{result.resolved_name}</strong>
                </span>
              )}
            </p>
            {result.trials.length === 0 ? (
              <p className="text-slate-soft text-sm">No trials found.</p>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {result.trials.map((trial) => (
                  <TrialCard key={trial.nct_id || trial.title} trial={trial} />
                ))}
              </div>
            )}
          </div>
        )}
      </View>
    </>
  );
}
