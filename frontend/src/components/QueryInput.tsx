"use client";

import { FormEvent, useEffect, useState } from "react";
import {
  fetchSeedDiseases,
  queryStreamAPI,
  querySyncAPI,
  queryWithDocumentAPI,
  searchDiseases,
  type DiseaseSearchHit,
  type QuerySyncResponse,
  type SeedDisease,
} from "@/services/api";
import { normalizeQueryForApi } from "@/utils/queryNormalize";

interface Props {
  loading: boolean;
  onResult: (result: QuerySyncResponse, question: string) => void;
  setLoading: (loading: boolean) => void;
  onPipelineNode?: (node: string) => void;
  onQueryStart?: (opts: { patientMode: boolean }) => void;
}

export default function QueryInput({
  loading,
  onResult,
  setLoading,
  onPipelineNode,
  onQueryStart,
}: Props) {
  const [question, setQuestion] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [diseaseFilter, setDiseaseFilter] = useState("");
  const [seedDiseases, setSeedDiseases] = useState<SeedDisease[]>([]);
  const [selectedSeed, setSelectedSeed] = useState("");
  const [attachedFile, setAttachedFile] = useState<File | null>(null);
  const [patientMode, setPatientMode] = useState(false);
  const [seedError, setSeedError] = useState("");
  const [catalogSuggestions, setCatalogSuggestions] = useState<DiseaseSearchHit[]>([]);

  useEffect(() => {
    const q = diseaseFilter.trim();
    if (q.length < 2) {
      setCatalogSuggestions([]);
      return;
    }
    const t = window.setTimeout(() => {
      searchDiseases(q, 8)
        .then(setCatalogSuggestions)
        .catch(() => setCatalogSuggestions([]));
    }, 300);
    return () => window.clearTimeout(t);
  }, [diseaseFilter]);

  useEffect(() => {
    fetchSeedDiseases()
      .then((diseases) => {
        setSeedDiseases(diseases);
        setSeedError("");
      })
      .catch(() => {
        setSeedDiseases([]);
        setSeedError("Seed list unavailable");
      });
  }, []);

  const handleSeedPick = (name: string) => {
    setSelectedSeed(name);
    if (name) {
      setDiseaseFilter(name);
      setShowAdvanced(true);
    }
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    const trimmedQuestion = normalizeQueryForApi(question);
    if (!trimmedQuestion || loading) return;

    setLoading(true);
    onQueryStart?.({ patientMode });
    onResult({ answer: "" }, trimmedQuestion);

    try {
      const data = attachedFile
        ? await queryWithDocumentAPI(
            trimmedQuestion,
            attachedFile,
            showAdvanced && diseaseFilter.trim() ? diseaseFilter.trim() : null
          )
        : await queryStreamAPI(
            {
              question: trimmedQuestion,
              disease_filter:
                showAdvanced && diseaseFilter.trim() ? diseaseFilter.trim() : null,
              patient_mode: patientMode || undefined,
            },
            (ev) => {
              if (ev.type === "node_end") onPipelineNode?.(ev.node);
            }
          );
      onResult(data, trimmedQuestion);
    } catch (err) {
      const message =
        err instanceof Error && err.message
          ? err.message
          : "Something went wrong while fetching your answer. Please try again.";
      onResult(
        {
          answer: message,
          status: "error",
        },
        trimmedQuestion
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <form onSubmit={handleSubmit}>
      <div className="mt-6 bg-surface border border-line rounded-[10px] p-1.5 shadow-card">
        <div className="flex flex-col sm:flex-row sm:items-end gap-2 p-2 pl-3.5">
          <label htmlFor="question" className="sr-only">
            Question about a rare disease
          </label>
          <textarea
            id="question"
            rows={2}
            placeholder={
              patientMode
                ? "e.g. My 8-year-old son was diagnosed with DMD — what trials might fit?"
                : "e.g. What are the treatments for Wilson disease?"
            }
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            disabled={loading}
            autoComplete="off"
            className="flex-1 min-w-0 min-h-[5.5rem] sm:min-h-[2.75rem] border-none outline-none resize-none font-body text-[15px] leading-relaxed text-ink py-2 bg-transparent placeholder:text-slate-soft disabled:text-slate"
          />
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="bg-ink text-white border-none rounded-lg px-4 py-2.5 text-[13px] font-semibold flex items-center justify-center gap-1.5 whitespace-nowrap transition-colors hover:bg-[#26324a] disabled:opacity-60 disabled:cursor-not-allowed w-full sm:w-auto shrink-0"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M5 12h14M13 6l6 6-6 6" />
            </svg>
            {loading ? "Searching..." : "Ask"}
          </button>
        </div>
        <div className="flex flex-wrap gap-1.5 px-3 pt-2 pb-2.5">
          <button
            type="button"
            onClick={() => setPatientMode((v) => !v)}
            disabled={loading}
            aria-pressed={patientMode}
            className={`font-mono text-[10.5px] px-2.5 py-1 rounded-full border transition-colors ${
              patientMode
                ? "border-accent text-accent bg-accent-soft"
                : "border-line text-slate bg-paper-dim hover:border-accent hover:text-accent"
            }`}
          >
            Patient mode
          </button>
          {seedDiseases.length > 0 && (
            <select
              value={selectedSeed}
              onChange={(e) => handleSeedPick(e.target.value)}
              disabled={loading}
              className="font-mono text-[10.5px] px-2.5 py-1 rounded-full border border-line text-slate bg-paper-dim hover:border-accent hover:text-accent focus:outline-none"
            >
              <option value="">Quick pick — featured disease</option>
              {seedDiseases.map((d) => (
                <option key={d.canonical_name} value={d.canonical_name}>
                  {d.canonical_name}
                </option>
              ))}
            </select>
          )}
          <label className="font-mono text-[10.5px] px-2.5 py-1 rounded-full border border-line text-slate bg-paper-dim hover:border-accent hover:text-accent cursor-pointer">
            {attachedFile ? attachedFile.name.slice(0, 24) : "Attach visit summary"}
            <input
              type="file"
              accept=".pdf,.txt,.md,text/plain,application/pdf"
              disabled={loading}
              onChange={(e) => setAttachedFile(e.target.files?.[0] ?? null)}
              className="hidden"
            />
          </label>
          <button
            type="button"
            onClick={() => setShowAdvanced((open) => !open)}
            className="font-mono text-[10.5px] px-2.5 py-1 rounded-full border border-line text-slate bg-paper-dim hover:border-accent hover:text-accent"
          >
            {showAdvanced ? "Hide advanced" : "Advanced"}
          </button>
        </div>
        {seedError && (
          <p className="px-3 pb-2 text-xs text-danger">{seedError}</p>
        )}
        {showAdvanced && (
          <div className="px-3 pb-3">
            <label htmlFor="disease-filter" className="sr-only">
              Override disease name
            </label>
            <input
              id="disease-filter"
              type="text"
              placeholder="Search catalog disease (optional override)"
              value={diseaseFilter}
              onChange={(event) => setDiseaseFilter(event.target.value)}
              disabled={loading}
              autoComplete="off"
              className="w-full border border-line rounded-lg px-3 py-2 text-[13px] text-ink bg-paper-dim focus:outline-none focus:ring-1 focus:ring-accent disabled:text-slate"
            />
            {catalogSuggestions.length > 0 && (
              <ul className="mt-1 border border-line rounded-lg bg-surface max-h-40 overflow-y-auto text-[13px]">
                {catalogSuggestions.map((hit) => (
                  <li key={hit.canonical_name}>
                    <button
                      type="button"
                      className="w-full text-left px-3 py-2 hover:bg-paper-dim"
                      onClick={() => {
                        setDiseaseFilter(hit.canonical_name);
                        setCatalogSuggestions([]);
                      }}
                    >
                      {hit.canonical_name}
                      {hit.is_featured ? " · featured" : ""}
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <p className="mt-1.5 text-xs text-slate-soft">
              Usually not needed — the system detects the disease from your
              question automatically.
            </p>
          </div>
        )}
      </div>
    </form>
  );
}
