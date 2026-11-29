"use client";

import Link from "next/link";
import QueryInput from "@/components/QueryInput";
import DiseaseMatchCard from "@/components/DiseaseMatchCard";
import ResultStream from "@/components/ResultStream";
import SourcesPanel from "@/components/SourcesPanel";
import EvidenceVerificationFooter from "@/components/EvidenceVerificationFooter";
import AnswerReliabilityBanner from "@/components/AnswerReliabilityBanner";
import AnswerCoverageBanner from "@/components/AnswerCoverageBanner";
import AnswerGroundingPassBanner from "@/components/AnswerGroundingPassBanner";
import PatientContextPanel from "@/components/PatientContextPanel";
import TrialMatchPanel from "@/components/TrialMatchPanel";
import PipelineTimingPanel from "@/components/PipelineTimingPanel";
import AnswerTraceFeedback from "@/components/AnswerTraceFeedback";
import { TopBar, View, Hero, Pill } from "@/components/ui";
import type { QuerySyncResponse } from "@/services/api";
import { fetchHealth } from "@/services/api";
import { useEffect, useState } from "react";
import {
  QUERY_LOADING_PATIENT_SAFETY,
  QUERY_LOADING_RESEARCH,
} from "@/utils/loadingMessages";

const EMPTY_RESULT: QuerySyncResponse = {
  answer: "",
};

export default function Home() {
  const [result, setResult] = useState<QuerySyncResponse>(EMPTY_RESULT);
  const [submittedQuestion, setSubmittedQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [pipelineNode, setPipelineNode] = useState<string | null>(null);
  const [apiOk, setApiOk] = useState<boolean | null>(null);
  const [catalogSubtitle, setCatalogSubtitle] = useState(
    "citation-grounded · Orphanet catalog · live retrieval"
  );
  const [activePatientMode, setActivePatientMode] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setApiOk(h.status === "ok");
        const featured = h.seed_diseases ?? 25;
        const catalog = h.catalog_diseases ?? featured;
        if (catalog > featured) {
          setCatalogSubtitle(
            `citation-grounded · ${catalog.toLocaleString()} catalog diseases · ${featured} featured`
          );
        } else {
          setCatalogSubtitle(
            `citation-grounded · ${featured} featured diseases · live retrieval`
          );
        }
      })
      .catch(() => setApiOk(false));
  }, []);

  const hasResult = Boolean(submittedQuestion);
  const isNotFound = result.status === "not_found";
  const isError = result.status === "error";
  const hasSources =
    (result.sources?.length ?? 0) > 0 ||
    (result.chroma_sources?.length ?? 0) > 0 ||
    (result.qdrant_sources?.length ?? 0) > 0 ||
    (result.pubmed_sources?.length ?? 0) > 0 ||
    (result.connector_sources?.length ?? 0) > 0 ||
    (result.scraped_chunks?.length ?? 0) > 0 ||
    (result.graph_sources?.length ?? 0) > 0;

  return (
    <>
      <TopBar
        title="Ask a question"
        subtitle={catalogSubtitle}
        right={
          <Link href="/status" className="hover:text-ink">
            <Pill>
              API ·{" "}
              {apiOk === null
                ? "…"
                : apiOk
                  ? "healthy"
                  : "unreachable"}
            </Pill>
          </Link>
        }
      />
      <View>
        <Hero
          title="What are you researching?"
          lede="Ask about a rare disease, its latest literature, matching trials, or genetic relationships. Every claim below is traced back to a retrieved source."
        />

        <QueryInput
          loading={loading}
          onResult={(data, question) => {
            setSubmittedQuestion(question);
            setResult(data);
            setPipelineNode(null);
          }}
          setLoading={(v) => {
            setLoading(v);
            if (v) setPipelineNode(null);
            if (!v) setActivePatientMode(false);
          }}
          onQueryStart={({ patientMode }) => setActivePatientMode(patientMode)}
          onPipelineNode={setPipelineNode}
        />

        {loading && (
          <p
            className="mt-6 text-slate animate-pulse text-sm"
            role="status"
            aria-live="polite"
          >
            {pipelineNode
              ? `Pipeline step: ${pipelineNode.replace(/_/g, " ")}…`
              : activePatientMode
                ? QUERY_LOADING_PATIENT_SAFETY
                : QUERY_LOADING_RESEARCH}
          </p>
        )}

        {!loading && hasResult && (
          <div className="mt-7 grid grid-cols-1 lg:grid-cols-[1fr_300px] gap-5 items-start">
            <div>
              <p className="text-slate text-[13px] mb-3">
                <span className="text-slate-soft">You asked — </span>
                {submittedQuestion}
              </p>

              <PipelineTimingPanel result={result} />

              {result.query_route && (
                <div className="flex items-center gap-2 font-mono text-[11px] text-accent mb-3.5">
                  <span title="Query type (routing), not answer confidence">
                    {result.query_route}
                  </span>
                  <span className="flex-1 h-px bg-line" />
                  {result.doc_count != null && (
                    <span>{result.doc_count} chunks retrieved</span>
                  )}
                </div>
              )}

              {result.disease_name && (
                <div className="mb-4">
                  <DiseaseMatchCard result={result} />
                </div>
              )}

              {result.patient_context && (
                <div className="mb-4">
                  <PatientContextPanel
                    context={result.patient_context as Record<string, unknown>}
                  />
                </div>
              )}

              {result.trial_matches && result.trial_matches.length > 0 && (
                <div className="mb-4">
                  <TrialMatchPanel trials={result.trial_matches} />
                </div>
              )}

              {isError ? (
                <div
                  role="alert"
                  className="text-sm text-danger bg-danger-soft border border-[#b3452f3d] rounded-lg px-4 py-3"
                >
                  {result.answer ||
                    "Something went wrong while fetching your answer. Please try again."}
                </div>
              ) : result.answer ? (
                <>
                  <AnswerReliabilityBanner result={result} />
                  <AnswerCoverageBanner result={result} />
                  <AnswerGroundingPassBanner result={result} />
                  <ResultStream answer={result.answer} sources={result.sources} />
                  <EvidenceVerificationFooter result={result} />
                  <AnswerTraceFeedback traceId={result.trace_id} />
                  <p className="mt-4 text-sm text-slate italic">
                    Educational use only — not medical advice. Consult your care
                    team for treatment decisions.
                  </p>
                </>
              ) : (
                <div className="bg-surface border border-line rounded-[10px] p-5 shadow-card">
                  <p className="text-slate text-sm">
                    {isNotFound
                      ? "We could not match your question to a catalog disease. Try the quick-pick featured list or search the disease override in Advanced."
                      : "No answer could be generated. Please try again."}
                  </p>
                </div>
              )}
            </div>

            {hasSources && (
              <SourcesPanel
                chromaSources={result.chroma_sources}
                qdrantSources={result.qdrant_sources}
                pubmedSources={result.pubmed_sources}
                connectorSources={result.connector_sources}
                scrapedChunks={result.scraped_chunks}
                graphSources={result.graph_sources}
                allSources={result.sources}
              />
            )}
          </div>
        )}
      </View>
    </>
  );
}
