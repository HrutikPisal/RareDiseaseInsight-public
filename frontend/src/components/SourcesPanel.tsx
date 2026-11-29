"use client";

import { useState } from "react";
import type { QuerySource } from "@/services/api";

interface Props {
  chromaSources?: QuerySource[];
  qdrantSources?: QuerySource[];
  pubmedSources?: QuerySource[];
  connectorSources?: QuerySource[];
  scrapedChunks?: QuerySource[];
  graphSources?: QuerySource[];
  allSources?: QuerySource[];
}

const TAG_STYLES: Record<string, string> = {
  qdrant: "bg-[#2f6f7a]",
  pubmed: "bg-[#6a4f9e]",
  chroma: "bg-[#7a5a2f]",
  connector: "bg-[#3d6b4f]",
  web: "bg-[#4a5568]",
  graph: "bg-[#5b4a8a]",
  trial: "bg-[#8a5a2f]",
  other: "bg-slate",
};

/** Vector distance from retrieval — higher similarity reads as a larger fraction. */
function displaySourceScore(score: number | undefined): string | null {
  if (score == null || Number.isNaN(score)) return null;
  const sim = score <= 1 ? score : 1 / (1 + score);
  return sim.toFixed(3);
}

const CONNECTOR_LABELS: Record<string, string> = {
  orphanet: "Orphanet",
  nord: "NORD",
  fda: "FDA labels",
  arxiv: "arXiv",
  biorxiv: "bioRxiv",
  medrxiv: "medRxiv",
};

function SourceGroup({
  label,
  tag,
  sources,
}: {
  label: string;
  tag: string;
  sources: QuerySource[];
}) {
  if (!sources.length) return null;

  return (
    <>
      <div className="font-mono text-[9px] tracking-wide uppercase text-slate-soft mt-2 mb-1 first:mt-0">
        {label}
      </div>
      {sources.map((src, i) => {
        const relevance = displaySourceScore(src.score);
        return (
        <div
          key={src.chunk_id || `${label}-${i}`}
          className="flex gap-2.5 py-2.5 border-t border-line first:border-t-0 first:pt-0"
          data-chunk-id={src.chunk_id}
        >
          <span
            className={`font-mono text-[9.5px] text-white px-1.5 py-0.5 rounded h-fit shrink-0 mt-0.5 ${
              TAG_STYLES[tag] ?? TAG_STYLES.other
            }`}
          >
            {tag.slice(0, 2).toUpperCase()}
          </span>
          <div className="min-w-0">
            <div className="text-[12.5px] leading-snug text-ink line-clamp-2">
              {src.title || src.disease_name || "Untitled"}
            </div>
            <div className="font-mono text-[10px] text-slate-soft mt-0.5">
              {src.source || label}
              {relevance != null && ` · relevance ${relevance}`}
              {src.trust_tier != null && ` · tier ${src.trust_tier}`}
            </div>
          </div>
        </div>
      );
      })}
    </>
  );
}

export default function SourcesPanel({
  chromaSources = [],
  qdrantSources = [],
  pubmedSources = [],
  connectorSources = [],
  scrapedChunks = [],
  graphSources = [],
  allSources = [],
}: Props) {
  const [helpOpen, setHelpOpen] = useState(false);

  const trialSources = allSources.filter(
    (s) =>
      s.doc_type === "clinical_trial" ||
      s.source === "clinical_trials" ||
      (s.chunk_id?.startsWith("trial_") ?? false)
  );

  const knownIds = new Set<string>();
  const markKnown = (list: QuerySource[]) => {
    for (const s of list) {
      if (s.chunk_id) knownIds.add(s.chunk_id);
    }
  };
  markKnown(qdrantSources);
  markKnown(pubmedSources);
  markKnown(chromaSources);
  markKnown(connectorSources);
  markKnown(scrapedChunks);
  markKnown(graphSources);
  markKnown(trialSources);

  const other = allSources.filter(
    (s) => s.chunk_id && !knownIds.has(s.chunk_id)
  );

  const connectorsByKind: Record<string, QuerySource[]> = {};
  for (const src of connectorSources) {
    const kind = (src.source || "connector").toLowerCase();
    if (!connectorsByKind[kind]) connectorsByKind[kind] = [];
    connectorsByKind[kind].push(src);
  }

  const total =
    chromaSources.length +
    qdrantSources.length +
    pubmedSources.length +
    connectorSources.length +
    scrapedChunks.length +
    graphSources.length +
    trialSources.length +
    other.length;

  if (total === 0) return null;

  return (
    <aside className="bg-surface border border-line rounded-[10px] p-4 pb-[18px] shadow-card">
      <div className="flex items-start justify-between gap-2 mb-2">
        <div className="font-mono text-[10.5px] tracking-wider uppercase text-slate">
          Sources · {total}
        </div>
        <button
          type="button"
          onClick={() => setHelpOpen((v) => !v)}
          className="text-[10px] text-violet font-medium hover:underline shrink-0"
        >
          {helpOpen ? "Hide" : "What are these?"}
        </button>
      </div>
      {helpOpen && (
        <p className="text-[11px] leading-snug text-slate-soft mb-3 border-b border-line pb-3">
          Each group is where we pulled text from: your embedded literature
          (Qdrant), live PubMed, short disease overviews (Chroma), registries and
          labels, scraped web pages, knowledge-graph links, and clinical trials.
        </p>
      )}
      <SourceGroup
        label="Literature corpus (Qdrant)"
        tag="qdrant"
        sources={qdrantSources}
      />
      <SourceGroup label="Live PubMed" tag="pubmed" sources={pubmedSources} />
      <SourceGroup
        label="Disease overview (Chroma)"
        tag="chroma"
        sources={chromaSources}
      />
      {Object.entries(connectorsByKind).map(([kind, sources]) => (
        <SourceGroup
          key={kind}
          label={`Registries & labels · ${CONNECTOR_LABELS[kind] ?? kind}`}
          tag="connector"
          sources={sources}
        />
      ))}
      <SourceGroup
        label="Web / seed pages"
        tag="web"
        sources={scrapedChunks}
      />
      <SourceGroup label="Trials" tag="trial" sources={trialSources} />
      <SourceGroup label="Graph" tag="graph" sources={graphSources} />
      <SourceGroup label="Other" tag="other" sources={other} />
    </aside>
  );
}
