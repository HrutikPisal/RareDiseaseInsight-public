/**
 * api.ts — Typed API client for the RareDiseaseInsight FastAPI backend.
 */

import { fetchWithTimeout } from "@/utils/fetchTimeout";
import { apiErrorMessage } from "./apiErrors";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const SESSION_KEY = "rdi_session_id";

function getOrCreateSessionId(): string {
  if (typeof window === "undefined") return "";
  try {
    let id = sessionStorage.getItem(SESSION_KEY);
    if (!id) {
      id =
        typeof crypto !== "undefined" && crypto.randomUUID
          ? crypto.randomUUID()
          : `sess-${Date.now()}`;
      sessionStorage.setItem(SESSION_KEY, id);
    }
    return id;
  } catch {
    return "";
  }
}

export interface QueryRequest {
  question: string;
  disease_filter?: string | null;
  date_from?: string | null;
  patient_context?: Record<string, unknown> | null;
  patient_mode?: boolean;
}

export interface QuerySource {
  chunk_id?: string;
  disease_name?: string;
  title?: string;
  synonyms?: string;
  source?: string;
  score?: number;
  trust_tier?: number;
  doc_type?: string;
  text?: string;
  url?: string;
}

export interface QueryCitation {
  chunk_id: string;
  title?: string;
  source?: string;
  score?: string;
}

export interface QuerySyncResponse {
  answer: string;
  disease_name?: string;
  synonyms?: string;
  match_score?: number;
  match_method?: string;
  query_route?: string;
  llm_provider?: string | null;
  llm_error?: string | null;
  citations?: QueryCitation[];
  sources?: QuerySource[];
  chroma_sources?: QuerySource[];
  qdrant_sources?: QuerySource[];
  pubmed_sources?: QuerySource[];
  connector_sources?: QuerySource[];
  scraped_chunks?: QuerySource[];
  graph_sources?: QuerySource[];
  doc_count?: number;
  status?: string;
  is_seed_disease?: boolean;
  is_catalog_disease?: boolean;
  orpha_code?: string;
  catalog_tier?: string;
  retrieval_mode?: string;
  hallucination_flags?: string[];
  hallucination_rate?: number;
  evidence_verification_skipped?: boolean;
  trace_id?: string;
  detail?: string;
  agent_plan?: string[];
  agent_contributions?: Record<string, number>;
  synthesis_mode?: string;
  research_intents?: string[];
  trial_matches?: TrialMatch[];
  patient_context?: Record<string, unknown> | null;
  unsupported_claims?: string[];
  verified_claim_count?: number;
  verification_flags?: string[];
  verification_check_results?: { id: string; passed: boolean; detail?: string | null }[];
  verification_status?: "pass" | "fail" | "skipped";
  agent_metrics?: AgentRunMetric[];
  pipeline_duration_ms?: number;
  crag_confidence?: number;
  crag_corrective_loops?: number;
  agent_model_config?: Record<string, AgentModelConfig>;
}

export interface AgentRunMetric {
  agent: string;
  duration_ms: number;
  success: boolean;
  skipped?: boolean;
  llm_model?: string | null;
  llm_provider?: string | null;
  error?: string | null;
  metrics?: Record<string, unknown>;
}

export interface AgentModelConfig {
  llm_model?: string | null;
  llm_provider?: string | null;
  embedding_model?: string | null;
  notes?: string;
}

export interface SeedDisease {
  canonical_name: string;
  orpha_code: string;
  category: string;
  synonyms: string[];
}

export interface DiseaseSearchHit extends SeedDisease {
  is_featured: boolean;
}

export interface TrialMatch {
  nct_id: string;
  title: string;
  status: string;
  phase: string;
  eligibility: string;
  locations: string[];
  url: string;
  start_date?: string;
  completion_date?: string;
  match_score?: number;
  match_reasons?: string[];
  blockers?: string[];
  fit_label?: "likely_eligible" | "unclear" | "likely_ineligible" | "completed";
}

export interface TrialsResponse {
  disease: string;
  resolved_name: string;
  is_seed_disease: boolean;
  trials: TrialMatch[];
  count?: number;
  message?: string;
}

export async function queryWithDocumentAPI(
  question: string,
  file: File | null,
  diseaseFilter?: string | null
): Promise<QuerySyncResponse> {
  const form = new FormData();
  form.append("question", question);
  if (diseaseFilter?.trim()) {
    form.append("disease_filter", diseaseFilter.trim());
  }
  if (file) {
    form.append("file", file);
  }
  const res = await fetch(`${BASE_URL}/query/with-document`, {
    method: "POST",
    body: form,
  });
  const data: QuerySyncResponse = await res.json().catch(() => ({} as QuerySyncResponse));
  if (!res.ok) {
    throw new Error(apiErrorMessage(data, "Request failed", res.status));
  }
  return data;
}

export async function querySyncAPI(
  body: QueryRequest
): Promise<QuerySyncResponse> {
  const sessionId = getOrCreateSessionId();
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (sessionId) headers["X-Session-Id"] = sessionId;

  const res = await fetch(`${BASE_URL}/query/sync`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });

  const data: QuerySyncResponse = await res.json().catch(() => ({} as QuerySyncResponse));
  if (!res.ok) {
    throw new Error(apiErrorMessage(data, "Request failed", res.status));
  }
  return data;
}

export async function fetchSeedDiseases(): Promise<SeedDisease[]> {
  const res = await fetch(`${BASE_URL}/seed-diseases`);
  if (!res.ok) throw new Error(`Seed diseases fetch failed: ${res.status}`);
  return res.json();
}

export async function searchDiseases(
  q: string,
  limit = 12
): Promise<DiseaseSearchHit[]> {
  const params = new URLSearchParams({ q, limit: String(limit) });
  const res = await fetch(`${BASE_URL}/diseases/search?${params}`);
  if (!res.ok) throw new Error(`Disease search failed: ${res.status}`);
  return res.json();
}

export async function queryAPI(body: QueryRequest): Promise<Response> {
  return fetch(`${BASE_URL}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export type PipelineStreamEvent =
  | { type: "node_end"; node: string }
  | { type: "result"; payload: QuerySyncResponse }
  | { type: "error"; message: string }
  | { type: "done" };

function parseSseBlock(block: string): PipelineStreamEvent | null {
  let eventType = "message";
  let data = "";
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) eventType = line.slice(6).trim();
    if (line.startsWith("data:")) data += line.slice(5).trim();
  }
  if (!data && eventType === "done") return { type: "done" };
  if (!data) return null;
  try {
    const parsed = JSON.parse(data) as Record<string, unknown>;
    if (eventType === "result") {
      return {
        type: "result",
        payload: parsed as unknown as QuerySyncResponse,
      };
    }
    if (eventType === "error") {
      return { type: "error", message: String(parsed.message ?? data) };
    }
    if (eventType === "node_end" && typeof parsed.node === "string") {
      return { type: "node_end", node: parsed.node };
    }
  } catch {
    return null;
  }
  return null;
}

export async function queryStreamAPI(
  body: QueryRequest,
  onEvent?: (event: PipelineStreamEvent) => void
): Promise<QuerySyncResponse> {
  const sessionId = getOrCreateSessionId();
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (sessionId) headers["X-Session-Id"] = sessionId;

  const res = await fetch(`${BASE_URL}/query`, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(apiErrorMessage(data, "Stream request failed", res.status));
  }
  if (!res.body) {
    throw new Error(`Stream request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult: QuerySyncResponse | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const ev = parseSseBlock(part.trim());
      if (!ev) continue;
      onEvent?.(ev);
      if (ev.type === "result") finalResult = ev.payload;
      if (ev.type === "error") throw new Error(ev.message);
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended without a result payload");
  }
  return finalResult;
}

export async function fetchTrials(disease: string): Promise<TrialsResponse> {
  const res = await fetch(
    `${BASE_URL}/trials/${encodeURIComponent(disease)}?limit=50`
  );
  if (!res.ok) throw new Error(`Trials fetch failed: ${res.status}`);
  return res.json();
}

export async function addToWatchlist(
  disease_name: string,
  user_email: string
): Promise<{ status: string; disease: string; email: string }> {
  const res = await fetch(`${BASE_URL}/watchlist`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ disease_name, user_email }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "";
    throw new Error(detail || `Watchlist failed: ${res.status}`);
  }
  return data;
}

export async function fetchSubscriptionsForEmail(
  email: string
): Promise<{ email: string; diseases: string[] }> {
  const res = await fetch(
    `${BASE_URL}/watchlist/subscriptions?email=${encodeURIComponent(email)}`
  );
  if (!res.ok) throw new Error(`Subscriptions fetch failed: ${res.status}`);
  return res.json();
}

export async function fetchDigest(
  disease: string
): Promise<{ disease: string; digest: DigestPayload | null }> {
  const res = await fetch(`${BASE_URL}/digest/${encodeURIComponent(disease)}`);
  if (!res.ok) throw new Error(`Digest fetch failed: ${res.status}`);
  return res.json();
}

export interface DigestPayload {
  digest?: string;
  doc_count?: number;
  query_route?: string;
  generated_at?: number;
  new_since_last?: string[];
}

export async function triggerDigest(
  disease: string,
  asyncMode = false
): Promise<{ status: string; doc_count?: number }> {
  const res = await fetch(
    `${BASE_URL}/digest/${encodeURIComponent(disease)}?async_mode=${asyncMode}`,
    { method: "POST" }
  );
  if (!res.ok) throw new Error(`Digest trigger failed: ${res.status}`);
  return res.json();
}

export async function fetchWatchlistDiseases(): Promise<{
  diseases: { name: string; subscriber_count: number }[];
}> {
  const res = await fetch(`${BASE_URL}/watchlist/diseases`);
  if (!res.ok) throw new Error(`Watchlist fetch failed: ${res.status}`);
  return res.json();
}

export interface InfraLayerFlags {
  graph_retrieval_enabled?: boolean;
  crag_enabled?: boolean;
  contextual_retrieval_enabled?: boolean;
  raptor_enabled?: boolean;
  raptor_min_tokens?: number;
}

export interface HealthStatus {
  status: string;
  chroma_docs: number;
  qdrant_points: number;
  qdrant_connected: boolean;
  redis_connected?: boolean;
  langfuse_configured?: boolean;
  seed_diseases: number;
  catalog_diseases?: number;
  postgres_connected?: boolean;
  entity_nodes?: number;
  entity_edges?: number;
  infra_layers?: InfraLayerFlags;
}

export async function submitTraceFeedback(body: {
  trace_id: string;
  positive: boolean;
  comment?: string;
}): Promise<{ ok: boolean }> {
  const res = await fetch(`${BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `Feedback failed (${res.status})`);
  }
  return res.json();
}

export async function fetchHealth(timeoutMs?: number): Promise<HealthStatus> {
  const res = await fetchWithTimeout(`${BASE_URL}/health`, undefined, timeoutMs);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export interface RecentTrace {
  trace_id: string;
  question: string;
  status: string;
  llm_provider?: string | null;
  duration_ms?: number;
  created_at?: number;
  query_route?: string | null;
}

export async function fetchRecentTraces(
  adminKey: string
): Promise<{ traces: RecentTrace[] }> {
  const res = await fetch(`${BASE_URL}/admin/traces/recent`, {
    headers: { "X-Admin-Key": adminKey },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "";
    const error = new Error(detail || `Request failed (${res.status})`) as Error & {
      status?: number;
    };
    error.status = res.status;
    throw error;
  }
  return data;
}

