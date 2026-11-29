"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { TopBar, View, Hero } from "@/components/ui";
import { fetchHealth, type HealthStatus } from "@/services/api";

const HEALTH_CACHE_KEY = "rdi_health_snapshot_v1";
const HEALTH_FETCH_MS = 15000;

function loadCachedHealth(): HealthStatus | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = sessionStorage.getItem(HEALTH_CACHE_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as HealthStatus;
  } catch {
    return null;
  }
}

function saveCachedHealth(data: HealthStatus) {
  try {
    sessionStorage.setItem(HEALTH_CACHE_KEY, JSON.stringify(data));
  } catch {
    /* ignore quota */
  }
}

export default function StatusPage() {
  const [health, setHealth] = useState<HealthStatus | null>(() => loadCachedHealth());
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [stale, setStale] = useState(false);

  useEffect(() => {
    const cached = loadCachedHealth();
    if (cached) {
      setHealth(cached);
      setStale(true);
    }

    fetchHealth(HEALTH_FETCH_MS)
      .then((data) => {
        setHealth(data);
        saveCachedHealth(data);
        setError("");
        setStale(false);
      })
      .catch((err) => {
        if (!cached) {
          setHealth(null);
        }
        setError(err instanceof Error ? err.message : "Health check failed");
      })
      .finally(() => setLoading(false));
  }, []);

  const showSkeleton = loading && !health;

  return (
    <>
      <TopBar title="System status" subtitle="API health" />
      <View>
        <Hero
          title="System status"
          lede="Live counts from the API health check."
        />

        {loading && (
          <p className="mt-6 text-sm text-slate" role="status">
            {health ? "Refreshing API health…" : "Checking API…"}
          </p>
        )}

        {stale && health && !loading && (
          <p className="mt-4 text-xs text-slate">
            Showing last successful snapshot from this browser session.
          </p>
        )}

        {error && (
          <p
            role="alert"
            className="mt-6 text-sm text-danger bg-danger-soft border border-[#b3452f3d] rounded-lg px-4 py-3 max-w-lg"
          >
            {error}
            {health && (
              <span className="block mt-1 text-slate">
                Cached values below may be outdated.
              </span>
            )}
          </p>
        )}

        {showSkeleton && (
          <dl className="mt-6 bg-surface border border-line rounded-[10px] shadow-card max-w-lg divide-y divide-line animate-pulse">
            {["Status", "Chroma", "Qdrant", "Catalog"].map((label) => (
              <div
                key={label}
                className="flex items-center justify-between gap-4 px-4 py-3"
              >
                <span className="text-sm text-slate">{label}</span>
                <span className="font-mono text-sm text-slate">…</span>
              </div>
            ))}
          </dl>
        )}

        {health && !showSkeleton && (
          <HealthPanel health={health} stale={stale && loading} />
        )}

        <p className="mt-6 text-sm text-slate">
          <Link href="/admin/traces" className="text-accent hover:underline">
            Admin traces
          </Link>
        </p>
      </View>
    </>
  );
}

function HealthPanel({
  health,
  stale,
}: {
  health: HealthStatus;
  stale: boolean;
}) {
  return (
    <dl
      className={`mt-6 bg-surface border border-line rounded-[10px] shadow-card max-w-lg divide-y divide-line ${
        stale ? "opacity-80" : ""
      }`}
    >
      <StatusRow label="Status" value={health.status} />
      <StatusRow label="Chroma documents" value={String(health.chroma_docs)} />
      <StatusRow
        label="Qdrant"
        value={
          health.qdrant_connected
            ? `Connected · ${health.qdrant_points} points`
            : "Not connected"
        }
      />
      <StatusRow
        label="Catalog diseases"
        value={String(health.catalog_diseases ?? health.seed_diseases)}
      />
      <StatusRow label="Featured (seeds)" value={String(health.seed_diseases)} />
      <StatusRow
        label="Redis"
        value={health.redis_connected ? "Connected" : "Not connected"}
      />
      <StatusRow
        label="Langfuse"
        value={health.langfuse_configured ? "Configured" : "Not configured"}
      />
      <StatusRow
        label="Postgres graph"
        value={
          health.postgres_connected
            ? `${health.entity_nodes ?? 0} nodes · ${health.entity_edges ?? 0} edges`
            : "Not connected"
        }
      />
      {health.infra_layers && (
        <>
          <StatusRow
            label="GraphRAG"
            value={health.infra_layers.graph_retrieval_enabled ? "on" : "off"}
          />
          <StatusRow
            label="CRAG"
            value={health.infra_layers.crag_enabled ? "on" : "off"}
          />
          <StatusRow
            label="Contextual ingest"
            value={
              health.infra_layers.contextual_retrieval_enabled ? "on" : "off"
            }
          />
          <StatusRow
            label="RAPTOR"
            value={
              health.infra_layers.raptor_enabled
                ? `on (min ${health.infra_layers.raptor_min_tokens ?? "—"} tokens)`
                : "off"
            }
          />
        </>
      )}
    </dl>
  );
}

function StatusRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-4 px-4 py-3">
      <dt className="text-sm text-slate">{label}</dt>
      <dd className="font-mono text-sm text-ink">{value}</dd>
    </div>
  );
}
