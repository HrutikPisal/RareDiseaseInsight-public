"use client";

import { useEffect, useId, useState } from "react";
import {
  fetchSeedDiseases,
  searchDiseases,
  type DiseaseSearchHit,
  type SeedDisease,
} from "@/services/api";

type Props = {
  value: string;
  onChange: (name: string) => void;
  disabled?: boolean;
  label?: string;
  placeholder?: string;
  required?: boolean;
  showFeaturedChips?: boolean;
};

export default function DiseaseCatalogSearch({
  value,
  onChange,
  disabled = false,
  label = "Disease",
  placeholder = "Search rare disease catalog",
  required = false,
  showFeaturedChips = true,
}: Props) {
  const inputId = useId();
  const [featured, setFeatured] = useState<SeedDisease[]>([]);
  const [suggestions, setSuggestions] = useState<DiseaseSearchHit[]>([]);
  const [featuredError, setFeaturedError] = useState("");

  useEffect(() => {
    fetchSeedDiseases()
      .then((rows) => {
        setFeatured(rows);
        setFeaturedError("");
      })
      .catch(() => {
        setFeatured([]);
        setFeaturedError("Featured list unavailable");
      });
  }, []);

  useEffect(() => {
    const q = value.trim();
    if (q.length < 2) {
      setSuggestions([]);
      return;
    }
    const t = window.setTimeout(() => {
      searchDiseases(q, 8)
        .then(setSuggestions)
        .catch(() => setSuggestions([]));
    }, 300);
    return () => window.clearTimeout(t);
  }, [value]);

  return (
    <div className="space-y-2">
      <label htmlFor={inputId} className="block text-xs text-slate mb-1">
        {label}
      </label>
      <input
        id={inputId}
        type="text"
        required={required}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        autoComplete="off"
        placeholder={placeholder}
        className="w-full border border-line rounded-lg px-3.5 py-2 text-sm bg-paper-dim focus:outline-none focus:ring-1 focus:ring-accent disabled:opacity-60"
      />
      {suggestions.length > 0 && (
        <ul className="border border-line rounded-lg bg-surface max-h-40 overflow-y-auto text-sm">
          {suggestions.map((hit) => (
            <li key={`${hit.canonical_name}-${hit.orpha_code ?? ""}`}>
              <button
                type="button"
                className="w-full text-left px-3 py-2 hover:bg-paper-dim"
                onClick={() => {
                  onChange(hit.canonical_name);
                  setSuggestions([]);
                }}
              >
                {hit.canonical_name}
                {hit.is_featured ? " · featured" : ""}
              </button>
            </li>
          ))}
        </ul>
      )}
      {showFeaturedChips && featured.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {featured.slice(0, 8).map((d) => (
            <button
              key={d.canonical_name}
              type="button"
              disabled={disabled}
              onClick={() => onChange(d.canonical_name)}
              className="text-xs px-2 py-1 rounded-md border border-line bg-paper-dim hover:bg-surface disabled:opacity-60"
            >
              {d.canonical_name}
            </button>
          ))}
        </div>
      )}
      {featuredError && <p className="text-xs text-slate">{featuredError}</p>}
    </div>
  );
}
