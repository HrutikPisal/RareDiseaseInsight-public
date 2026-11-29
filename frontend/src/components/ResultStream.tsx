"use client";

import type { QuerySource } from "@/services/api";
import { useMemo, type ReactNode } from "react";

interface Props {
  answer: string;
  sources?: QuerySource[];
}

const CITATION_PATTERN =
  /\[\s*(?:CHUNK:\s*)?([a-zA-Z][a-zA-Z0-9_-]*)\s*\]|\(\s*CHUNK:\s*([a-zA-Z0-9_-]+)\s*\)/gi;

type InlinePart =
  | { type: "text"; value: string }
  | { type: "cite"; id: string };

function splitInline(text: string): InlinePart[] {
  const parts: InlinePart[] = [];
  let last = 0;
  const re = new RegExp(CITATION_PATTERN.source, CITATION_PATTERN.flags);
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    const index = match.index ?? 0;
    if (index > last) {
      parts.push({ type: "text", value: text.slice(last, index) });
    }
    const id = match[1] || match[2];
    if (id) {
      parts.push({ type: "cite", id });
    }
    last = index + match[0].length;
  }
  if (last < text.length) {
    parts.push({ type: "text", value: text.slice(last) });
  }
  return parts;
}

function renderBold(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const re = /\*\*([^*]+)\*\*/g;
  let last = 0;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    const index = match.index ?? 0;
    if (index > last) {
      nodes.push(text.slice(last, index));
    }
    nodes.push(
      <strong key={`b-${index}`} className="font-semibold text-ink">
        {match[1]}
      </strong>
    );
    last = index + match[0].length;
  }
  if (last < text.length) {
    nodes.push(text.slice(last));
  }
  return nodes.length ? nodes : [text];
}

/** `## Title - body text` from inline model output → title + remainder */
function splitHeadingContent(rest: string): { title: string; body: string } {
  const dash = rest.match(/^(.{2,100}?)\s+-\s+(.+)$/);
  if (dash) {
    return { title: dash[1].trim(), body: dash[2].trim() };
  }
  return { title: rest.trim(), body: "" };
}

/** Model often emits inline bullets: `sentence. - next point. - …` */
function splitInlineBullets(body: string): string[] {
  const trimmed = body.trim();
  if (!trimmed.includes(" - ")) {
    return [trimmed];
  }
  const parts = trimmed.split(/\s+-\s+/).map((p) => p.trim()).filter(Boolean);
  return parts.length > 1 ? parts : [trimmed];
}

function HeadingBlock({
  level,
  title,
  body,
  sourceById,
}: {
  level: 2 | 3;
  title: string;
  body: string;
  sourceById: Map<string, QuerySource>;
}) {
  const Tag = level === 2 ? "h3" : "h4";
  const className =
    level === 2
      ? "text-base font-semibold text-ink mt-5 mb-2 first:mt-0"
      : "text-sm font-semibold text-ink mt-4 mb-1.5";
  const bullets = body ? splitInlineBullets(body) : [];
  return (
    <>
      <Tag className={className}>
        <InlineContent text={title} sourceById={sourceById} />
      </Tag>
      {bullets.length > 1 ? (
        <ul className="list-disc pl-5 my-2 space-y-1 font-normal text-[#232c3d]">
          {bullets.map((item, i) => (
            <li key={i}>
              <InlineContent text={item} sourceById={sourceById} />
            </li>
          ))}
        </ul>
      ) : body ? (
        <p className="my-2 font-normal text-[#232c3d]">
          <InlineContent text={body} sourceById={sourceById} />
        </p>
      ) : null}
    </>
  );
}

function InlineContent({
  text,
  sourceById,
}: {
  text: string;
  sourceById: Map<string, QuerySource>;
}) {
  const parts = splitInline(text);
  return (
    <>
      {parts.map((part, index) =>
        part.type === "cite" ? (
          <span
            key={`cite-${index}`}
            className="cite-tag"
            title={
              sourceById.get(part.id)?.title ||
              sourceById.get(part.id)?.disease_name ||
              part.id
            }
            data-chunk-id={part.id}
          >
            [{part.id}]
          </span>
        ) : (
          <span key={`t-${index}`}>{renderBold(part.value)}</span>
        )
      )}
    </>
  );
}

/**
 * Renders synthesized Markdown-lite (headings, bullets, bold) and citation badges.
 */
export default function ResultStream({ answer, sources = [] }: Props) {
  const sourceById = useMemo(() => {
    const map = new Map<string, QuerySource>();
    for (const s of sources) {
      if (s.chunk_id) {
        map.set(s.chunk_id, s);
      }
    }
    return map;
  }, [sources]);

  const lines: string[] = [];
  for (const rawLine of answer.split(/\r?\n/)) {
    const parts = rawLine.split(/\s+(?=##\s)/);
    for (const part of parts) {
      const t = part.trim();
      if (t) lines.push(t);
    }
  }
  const blocks: ReactNode[] = [];
  let listItems: string[] = [];

  const isMeaningfulListItem = (text: string) => {
    const t = text.replace(/\*\*/g, "").trim();
    if (!t) return false;
    return !/^[\.\-–—…\u2026\s]+$/.test(t);
  };

  const flushList = () => {
    listItems = listItems.filter(isMeaningfulListItem);
    if (!listItems.length) return;
    blocks.push(
      <ul key={`ul-${blocks.length}`} className="list-disc pl-5 my-2 space-y-1">
        {listItems.map((item, i) => (
          <li key={i}>
            <InlineContent text={item} sourceById={sourceById} />
          </li>
        ))}
      </ul>
    );
    listItems = [];
  };

  for (const line of lines) {
    const trimmed = line.trimEnd();
    if (!trimmed.trim()) {
      flushList();
      continue;
    }

    const bulletMatch = /^-\s+(.+)/.exec(trimmed.trim());
    if (bulletMatch) {
      const item = bulletMatch[1];
      if (isMeaningfulListItem(item)) {
        listItems.push(item);
      }
      continue;
    }

    flushList();

    if (trimmed.startsWith("### ")) {
      const { title, body } = splitHeadingContent(trimmed.slice(4));
      blocks.push(
        <HeadingBlock
          key={`h3-${blocks.length}`}
          level={3}
          title={title}
          body={body}
          sourceById={sourceById}
        />
      );
    } else if (trimmed.startsWith("## ")) {
      const { title, body } = splitHeadingContent(trimmed.slice(3));
      blocks.push(
        <HeadingBlock
          key={`h2-${blocks.length}`}
          level={2}
          title={title}
          body={body}
          sourceById={sourceById}
        />
      );
    } else {
      blocks.push(
        <p key={`p-${blocks.length}`} className="my-2">
          <InlineContent text={trimmed} sourceById={sourceById} />
        </p>
      );
    }
  }
  flushList();

  return (
    <div className="mt-5 text-[15px] leading-[1.75] text-[#232c3d]">{blocks}</div>
  );
}
