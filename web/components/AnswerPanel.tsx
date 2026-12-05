"use client";

import { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  BadgeCheck,
  CircleDashed,
  FileWarning,
  Layers,
  Loader2,
  Scissors,
  SearchX,
  ShieldAlert,
  ShieldQuestion,
  ShieldX,
} from "lucide-react";

import ClaimChecks from "./ClaimChecks";
import CitationPill from "./CitationPill";
import { parseAnswer, type ParsedCitation } from "@/lib/citations";
import type { QueryResponse } from "@/lib/types";
import {
  answerVerdict,
  evidenceCutNote,
  injectionNote,
  type AnswerVerdict,
} from "@/lib/verification";

interface AnswerPanelProps {
  /** The validated answer. Null while the answer is still being written. */
  result: QueryResponse | null;
  /**
   * Streamed answer text, shown only until `result` arrives. It has not been
   * verified yet, so it renders as a draft with no verdict or confidence.
   */
  draft?: string;
  onSelectCitation?: (index: number) => void;
}

const NO_CITATIONS: QueryResponse["citations"] = [];

/** Header treatment while the answer is still streaming in, unverified. */
const DRAFT_VERDICT = {
  icon: Loader2,
  label: "Drafting…",
  detail: "Unverified draft — replaced by the checked answer when validation finishes",
  className: "text-fg-2",
} as const;

/**
 * Visual treatment per verdict. The wording comes from `answerVerdict`, which
 * never reads a missing or unrecognised status as a pass.
 */
const VERDICT_STYLE: Record<AnswerVerdict["key"], { icon: React.ElementType; className: string }> = {
  verified: { icon: BadgeCheck, className: "text-ok" },
  partial: { icon: ShieldAlert, className: "text-warn" },
  failed: { icon: ShieldX, className: "text-bad" },
  no_claims: { icon: CircleDashed, className: "text-fg-2" },
  unknown: { icon: ShieldQuestion, className: "text-warn" },
  not_found: { icon: SearchX, className: "text-warn" },
};

function Metric({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: string;
  tone?: "default" | "good" | "warn" | "bad";
}) {
  const toneClass = {
    default: "text-fg",
    good: "text-ok",
    warn: "text-warn",
    bad: "text-bad",
  }[tone];

  return (
    <div className="flex items-baseline gap-1.5">
      <dt className="text-xs text-fg-3">{label}</dt>
      <dd className={`text-label font-semibold ${toneClass}`}>{value}</dd>
    </div>
  );
}

export default function AnswerPanel({
  result,
  draft = "",
  onSelectCitation,
}: AnswerPanelProps) {
  const isDraft = !result;
  const body = result ? result.answer : draft;
  const records = result ? result.citations : NO_CITATIONS;

  // Parsing rewrites every bracket citation into a numbered link, so it must
  // run before the markdown is handed to the renderer — and only when the
  // answer changes, since it walks the whole body. While drafting that is once
  // per streamed token; a half-written bracket simply stays literal until it
  // closes.
  const { markdown, citations } = useMemo(
    () => parseAnswer(body, records),
    [body, records],
  );

  const byIndex = useMemo(() => {
    const map = new Map<number, ParsedCitation>();
    citations.forEach((c) => map.set(c.index, c));
    return map;
  }, [citations]);

  const verdict = result
    ? (() => {
        const v = answerVerdict(result);
        return { ...VERDICT_STYLE[v.key], key: v.key, label: v.label, detail: v.detail };
      })()
    : { ...DRAFT_VERDICT, key: "draft" as const };
  const VerdictIcon = verdict.icon;
  const injection = result ? injectionNote(result.injection_review) : null;

  const confidence = Math.round((result?.confidence_score ?? 0) * 100);
  const confidenceTone =
    confidence >= 75 ? "good" : confidence >= 45 ? "warn" : "bad";

  return (
    <article className="panel overflow-hidden" aria-label="Answer">
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-line px-5 py-3">
        <div
          className={`inline-flex items-center gap-1.5 ${verdict.className}`}
          title={verdict.detail}
        >
          <VerdictIcon
            size={16}
            className={isDraft ? "animate-spin" : undefined}
            aria-hidden
          />
          <span className="text-sm font-semibold">{verdict.label}</span>
        </div>

        {isDraft ? (
          <span className="text-xs text-fg-3">{verdict.detail}</span>
        ) : result && (
        <dl className="flex flex-wrap items-baseline gap-x-5 gap-y-1">
          {/* A score on "the documents do not say" reads as confidence that
              they do not, which nothing measured (Decision 112). */}
          {result.outcome !== "not_found" && (
            <Metric
              label="Confidence"
              value={`${confidence}%`}
              tone={confidenceTone}
            />
          )}
          <Metric
            label="Latency"
            value={`${(result.total_latency_ms / 1000).toFixed(1)}s`}
          />
          {result.rewrite_iterations > 0 && (
            <Metric
              label="Rewrites"
              value={String(result.rewrite_iterations)}
              tone="warn"
            />
          )}
        </dl>
        )}
      </div>

      {/* The badge's tooltip is not enough for a failed or partial answer:
          the reader must see, before reading the text, that it is not all
          backed by the documents. */}
      {(verdict.key === "failed" ||
        verdict.key === "partial" ||
        verdict.key === "unknown" ||
        verdict.key === "not_found") && (
        <p
          role="note"
          className={`border-b border-line px-5 py-2.5 text-label leading-snug ${
            verdict.key === "failed" ? "bg-bad/[0.06] text-bad" : "bg-warn/[0.07] text-warn"
          }`}
        >
          {verdict.detail}
        </p>
      )}

      {/* Where instruction-like text sits behind this answer (Decision 82).
          Its flags fold away below the claim list, so the location is stated
          here, before the text — locations only, never the flagged words. */}
      {injection && (
        <p
          role="note"
          className={`flex items-start gap-2 border-b border-line px-5 py-2.5 text-label leading-snug ${
            injection.tone === "warn" ? "bg-warn/[0.07] text-warn" : "text-fg-2"
          }`}
        >
          <FileWarning size={14} className="mt-px shrink-0" aria-hidden />
          <span>{injection.text}</span>
        </p>
      )}

      <div className={`answer-body px-5 py-5 sm:px-6 ${isDraft ? "text-fg-2" : ""}`}>
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            // Citations arrive as `[n](#cite-n)` links from parseAnswer. Any
            // other link is a genuine link the model wrote and is left alone.
            a({ href, children, ...props }) {
              const match = /^#cite-(\d+)$/.exec(href ?? "");
              if (match) {
                const citation = byIndex.get(Number(match[1]));
                if (citation) {
                  return (
                    <CitationPill
                      citation={citation}
                      onSelect={onSelectCitation}
                    />
                  );
                }
              }
              // The answer is model output built from counterparty documents,
              // so a link in it is untrusted. react-markdown already blanks
              // `javascript:` and `data:` URLs; anything that is not plainly
              // web or mail is rendered as text rather than as a link to "".
              if (!href || !/^(https?:|mailto:)/i.test(href)) {
                return <span className="text-fg-2">{children}</span>;
              }
              return (
                <a
                  href={href}
                  title={href}
                  className="text-accent-ink underline underline-offset-2 hover:no-underline"
                  target="_blank"
                  rel="noreferrer noopener nofollow"
                  {...props}
                >
                  {children}
                </a>
              );
            },
            // An image would load with no click, so `![](https://host/?q=…)`
            // in an answer steered by a planted document could send data out
            // (Decision 76). Answers never need images: show the alt text.
            img({ alt }) {
              return alt ? <span className="text-fg-2">{alt}</span> : null;
            },
            // Wide financial tables must scroll inside their own container —
            // otherwise a ten-column comparison scrolls the whole page sideways.
            table({ children, ...props }) {
              return (
                <div className="table-scroll">
                  <table {...props}>{children}</table>
                </div>
              );
            },
          }}
        >
          {markdown}
        </ReactMarkdown>
      </div>

      {/* Directly under the text, where it stops: the model hit its output
          limit, so the last sentence may be unfinished and later points
          missing. Outside .answer-body so the prose styles do not apply. */}
      {result?.answer_truncated && (
        <p
          role="note"
          className="-mt-2 flex items-center gap-2 px-5 pb-4 text-label leading-snug text-warn sm:px-6"
        >
          <Scissors size={13} className="shrink-0" aria-hidden />
          Cut off here: the model reached its output limit, so the answer is incomplete.
        </p>
      )}

      {/* Written from part of the evidence (Decision 118): said where the answer
          ends, since what is missing is what it does not say. */}
      {result?.evidence_cut && (
        <p
          role="note"
          aria-label="Evidence left out"
          className="-mt-2 flex items-start gap-2 px-5 pb-4 text-label leading-snug text-warn sm:px-6"
        >
          <Layers size={13} className="mt-0.5 shrink-0" aria-hidden />
          {evidenceCutNote(result.evidence_cut)}
        </p>
      )}

      {result && <ClaimChecks checks={result.claim_checks} />}

      {/* The flags are the validator's free-text summary. With per-claim
          checks above they mostly repeat them, so they fold away; without
          checks they are the only record and stay open. */}
      {result && result.hallucination_flags.length > 0 && (
        <details
          open={result.claim_checks.length === 0}
          className="group border-t border-line px-5 py-3 sm:px-6"
        >
          <summary className="cursor-pointer text-label font-semibold text-bad marker:text-fg-3">
            {result.hallucination_flags.length} validator note
            {result.hallucination_flags.length === 1 ? "" : "s"}
          </summary>
          <ul className="mt-2 list-disc space-y-1.5 pl-5 marker:text-fg-3">
            {result.hallucination_flags.map((flag, i) => (
              <li key={i} className="text-sm leading-relaxed text-fg-2">
                {flag}
              </li>
            ))}
          </ul>
        </details>
      )}
    </article>
  );
}
