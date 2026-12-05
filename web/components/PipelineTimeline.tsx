"use client";

import { useState } from "react";
import { Check, ChevronDown, Loader2, Minus, X } from "lucide-react";

import type { PipelineStage } from "@/lib/types";

/** "12 supported, 2 unverified" from the validator's status counts. */
function countsLine(value: unknown): string {
  if (!value || typeof value !== "object") return "";
  return Object.entries(value as Record<string, unknown>)
    .filter(([, n]) => typeof n === "number" && n > 0)
    .map(([k, n]) => `${n} ${k}`)
    .join(", ");
}

/** Renders the structured `detail` bag a stage carries, when it has anything worth showing. */
function StageDetail({ stage }: { stage: PipelineStage }) {
  const d = stage.detail ?? {};
  const rows: [string, string][] = [];

  const subQuestions = d.sub_questions as string[] | undefined;
  const sources = d.sources as string[] | undefined;
  const missing = d.missing_aspects as string[] | undefined;

  if (typeof d.model === "string" && d.model) rows.push(["Model", d.model]);
  if (typeof d.query_type === "string") rows.push(["Query type", d.query_type]);
  if (typeof d.reranked_count === "number")
    rows.push(["Chunks after rerank", String(d.reranked_count)]);
  if (typeof d.retrieval_passes === "number")
    rows.push(["Retrieval passes", String(d.retrieval_passes)]);
  if (typeof d.figures === "number") rows.push(["Figures normalised", String(d.figures)]);
  if (typeof d.score === "number") rows.push(["Quality score", d.score.toFixed(2)]);
  if (typeof d.method === "string") rows.push(["Scoring method", d.method]);
  if (typeof d.citation_count === "number")
    rows.push(["Citations", String(d.citation_count)]);
  if (typeof d.confidence_score === "number")
    rows.push(["Confidence", `${Math.round(d.confidence_score * 100)}%`]);
  if (typeof d.rewritten_query === "string" && d.rewritten_query)
    rows.push(["Rewritten as", d.rewritten_query]);
  const claims = countsLine(d.status_counts);
  if (claims) rows.push(["Statements", claims]);
  const methods = countsLine(d.method_counts);
  if (methods) rows.push(["Decided by", methods]);

  // The node's own measurement, when the server sent one.
  const perf = stage.perf;
  if (perf && perf.llm_calls > 0) {
    rows.push(["LLM calls", String(perf.llm_calls)]);
    const tokens = perf.prompt_tokens + perf.completion_tokens;
    if (tokens > 0) rows.push(["Tokens", tokens.toLocaleString()]);
    if (perf.models.length && !rows.some(([k]) => k === "Model"))
      rows.push(["Model", perf.models.join(", ")]);
  }

  const hasLists =
    (subQuestions?.length ?? 0) > 0 ||
    (sources?.length ?? 0) > 0 ||
    (missing?.length ?? 0) > 0;

  if (!rows.length && !hasLists) {
    return <p className="text-xs text-fg-3">This step reported no additional detail.</p>;
  }

  return (
    <div className="space-y-3">
      {rows.length > 0 && (
        <dl className="space-y-1">
          {rows.map(([k, v]) => (
            <div key={k} className="flex items-baseline justify-between gap-3">
              <dt className="shrink-0 text-xs text-fg-3">{k}</dt>
              <dd className="min-w-0 truncate text-right text-xs font-medium text-fg" title={v}>
                {v}
              </dd>
            </div>
          ))}
        </dl>
      )}

      {subQuestions && subQuestions.length > 0 && (
        <div>
          <h4 className="mb-1 text-xs font-medium text-fg-2">Sub-questions retrieved separately</h4>
          <ol className="list-decimal space-y-0.5 pl-4 text-xs leading-snug text-fg-2 marker:text-fg-3">
            {subQuestions.map((q, i) => (
              <li key={i}>{q}</li>
            ))}
          </ol>
        </div>
      )}

      {sources && sources.length > 0 && (
        <div>
          <h4 className="mb-1 text-xs font-medium text-fg-2">Documents reached</h4>
          <ul className="space-y-0.5">
            {/* Two sources can read the same: a public caller gets every
                withheld file name as one placeholder (Decision 96). */}
            {sources.map((s, i) => (
              <li key={`${i}-${s}`} className="break-words font-mono text-xs text-fg-2">
                {s}
              </li>
            ))}
          </ul>
        </div>
      )}

      {missing && missing.length > 0 && (
        <div>
          <h4 className="mb-1 text-xs font-medium text-warn">Aspects the context did not cover</h4>
          <ul className="list-disc space-y-0.5 pl-4 text-xs leading-snug text-fg-2 marker:text-fg-3">
            {missing.map((m, i) => (
              <li key={i}>{m}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function StageRow({ stage, isLast }: { stage: PipelineStage; isLast: boolean }) {
  const [open, setOpen] = useState(false);

  const done = stage.status === "done";
  const running = stage.status === "running";
  // A stage the run never reached, or the one in flight when it broke. Neither
  // gets a check mark: a check means the stage ran.
  const skipped = stage.status === "skipped";
  const interrupted = stage.status === "interrupted";

  return (
    <li className="relative">
      {/* Connector to the next row. */}
      {!isLast && (
        <span className="absolute bottom-0 left-[1.5625rem] top-7 w-px bg-line" aria-hidden />
      )}

      <div className={`relative flex gap-3 px-4 py-2 ${running ? "bg-accent/[0.06]" : ""}`}>
        <div
          className={`relative z-10 mt-0.5 flex h-[1.125rem] w-[1.125rem] shrink-0 items-center justify-center rounded-full border ${
            done
              ? "border-line-strong bg-surface text-fg-2"
              : running
                ? "border-accent bg-surface text-accent-ink"
                : interrupted
                  ? "border-bad bg-surface text-bad"
                  : "border-line bg-surface text-fg-3"
          }`}
          aria-label={skipped ? "Not reached" : interrupted ? "Interrupted" : undefined}
        >
          {done ? (
            <Check size={11} strokeWidth={2.5} aria-hidden />
          ) : interrupted ? (
            <X size={11} strokeWidth={2.5} aria-hidden />
          ) : skipped ? (
            <Minus size={11} aria-hidden />
          ) : running ? (
            <Loader2 size={11} className="animate-spin" aria-hidden />
          ) : null}
        </div>

        <div className="min-w-0 flex-1">
          <div className="flex items-baseline justify-between gap-3">
            <span
              className={`text-label font-medium ${
                done || running ? "text-fg" : "text-fg-3"
              }`}
            >
              {stage.label}
            </span>
            {done && (
              <span className="tabular shrink-0 text-xs text-fg-3">
                {(stage.duration_ms / 1000).toFixed(1)}s
              </span>
            )}
            {running && <span className="shrink-0 text-xs text-accent-ink">running</span>}
          </div>

          <p className={`mt-0.5 text-xs leading-snug ${done ? "text-fg-2" : "text-fg-3"}`}>
            {done
              ? stage.summary
              : skipped
                ? "Not reached — the run ended before this step"
                : interrupted
                  ? "Interrupted — the run stopped during this step"
                  : stage.description}
          </p>

          {done && (
            <>
              <button
                type="button"
                onClick={() => setOpen((v) => !v)}
                className="mt-1 inline-flex items-center gap-0.5 text-xs font-medium text-fg-3 transition-colors hover:text-fg"
                aria-expanded={open}
              >
                <ChevronDown size={12} aria-hidden className={open ? "rotate-180" : undefined} />
                {open ? "Hide" : "Detail"}
              </button>

              {open && (
                <div className="mt-2 rounded border border-line bg-sunken px-3 py-2.5">
                  <StageDetail stage={stage} />
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </li>
  );
}

interface PipelineTimelineProps {
  stages: PipelineStage[];
  running: boolean;
  elapsedMs: number;
}

/**
 * The live agent timeline.
 *
 * The pipeline takes tens of seconds, and a spinner for that long reads as a
 * hang. Showing each agent's finding as it lands turns the wait into a record
 * of what the engine did: the question classified, decomposed, retrieved
 * against, scored and validated.
 */
export default function PipelineTimeline({
  stages,
  running,
  elapsedMs,
}: PipelineTimelineProps) {
  const doneCount = stages.filter((s) => s.status === "done").length;

  return (
    <section className="panel overflow-hidden" aria-label="Pipeline">
      <div className="panel-head">
        <h2 className="panel-title">Pipeline</h2>
        <span className="tabular text-xs text-fg-3">
          {running ? "Running · " : ""}
          {doneCount} of {stages.length} steps · {(elapsedMs / 1000).toFixed(1)}s
        </span>
      </div>

      {stages.length === 0 && (
        <p className="px-4 py-3 text-xs text-fg-3">Waiting for the engine to plan the run…</p>
      )}

      <ol className="py-2 empty:hidden">
        {stages.map((stage, i) => (
          <StageRow
            key={`${stage.agent}-${stage.seq}-${i}`}
            stage={stage}
            isLast={i === stages.length - 1}
          />
        ))}
      </ol>
    </section>
  );
}
