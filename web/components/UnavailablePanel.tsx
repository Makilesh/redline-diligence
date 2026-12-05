"use client";

import { CloudOff, RotateCcw } from "lucide-react";

import type { QueryResponse } from "@/lib/types";

interface UnavailablePanelProps {
  result: QueryResponse;
  onRetry?: () => void;
}

/**
 * The `synthesis_failed` outcome: retrieval ran, but no language model returned
 * a usable answer.
 *
 * Deliberately not the refusal surface. A refusal is a judgment that the data
 * room does not support an answer; this is an outage that says nothing about
 * the question. Presenting it as a refusal would teach the reader that the
 * documents lack something they may well contain. The synthesizer's apology
 * text is not shown — it is not an answer and was never verified.
 */
export default function UnavailablePanel({ result, onRetry }: UnavailablePanelProps) {
  return (
    <section className="panel px-5 py-5 sm:px-6" aria-labelledby="unavailable-title">
      <h2 id="unavailable-title" className="flex items-start gap-2 text-base font-semibold text-fg">
        <CloudOff size={16} className="mt-[3px] shrink-0 text-fg-3" aria-hidden />
        No answer — the language models did not respond
      </h2>
      <p className="mt-2 max-w-[68ch] text-sm leading-relaxed text-fg-2">
        The documents were searched, but every model the engine tried failed to
        return a usable answer, so nothing was written and nothing was verified.
        This is a service problem, not a finding about your question or the data
        room. Asking again in a minute usually works.
      </p>

      <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2">
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-line-strong bg-surface px-3 text-label font-medium text-fg transition-colors hover:border-fg-3"
          >
            <RotateCcw size={13} aria-hidden />
            Ask again
          </button>
        )}
        {result.request_id && (
          <span className="text-xs text-fg-3">
            Request ID{" "}
            <code className="select-all font-mono text-fg-2">{result.request_id}</code>
          </span>
        )}
      </div>
    </section>
  );
}
