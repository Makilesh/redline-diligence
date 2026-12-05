"use client";

import { CircleSlash } from "lucide-react";

import type { QueryResponse } from "@/lib/types";

interface RefusalPanelProps {
  result: QueryResponse;
}

/**
 * The refusal surface.
 *
 * A refusal is a designed outcome here, not a failure — the engine's premise is
 * that a confident wrong number can misprice a deal, so declining is the
 * correct behaviour when retrieval comes back thin. It is presented as a
 * deliberate decision with its evidence (the quality score that triggered it,
 * the number of attempts made) rather than as an error, because styling it like
 * one would teach the reader to distrust the very behaviour that protects them.
 */
export default function RefusalPanel({ result }: RefusalPanelProps) {
  const score = result.context_quality_score;
  const attempts = result.rewrite_iterations + 1;

  return (
    <section className="panel overflow-hidden" aria-labelledby="refusal-title">
      <div className="px-5 py-5 sm:px-6">
        <h2 id="refusal-title" className="flex items-start gap-2 text-base font-semibold text-fg">
          <CircleSlash size={16} className="mt-[3px] shrink-0 text-warn" aria-hidden />
          Declined — the data room does not support an answer
        </h2>
        <p className="mt-2 max-w-[68ch] text-sm leading-relaxed text-fg-2">
          Retrieval ran {attempts} time{attempts === 1 ? "" : "s"}, reformulating
          the question between attempts, and no passage scored high enough to
          ground an answer. Rather than assemble a plausible one from weak
          context, the pipeline stopped.
        </p>

        <dl className="mt-4 flex flex-wrap gap-x-8 gap-y-2 border-t border-line pt-3">
          <div>
            <dt className="text-xs text-fg-3">Best context quality</dt>
            <dd className="mt-0.5 text-sm font-semibold text-warn">{score.toFixed(2)}</dd>
          </div>
          <div>
            <dt className="text-xs text-fg-3">Retrieval attempts</dt>
            <dd className="mt-0.5 text-sm font-semibold text-fg">{attempts}</dd>
          </div>
          <div>
            <dt className="text-xs text-fg-3">Elapsed</dt>
            <dd className="mt-0.5 text-sm font-semibold text-fg">
              {(result.total_latency_ms / 1000).toFixed(1)}s
            </dd>
          </div>
        </dl>
      </div>

      <div className="border-t border-line bg-sunken px-5 py-4 sm:px-6">
        <h3 className="text-label font-semibold text-fg">What usually fixes this</h3>
        <ul className="mt-2 grid list-disc gap-x-8 gap-y-1 pl-4 text-sm leading-relaxed text-fg-2 marker:text-fg-3 sm:grid-cols-2">
          <li>Name the document or section you expect the answer to be in.</li>
          <li>Ask for one fact at a time rather than a broad summary.</li>
          <li>Check that the relevant document has been indexed for this deal.</li>
          <li>Use the language of the filing — &ldquo;indemnification cap&rdquo;, not &ldquo;liability limit&rdquo;.</li>
        </ul>
      </div>
    </section>
  );
}
