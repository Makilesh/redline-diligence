"use client";

import { SearchX } from "lucide-react";

import type { QueryResponse } from "@/lib/types";
import { NOT_FOUND_DETAIL } from "@/lib/verification";

interface NotFoundPanelProps {
  result: QueryResponse;
}

/**
 * The banner above a "not found" answer (Decision 112).
 *
 * The model said the documents do not contain what was asked. That is not an
 * answer, and it is weaker evidence than it reads: the model saw only the
 * passages retrieved for this question, and in round 16 a retrieval filter hid
 * the very schedule that stated the figure while the answer said "the provided
 * documents do not contain" it. So it is styled with the refusal, not with the
 * answers, and says plainly what was and was not searched. The model's
 * explanation, and what it did find, follow in the answer panel.
 */
export default function NotFoundPanel({ result }: NotFoundPanelProps) {
  const attempts = result.rewrite_iterations + 1;

  return (
    <section className="panel overflow-hidden" aria-labelledby="not-found-title">
      <div className="px-5 py-5 sm:px-6">
        <h2 id="not-found-title" className="flex items-start gap-2 text-base font-semibold text-fg">
          <SearchX size={16} className="mt-[3px] shrink-0 text-warn" aria-hidden />
          Not found in the passages searched
        </h2>
        <p className="mt-2 max-w-[68ch] text-sm leading-relaxed text-fg-2">
          {NOT_FOUND_DETAIL} Retrieval ran {attempts} time{attempts === 1 ? "" : "s"}.
        </p>
      </div>

      <div className="border-t border-line bg-sunken px-5 py-4 sm:px-6">
        <h3 className="text-label font-semibold text-fg">Before concluding it is not there</h3>
        <ul className="mt-2 grid list-disc gap-x-8 gap-y-1 pl-4 text-sm leading-relaxed text-fg-2 marker:text-fg-3 sm:grid-cols-2">
          <li>Name the document or schedule you expect the answer to be in.</li>
          <li>Use the language of the filing — &ldquo;customer concentration&rdquo;, not &ldquo;biggest clients&rdquo;.</li>
          <li>Check that the relevant document has been indexed for this deal.</li>
          <li>Ask for one fact at a time rather than a broad summary.</li>
        </ul>
      </div>
    </section>
  );
}
