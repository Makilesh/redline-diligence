"use client";

import { RotateCcw, TriangleAlert } from "lucide-react";

import { failureTitle, isRetryable, type ApiError } from "@/lib/errors";

interface ErrorPanelProps {
  error: ApiError;
  /** Re-asks the same question. Omitted when asking again cannot help. */
  onRetry?: () => void;
}

/**
 * A run that ended without an answer.
 *
 * Nothing is shown in place of the answer — in particular not the streamed
 * draft, which never reached verification. The message is the server's own
 * where it sent one; the request id is what lets the owner find the run in
 * the server log, so it is shown whenever there is one.
 */
export default function ErrorPanel({ error, onRetry }: ErrorPanelProps) {
  const retryable = isRetryable(error.kind) && onRetry;

  return (
    <div role="alert" className="panel border-bad/45 px-5 py-4">
      <h2 className="flex items-center gap-2 text-sm font-semibold text-bad">
        <TriangleAlert size={15} aria-hidden />
        {failureTitle(error.kind)}
      </h2>
      <p className="mt-1.5 max-w-[68ch] text-sm leading-relaxed text-fg-2">{error.message}</p>

      {(retryable || error.requestId) && (
        <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2">
          {retryable && (
            <button
              type="button"
              onClick={onRetry}
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-line-strong bg-surface px-3 text-label font-medium text-fg transition-colors hover:border-fg-3"
            >
              <RotateCcw size={13} aria-hidden />
              Ask again
            </button>
          )}
          {error.requestId && (
            <span className="text-xs text-fg-3">
              Request ID{" "}
              <code className="select-all font-mono text-fg-2">{error.requestId}</code>
            </span>
          )}
        </div>
      )}
    </div>
  );
}
