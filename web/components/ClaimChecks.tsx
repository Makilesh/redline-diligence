"use client";

import { useState } from "react";
import { ChevronDown, FileText, TriangleAlert } from "lucide-react";

import type { ClaimCheck } from "@/lib/types";
import {
  citationMarker,
  claimMarker,
  claimView,
  countClaims,
  evidenceLocation,
  figureView,
  injectionMarker,
  needsReview,
  sortClaimsForReview,
  type ClaimMarker,
  type Tone,
} from "@/lib/verification";

const TONE_TEXT: Record<Tone, string> = {
  ok: "text-ok",
  warn: "text-warn",
  bad: "text-bad",
  neutral: "text-fg-3",
};

function ClaimRow({ check }: { check: ClaimCheck }) {
  const view = claimView(check);
  const markers = [claimMarker(check), citationMarker(check), injectionMarker(check)].filter(
    (m): m is ClaimMarker => m !== null,
  );
  const location = evidenceLocation(check);

  // Two columns on a wide panel: the verdict in a fixed gutter, the statement
  // and its evidence beside it, so a reader can run down the verdicts alone.
  return (
    <li
      className="grid gap-x-4 gap-y-1 py-3 first:pt-0 last:pb-0 sm:grid-cols-[7.5rem_minmax(0,1fr)]"
      data-status={check.status}
    >
      <div className="flex flex-wrap items-baseline gap-x-2 sm:block">
        <div className={`text-label font-semibold ${TONE_TEXT[view.tone]}`}>{view.label}</div>
        {view.method && <div className="text-xs text-fg-3">via {view.method}</div>}
      </div>

      <div className="min-w-0">
        <p className="text-sm leading-relaxed text-fg">{check.claim}</p>

        <p className={`mt-0.5 text-label leading-snug ${TONE_TEXT[view.tone]}`}>
          {view.meaning}
          {/* The checker's own reason is more specific than the generic meaning
              whenever it says something beyond "every figure appears". */}
          {check.reason && check.status !== "supported" && (
            <span className="text-fg-2"> — {check.reason}</span>
          )}
        </p>

        {/* Beside the verdict, not instead of it: the judge may still have
            confirmed the statement. */}
        {markers.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5">
            {markers.map((marker) => (
              <span
                key={marker.label}
                title={marker.title}
                className="inline-flex items-center gap-1 text-xs font-medium text-warn"
              >
                <TriangleAlert size={12} className="shrink-0" aria-hidden />
                {marker.label}
              </span>
            ))}
          </div>
        )}

        {check.numbers.length > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-0.5 text-xs">
            {check.numbers.map((figure, i) => {
              const fv = figureView(figure);
              return (
                <span
                  key={`${figure.raw}-${i}`}
                  title={fv.title}
                  className="inline-flex items-baseline gap-1.5"
                >
                  <span className="tabular font-mono text-fg">{figure.raw}</span>
                  <span className={TONE_TEXT[fv.tone]}>{fv.label}</span>
                </span>
              );
            })}
          </div>
        )}

        {check.evidence ? (
          <figure className="mt-2 rounded border border-line bg-sunken px-3 py-2">
            <blockquote className="text-label leading-relaxed text-fg-2">
              &ldquo;{check.evidence}&rdquo;
            </blockquote>
            {location && (
              <figcaption className="mt-1 truncate text-xs text-fg-3">{location}</figcaption>
            )}
          </figure>
        ) : (
          // A judge's verdict names its document without quoting a passage.
          location && (
            <p className="mt-1.5 flex items-center gap-1.5 text-xs text-fg-3">
              <FileText size={12} className="shrink-0" aria-hidden />
              <span className="truncate">{location}</span>
            </p>
          )
        )}
      </div>
    </li>
  );
}

interface ClaimChecksProps {
  checks: ClaimCheck[];
}

/**
 * The per-statement verification record.
 *
 * The badge in the answer header compresses this into one word; this is the
 * evidence behind it — every statement the validator extracted, what it
 * decided, how, and the passage the decision rests on. Statements that need
 * attention are listed first and always visible; the supported ones fold away
 * behind a count so a long, clean answer does not bury the one weak claim.
 */
export default function ClaimChecks({ checks }: ClaimChecksProps) {
  const [showSupported, setShowSupported] = useState(false);
  if (checks.length === 0) return null;

  const counts = countClaims(checks);
  const ordered = sortClaimsForReview(checks);
  // A supported claim whose citation does not hold its figure is not folded
  // away with the rest: the reader would open the wrong source (Decision 78).
  // Nor is one whose figure only instruction-like text states (Decision 76).
  const attention = ordered.filter(needsReview);
  const supported = ordered.filter((c) => !needsReview(c));

  const summary: [number, string, Tone][] = [
    [counts.supported, "supported", "ok"],
    [counts.contradicted, "contradicted", "bad"],
    [counts.unsupported, "unsupported", "bad"],
    [counts.unverified, "unverified", "warn"],
  ];

  return (
    <section className="border-t border-line px-5 py-4 sm:px-6" aria-label="Claim checks">
      <div className="mb-3 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="text-label font-semibold text-fg">
          {counts.total} statement{counts.total === 1 ? "" : "s"} checked
        </h2>
        {summary
          .filter(([n]) => n > 0)
          .map(([n, label, tone]) => (
            <span key={label} className={`tabular text-xs font-medium ${TONE_TEXT[tone]}`}>
              {n} {label}
            </span>
          ))}
      </div>

      {attention.length > 0 && (
        <ul className="divide-y divide-line">
          {attention.map((c, i) => (
            <ClaimRow key={`a-${i}`} check={c} />
          ))}
        </ul>
      )}

      {supported.length > 0 && (
        <div className={attention.length > 0 ? "mt-3 border-t border-line pt-3" : ""}>
          <button
            type="button"
            onClick={() => setShowSupported((v) => !v)}
            aria-expanded={showSupported}
            className="inline-flex items-center gap-1 text-label font-medium text-fg-2 transition-colors hover:text-fg"
          >
            <ChevronDown
              size={14}
              aria-hidden
              className={showSupported ? "rotate-180" : undefined}
            />
            {showSupported ? "Hide" : "Show"} {supported.length} supported statement
            {supported.length === 1 ? "" : "s"} and their evidence
          </button>
          {showSupported && (
            <ul className="mt-3 divide-y divide-line">
              {supported.map((c, i) => (
                <ClaimRow key={`s-${i}`} check={c} />
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
