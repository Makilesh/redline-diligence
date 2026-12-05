"use client";

import { AlertTriangle, Calculator, FileSpreadsheet, FileText, Presentation } from "lucide-react";

import { citationLabel, prettyFilename, type ParsedCitation } from "@/lib/citations";

interface SourcesRailProps {
  citations: ParsedCitation[];
  /** Index most recently clicked in the answer body; flashes that row. */
  highlighted: number | null;
}

/** Picks an icon from the filename extension, falling back to a document. */
function iconFor(citation: ParsedCitation): React.ElementType {
  if (citation.isComputed) return Calculator;
  const name = citation.sourceFile.toLowerCase();
  if (/\.(xlsx?|csv)$/.test(name) || citation.sheet) return FileSpreadsheet;
  if (/\.pptx?$/.test(name) || citation.slide !== null) return Presentation;
  return FileText;
}

export default function SourcesRail({ citations, highlighted }: SourcesRailProps) {
  if (!citations.length) {
    return (
      <section className="panel" aria-label="Sources">
        <div className="panel-head">
          <h2 className="panel-title">Sources</h2>
        </div>
        <p className="px-4 py-3 text-label leading-relaxed text-fg-2">
          No inline citations were parsed from this answer.
        </p>
      </section>
    );
  }

  return (
    <section className="panel overflow-hidden" aria-label="Sources">
      <div className="panel-head">
        <h2 className="panel-title">Sources</h2>
        <span className="tabular text-xs text-fg-3">{citations.length}</span>
      </div>

      <ol className="divide-y divide-line">
        {citations.map((citation) => {
          const Icon = iconFor(citation);
          const label = citationLabel(citation);
          const isHighlighted = highlighted === citation.index;

          return (
            <li
              key={citation.index}
              id={`cite-${citation.index}`}
              // Offsets the sticky masthead when the answer links here.
              className={`scroll-mt-20 px-4 py-2.5 transition-colors duration-300 ${
                isHighlighted ? "bg-accent/10" : "hover:bg-sunken"
              }`}
            >
              <div className="flex items-start gap-3">
                <span
                  className={`tabular mt-px w-5 shrink-0 text-right text-label font-semibold ${
                    citation.isStale ? "text-bad" : "text-accent-ink"
                  }`}
                >
                  {citation.index}
                </span>

                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <Icon size={14} className="shrink-0 text-fg-3" aria-hidden />
                    <span className="truncate text-label font-medium text-fg">
                      {prettyFilename(citation.sourceFile)}
                    </span>
                  </div>

                  {label && (
                    <div className="mt-0.5 truncate text-xs text-fg-3">{label}</div>
                  )}

                  {citation.isStale && (
                    <div className="mt-1 inline-flex items-center gap-1 text-xs font-medium text-bad">
                      <AlertTriangle size={12} aria-hidden />
                      Superseded
                    </div>
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
