"use client";

import { useCallback, useRef, useState } from "react";
import { AlertTriangle, Calculator, FileText } from "lucide-react";

import { citationLabel, prettyFilename, type ParsedCitation } from "@/lib/citations";

interface CitationPillProps {
  citation: ParsedCitation;
  /** Scrolls the matching row in the sources rail into view and flashes it. */
  onSelect?: (index: number) => void;
}

/**
 * An inline superscript citation marker with a hover card.
 *
 * The card is positioned `fixed` from the pill's measured rect rather than
 * absolutely inside a relative wrapper. Absolute positioning is simpler but
 * gets clipped: citations land inside table cells and list items, and the
 * answer's table wrapper sets `overflow-x: auto`, which would crop the card to
 * the cell it opened from.
 */
export default function CitationPill({ citation, onSelect }: CitationPillProps) {
  const ref = useRef<HTMLAnchorElement>(null);
  const [coords, setCoords] = useState<{ x: number; y: number } | null>(null);

  const show = useCallback(() => {
    const rect = ref.current?.getBoundingClientRect();
    if (!rect) return;
    setCoords({ x: rect.left + rect.width / 2, y: rect.top });
  }, []);

  const hide = useCallback(() => setCoords(null), []);

  const label = citationLabel(citation);

  return (
    <>
      <a
        ref={ref}
        href={`#cite-${citation.index}`}
        className={`cite-pill ${citation.isStale ? "cite-pill-stale" : ""}`}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        onClick={(e) => {
          e.preventDefault();
          onSelect?.(citation.index);
        }}
        aria-label={`Source ${citation.index}: ${citation.sourceFile}${
          label ? `, ${label}` : ""
        }`}
      >
        {citation.index}
      </a>

      {coords && (
        <div
          role="tooltip"
          className="pointer-events-none fixed z-50 w-[20rem] max-w-[calc(100vw-1.5rem)] -translate-x-1/2 -translate-y-full"
          style={{ left: coords.x, top: coords.y - 8 }}
        >
          <div className="menu px-3 py-2.5">
            <div className="flex items-start gap-2">
              <span
                className={`mt-0.5 shrink-0 ${citation.isStale ? "text-bad" : "text-fg-3"}`}
                aria-hidden
              >
                {citation.isStale ? (
                  <AlertTriangle size={14} />
                ) : citation.isComputed ? (
                  <Calculator size={14} />
                ) : (
                  <FileText size={14} />
                )}
              </span>

              <div className="min-w-0 flex-1">
                <div className="truncate text-label font-semibold text-fg">
                  {prettyFilename(citation.sourceFile)}
                </div>
                {label && (
                  <div className="mt-0.5 text-xs leading-snug text-fg-2">{label}</div>
                )}

                {(citation.isComputed ||
                  citation.isStale ||
                  citation.record?.content_type === "table") && (
                  <div className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 text-xs font-medium">
                    {citation.isComputed && <span className="text-info">Computed figure</span>}
                    {citation.isStale && <span className="text-bad">Superseded version</span>}
                    {citation.record?.content_type === "table" && (
                      <span className="text-fg-2">From a table</span>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
