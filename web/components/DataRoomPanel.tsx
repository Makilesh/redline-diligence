"use client";

import { useState } from "react";
import { AlertTriangle, FileWarning, TriangleAlert } from "lucide-react";

import ChecklistPanel from "@/components/ChecklistPanel";
import TieOutPanel from "@/components/TieOutPanel";
import { prettyFilename } from "@/lib/citations";
import type { DocumentRecord, RiskSignal, Severity } from "@/lib/types";
import { signalLabels } from "@/lib/verification";

interface DataRoomPanelProps {
  documents: DocumentRecord[];
  risks: RiskSignal[];
  /** The deal the tie-out and the checklist read; their tabs say to pick one without it. */
  dealId?: string | null;
}

type Tab = "documents" | "risk" | "tieout" | "checklist";

const SEVERITY_STYLE: Record<Severity, { dot: string; text: string }> = {
  high: { dot: "bg-bad", text: "text-bad" },
  medium: { dot: "bg-warn", text: "text-warn" },
  low: { dot: "bg-ok", text: "text-ok" },
};

/** Turns `change_of_control` into `Change of control`. */
function humanise(signalType: string): string {
  const spaced = signalType.replace(/_/g, " ");
  return spaced.charAt(0).toUpperCase() + spaced.slice(1);
}

function RiskList({ risks }: { risks: RiskSignal[] }) {
  if (!risks.length) {
    return (
      <p className="px-4 py-4 text-label leading-relaxed text-fg-2">
        No risk signals were detected in this deal&apos;s documents.
      </p>
    );
  }

  // Group by type so ten hits of one clause read as one finding rather than
  // ten rows that bury everything else.
  const grouped = new Map<string, RiskSignal[]>();
  for (const risk of risks) {
    const list = grouped.get(risk.signal_type) ?? [];
    list.push(risk);
    grouped.set(risk.signal_type, list);
  }

  return (
    <ul className="divide-y divide-line">
      {[...grouped.entries()].map(([type, group]) => {
        const severity = group[0].severity;
        const style = SEVERITY_STYLE[severity] ?? SEVERITY_STYLE.low;
        const files = [...new Set(group.map((g) => g.source_file))];

        return (
          <li key={type} className="px-4 py-2.5">
            <div className="flex items-baseline justify-between gap-3">
              <div className="flex min-w-0 items-center gap-2">
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${style.dot}`} aria-hidden />
                <span className="truncate text-label font-medium text-fg">{humanise(type)}</span>
              </div>
              <span className={`shrink-0 text-xs font-medium capitalize ${style.text}`}>
                {severity}
              </span>
            </div>
            <div className="tabular mt-0.5 pl-3.5 text-xs text-fg-3">
              {group.length} occurrence{group.length === 1 ? "" : "s"} across{" "}
              {files.length} document{files.length === 1 ? "" : "s"}
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function DocumentList({ documents }: { documents: DocumentRecord[] }) {
  if (!documents.length) {
    return (
      <p className="px-4 py-4 text-label leading-relaxed text-fg-2">
        Nothing is indexed for this deal yet — every question will be refused
        until a document is uploaded.
      </p>
    );
  }

  return (
    <ul className="divide-y divide-line">
      {documents.map((doc) => (
        <li key={doc.doc_id} className="px-4 py-2.5">
          <div
            className={`truncate text-label font-medium ${
              doc.is_current_version ? "text-fg" : "text-fg-2"
            }`}
            title={doc.filename}
          >
            {prettyFilename(doc.filename)}
          </div>
          <div className="tabular mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-fg-3">
            {doc.document_category && <span className="capitalize">{doc.document_category}</span>}
            <span>{doc.chunks_created} chunks</span>
            {doc.has_redline && <span className="text-info">redlined</span>}
            {!doc.is_current_version && (
              <span className="inline-flex items-center gap-1 font-medium text-bad">
                <AlertTriangle size={12} aria-hidden />
                Superseded
              </span>
            )}
          </div>

          {(doc.instruction_like_passages ?? 0) > 0 && (
            // The upload's screen result, kept with the document (Decision 82):
            // a label only — the file is searched as usual, and an answer
            // resting on these passages is never shown as Verified.
            <div
              className="mt-1 flex items-start gap-1.5 text-xs leading-snug text-warn"
              title="Text that reads like instructions to an AI model. The file is searched as usual; an answer resting on these passages is never shown as Verified."
            >
              <FileWarning size={12} className="mt-px shrink-0" aria-hidden />
              <span>
                {doc.instruction_like_passages}{" "}
                {doc.instruction_like_passages === 1 ? "passage reads" : "passages read"} like
                instructions to an AI model
                {signalLabels(doc.instruction_signals ?? []) &&
                  ` (${signalLabels(doc.instruction_signals ?? [])})`}
              </span>
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}

export default function DataRoomPanel({ documents, risks, dealId = null }: DataRoomPanelProps) {
  const [tab, setTab] = useState<Tab>("documents");
  const highRisk = risks.filter((r) => r.severity === "high").length;

  const tabs: {
    id: Tab;
    label: string;
    count?: number;
    alert?: boolean;
  }[] = [
    { id: "documents", label: "Documents", count: documents.length },
    { id: "risk", label: "Risk", count: risks.length, alert: highRisk > 0 },
    // No count: the report reads the whole deal, so it is fetched only when
    // this tab is opened.
    { id: "tieout", label: "Tie-out" },
    // The same for the checklist grid (Decision 95), which reranks every contract.
    { id: "checklist", label: "Checklist" },
  ];

  return (
    <section className="panel overflow-hidden" aria-label="Data room">
      <div className="flex border-b border-line px-2" role="tablist" aria-label="Data room">
        {tabs.map((t) => {
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              id={`dataroom-tab-${t.id}`}
              type="button"
              onClick={() => setTab(t.id)}
              aria-selected={active}
              aria-controls="dataroom-panel"
              role="tab"
              className={`-mb-px inline-flex h-10 items-center gap-1 whitespace-nowrap border-b-2 px-2 text-label font-medium transition-colors ${
                active
                  ? "border-accent text-fg"
                  : "border-transparent text-fg-3 hover:text-fg"
              }`}
            >
              {t.label}
              {t.count !== undefined && (
                <span className="tabular text-xs font-normal text-fg-3">{t.count}</span>
              )}
              {t.alert && (
                <TriangleAlert size={12} className="text-bad" aria-label="high severity present" />
              )}
            </button>
          );
        })}
      </div>

      <div
        id="dataroom-panel"
        role="tabpanel"
        aria-labelledby={`dataroom-tab-${tab}`}
        className="max-h-[24rem] overflow-y-auto"
      >
        {tab === "documents" ? (
          <DocumentList documents={documents} />
        ) : tab === "risk" ? (
          <RiskList risks={risks} />
        ) : tab === "tieout" ? (
          <TieOutPanel dealId={dealId} />
        ) : (
          <ChecklistPanel dealId={dealId} />
        )}
      </div>
    </section>
  );
}
