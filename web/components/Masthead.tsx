"use client";

import { useEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

import { BRAND } from "@/lib/brand";
import type { BudgetStatus, Deal } from "@/lib/types";
import { useActiveSandbox } from "@/lib/useSandbox";

interface MastheadProps {
  deals: Deal[];
  activeDealId: string | null;
  onSelectDeal: (dealId: string) => void;
  budget: BudgetStatus;
}

/** "aurora_vertex_2024" -> "Aurora Vertex 2024"; a name with spaces or capitals is kept as written. */
export function displayDealName(name: string): string {
  if (!/^[a-z0-9]+(_[a-z0-9]+)+$/.test(name)) return name;
  return name
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

/**
 * The engine's daily model quota, at a glance.
 *
 * Worth the masthead space because quota exhaustion is silent otherwise:
 * synthesis degrades to a smaller model and the only visible symptom is a
 * subtly worse answer. Surfacing the pressure explains the degradation before
 * it is mistaken for a model failure.
 */
function BudgetMeter({ budget }: { budget: BudgetStatus }) {
  const entries = Object.entries(budget);
  if (!entries.length) return null;

  const used = entries.reduce((sum, [, v]) => sum + (v.used ?? 0), 0);
  const limit = entries.reduce((sum, [, v]) => sum + (v.limit ?? 0), 0);
  if (!limit) return null;

  const pct = used / limit;
  const tone = pct < 0.7 ? "text-fg" : pct < 0.95 ? "text-warn" : "text-bad";
  const barTone = pct < 0.7 ? "bg-fg-3" : pct < 0.95 ? "bg-warn" : "bg-bad";

  return (
    <div
      className="hidden items-center gap-2 text-xs text-fg-3 md:flex"
      title={entries
        .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v.remaining}/${v.limit} left`)
        .join("\n")}
    >
      <span>Model quota</span>
      <div className="h-1 w-14 overflow-hidden rounded-sm bg-line" aria-hidden>
        <div
          className={`h-full ${barTone}`}
          style={{ width: `${Math.max(1 - pct, 0) * 100}%` }}
        />
      </div>
      <span className={`tabular font-medium ${tone}`}>
        {limit - used} left
      </span>
    </div>
  );
}

function DealSwitcher({
  deals,
  activeDealId,
  onSelectDeal,
}: Omit<MastheadProps, "budget">) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  // Close on any click outside, and on Escape. A dropdown that traps the user
  // is worse than no dropdown.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const active = deals.find((d) => d.deal_id === activeDealId);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className="inline-flex h-8 max-w-[16rem] items-center gap-2 rounded-md border border-line bg-surface px-2.5 text-left transition-colors hover:border-line-strong"
      >
        <span className="hidden text-xs text-fg-3 sm:inline">Deal</span>
        <span className="truncate text-label font-medium text-fg">
          {active ? displayDealName(active.deal_name) : "Select a deal"}
        </span>
        {active && (
          <span className="tabular shrink-0 text-xs text-fg-3">
            {active.document_count} docs
          </span>
        )}
        <ChevronDown size={14} className="shrink-0 text-fg-3" aria-hidden />
      </button>

        {open && (
          <ul
            role="listbox"
            className="menu absolute right-0 top-full z-40 mt-1 max-h-80 w-72 overflow-y-auto py-1"
          >
            {deals.length === 0 && (
              <li className="px-3 py-3 text-label text-fg-3">
                No deals are indexed yet.
              </li>
            )}
            {deals.map((deal) => (
              <li key={deal.deal_id}>
                <button
                  type="button"
                  role="option"
                  aria-selected={deal.deal_id === activeDealId}
                  onClick={() => {
                    onSelectDeal(deal.deal_id);
                    setOpen(false);
                  }}
                  className="flex w-full items-center gap-2.5 px-3 py-2 text-left transition-colors hover:bg-sunken"
                >
                  <Check
                    size={14}
                    aria-hidden
                    className={`shrink-0 ${
                      deal.deal_id === activeDealId
                        ? "text-accent-ink"
                        : "text-transparent"
                    }`}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-baseline gap-2">
                      <span className="truncate text-label font-medium text-fg">
                        {displayDealName(deal.deal_name)}
                      </span>
                      {deal.is_sandbox && (
                        <span className="shrink-0 text-xs text-info">temporary</span>
                      )}
                    </div>
                    <div className="tabular truncate text-xs text-fg-3">
                      {deal.document_count} document
                      {deal.document_count === 1 ? "" : "s"} indexed
                    </div>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
    </div>
  );
}

export default function Masthead({
  deals,
  activeDealId,
  onSelectDeal,
  budget,
}: MastheadProps) {
  // `GET /deals` hides sandbox deals from public callers, so this tab's own
  // sandbox is merged in from the client side — the only place its id is known.
  const sandbox = useActiveSandbox();
  const switchable =
    sandbox && !deals.some((d) => d.deal_id === sandbox.deal_id)
      ? [...deals, sandbox]
      : deals;

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-surface">
      <div className="mx-auto flex h-12 max-w-[1400px] items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <a href="/" className="flex items-center gap-2">
            {/* Wordmark. The diamond matches the favicon. */}
            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-sm bg-accent" aria-hidden>
              <span className="block h-2 w-2 rotate-45 bg-surface" />
            </span>
            <span className="text-[0.9375rem] font-semibold text-fg">
              {BRAND.name}
            </span>
          </a>

          <span className="hidden h-4 w-px bg-line md:block" aria-hidden />

          <span className="hidden truncate text-xs text-fg-3 md:block">
            {BRAND.tagline}
          </span>
        </div>

        <div className="flex items-center gap-4">
          <BudgetMeter budget={budget} />
          <DealSwitcher
            deals={switchable}
            activeDealId={activeDealId}
            onSelectDeal={onSelectDeal}
          />
        </div>
      </div>
    </header>
  );
}
