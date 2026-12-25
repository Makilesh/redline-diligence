"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, EyeOff, Loader2, Square } from "lucide-react";

/**
 * One example per query type the classifier routes differently, so the examples
 * double as documentation of what the engine actually does with a question.
 * Mirrors EXAMPLE_QUERIES in `app/components/query_interface.py`.
 */
export const EXAMPLES: { type: string; query: string }[] = [
  {
    type: "Multi-hop",
    query:
      "What is the Section 280G excise tax exposure and which executives trigger it?",
  },
  {
    type: "Financial",
    query:
      "What was the total revenue in FY2023 and how does it compare to FY2022?",
  },
  {
    type: "Legal",
    query:
      "What are the key change of control provisions in the merger agreement?",
  },
  {
    type: "Comparative",
    query:
      "Compare the FY2023 EBITDA margin reported in the financial statements with the quality of earnings report.",
  },
  {
    type: "Summary",
    query: "Summarize the key points of the March 2024 board strategic review.",
  },
];

/**
 * Whether to offer the PII toggle at all. Off unless the build opts in: on the
 * public demo the server forces include_pii to false for every non-admin
 * caller, so a toggle there would promise something it cannot deliver. Inlined
 * at build time like every NEXT_PUBLIC_ variable.
 */
const PII_TOGGLE_ENABLED = process.env.NEXT_PUBLIC_ENABLE_PII_TOGGLE === "1";

interface AskBarProps {
  onSubmit: (query: string, includePii: boolean) => void;
  onCancel: () => void;
  running: boolean;
  disabled: boolean;
  /** Renders the tall hero treatment on the landing state, compact once answered. */
  variant: "hero" | "compact";
  initialValue?: string;
}

export default function AskBar({
  onSubmit,
  onCancel,
  running,
  disabled,
  variant,
  initialValue = "",
}: AskBarProps) {
  const [value, setValue] = useState(initialValue);
  const [includePii, setIncludePii] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Grow with the content instead of scrolling inside a fixed box. A
  // multi-fact due-diligence question routinely runs past one line, and hiding
  // half of it behind a scrollbar while the user is still composing is worse
  // than the extra height.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [value]);

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed || running || disabled) return;
    onSubmit(trimmed, PII_TOGGLE_ENABLED && includePii);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter sends, Shift+Enter breaks the line — the convention every chat
    // surface has trained users into.
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const isHero = variant === "hero";

  return (
    <div className="w-full">
      {/* Focus is shown on the whole field, not the bare textarea: a 1px
          accent border plus a 1px accent ring, so it reads at a glance in
          both modes without a glow. */}
      <div className="rounded-md border border-line-strong bg-surface transition-colors focus-within:border-accent focus-within:shadow-[0_0_0_1px_var(--color-accent)]">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          rows={1}
          placeholder={
            disabled
              ? "Select a deal to begin…"
              : "Ask about this deal's documents…"
          }
          aria-label="Ask a question about the data room"
          className={`ask-input block w-full resize-none bg-transparent px-4 text-fg placeholder:text-fg-3 focus:outline-none disabled:cursor-not-allowed ${
            isHero ? "min-h-[3.25rem] pt-3.5 text-base leading-relaxed" : "pt-3 text-[0.9375rem] leading-normal"
          }`}
        />

        <div className="flex items-center justify-between gap-3 px-3 pb-2.5 pt-1">
          {PII_TOGGLE_ENABLED ? (
            <button
              type="button"
              onClick={() => setIncludePii((v) => !v)}
              aria-pressed={includePii}
              title="Include PII-flagged content (HR records, salary data). Excluded by default; every authorized use is written to the audit log."
              className={`inline-flex h-7 items-center gap-1.5 rounded border px-2 text-xs font-medium transition-colors ${
                includePii
                  ? "border-warn/50 bg-warn/10 text-warn"
                  : "border-line text-fg-2 hover:border-line-strong hover:text-fg"
              }`}
            >
              <EyeOff size={12} aria-hidden />
              {includePii ? "PII included" : "PII excluded"}
            </button>
          ) : (
            // Keeps the send controls pinned right when the toggle is absent.
            <span />
          )}

          <div className="flex items-center gap-3">
            <span className="hidden text-xs text-fg-3 sm:inline">
              {running ? "Running…" : "Enter to send · Shift+Enter for a new line"}
            </span>

            {running ? (
              <button
                type="button"
                onClick={onCancel}
                aria-label="Stop the running query"
                className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-line-strong text-fg-2 transition-colors hover:border-bad hover:text-bad"
              >
                <Square size={12} className="fill-current" aria-hidden />
              </button>
            ) : (
              <button
                type="button"
                onClick={submit}
                disabled={!value.trim() || disabled}
                aria-label="Run the query"
                className="inline-flex h-8 w-8 items-center justify-center rounded-md bg-accent text-on-accent transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:bg-line disabled:text-fg-3"
              >
                {disabled ? (
                  <Loader2 size={15} className="animate-spin" aria-hidden />
                ) : (
                  <ArrowUp size={16} aria-hidden />
                )}
              </button>
            )}
          </div>
        </div>
      </div>

      {isHero && (
        <div className="mt-6">
          <h2 className="text-xs font-medium text-fg-3">Example questions</h2>
          <ul className="mt-2 divide-y divide-line overflow-hidden rounded-md border border-line bg-surface">
            {EXAMPLES.map((ex) => (
              <li key={ex.type}>
                <button
                  type="button"
                  onClick={() => {
                    setValue(ex.query);
                    textareaRef.current?.focus();
                  }}
                  disabled={disabled}
                  className="group flex w-full flex-col gap-0.5 px-4 py-2.5 text-left transition-colors hover:bg-sunken disabled:cursor-not-allowed disabled:opacity-50 sm:flex-row sm:items-baseline sm:gap-4"
                >
                  <span className="w-24 shrink-0 text-xs text-fg-3">{ex.type}</span>
                  <span className="text-sm text-fg-2 group-hover:text-fg">{ex.query}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
