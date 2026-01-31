/**
 * InteractiveGraph.tsx - Interactive Histogram Visualization Component
 * 
 * Renders a bar chart with two bars per category (for comparing two criteria sets).
 * Features:
 * - Hover hints showing bar values
 * - Click-to-explain functionality (for repair measure)
 * - Admin mode: displays both ground truth and noisy values side-by-side
 * - Ground truth bars are darker and positioned on the left
 * - Legend showing color scheme (only in admin mode)
 */

import { useRef, useState, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { HelpCircle } from 'lucide-react';
import Tooltip from './Tooltip';

/**
 * Bar graph data structure containing categories and their values
 * When admin mode is enabled, includes both noisy (with DP) and true (without DP) values
 */
export interface BarGraphData {
  categories: string[];      // Category labels (e.g., "Criteria set 1", "Criteria set 2")
  values: number[];          // Noisy values (with differential privacy)
  trueValues?: number[];     // Ground truth values (only in admin mode)
}

function formatValue(v: number): string {
  // Keep a stable precision but drop trailing zeros: 1.230 -> 1.23, 375.000 -> 375.
  const s = Number(v).toFixed(3);
  return s.replace(/\.0+$/, '').replace(/(\.[0-9]*?)0+$/, '$1');
}

export default function InteractiveGraph({
  title,
  data,
  showGroundTruth,
  onRequestExplanation,
  interactive = false,
  suppressLegend = false,
  criteriaPopovers,
}: {
  title: string;
  data: BarGraphData;
  showGroundTruth: boolean;
  onRequestExplanation: (data: BarGraphData, title: string, barIndex: number) => Promise<string>;
  interactive?: boolean;
  suppressLegend?: boolean;
  criteriaPopovers?: Record<string, string>;
}) {
  const showLegend = showGroundTruth && !suppressLegend;
  const [hoveredBarIndex, setHoveredBarIndex] = useState<number | null>(null);
  const [hoveredBarType, setHoveredBarType] = useState<'truth' | 'noisy' | null>(null);
  const [isChartHovered, setIsChartHovered] = useState(false);
  const [suppressHint, setSuppressHint] = useState(false);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const [hoveredCaption, setHoveredCaption] = useState<string | null>(null);

  const [showExplanation, setShowExplanation] = useState(false);

  useEffect(() => {
    // Prevent stale/duplicate hint portals when opening/closing the explanation modal.
    setIsChartHovered(false);
    setHoveredBarIndex(null);
    setHoveredBarType(null);
    setHoveredCaption(null);
    setSuppressHint(showExplanation);
  }, [showExplanation]);

  const [explanationText, setExplanationText] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);

  // Prevent duplicate /api/explain calls for a single user click.
  // (Some browsers fire both pointer and mouse events; also bubbling can trigger multiple handlers.)
  const explainInFlightRef = useRef(false);

  const normalizeExplanation = (text: string) => {
    const t = (text ?? '').toString();
    // Some backend/SDK errors leak internal variable names. Present a clear, actionable message instead.
    if (/openaiApiKey/i.test(t) || /api\s*key.*not\s*defined/i.test(t)) {
      return (
        "ChatGPT explanation is unavailable because the OpenAI API key isn't configured for the backend.\n\n" +
        "Set OPENAI_API_KEY in backend/.env (or as an environment variable) and restart the backend."
      );
    }
    return t;
  };

  const triggerExplanation = async (barIndex: number) => {
    if (explainInFlightRef.current) return;
    explainInFlightRef.current = true;
    setIsLoadingExplanation(true);
    setShowExplanation(true);
    setExplanationText('');
    try {
      const text = await onRequestExplanation(data, title, (barIndex ?? 0));
      setExplanationText(normalizeExplanation(text));
    } catch (e: any) {
      const msg =
        typeof e?.message === 'string' && e.message.trim()
          ? e.message
          : 'Sorry — could not generate an explanation right now.';
      setExplanationText(normalizeExplanation(msg));
    } finally {
      setIsLoadingExplanation(false);
      explainInFlightRef.current = false;
    }
  };

  const handleHalfClick = (barIndex: number) => {
    // Allow explanation clicks regardless of "interactive" mode.
    // Do NOT gate on hover state; on first click (or on some devices) hover state may not
    // be set yet, which would prevent any /api/explain request from firing.
    void triggerExplanation(barIndex ?? 0);
  };

  const maxVal = Math.max(1e-9, ...data.values, ...(data.trueValues ?? []));
  const chartHeight = 150; // px
  const containerExtra = 50; // extra room for value label above bars

  // The hint should always be available when hovering over any part of the histogram
  // (bars OR the gray background), regardless of the "interactive" repair setting.
  // Render it in a portal (document.body) so it can't be clipped by overflow/stacking contexts.
  const showHoverHint = isChartHovered && !showExplanation && !suppressHint;

  const criteriaText = hoveredCaption ? (criteriaPopovers?.[hoveredCaption] ?? '') : '';
  const showCriteriaPopover =
    !!hoveredCaption && criteriaText.trim().length > 0 && isChartHovered && !showExplanation;

  const hintNode = showHoverHint && typeof document !== 'undefined'
    ? createPortal(
        <div
          className="fixed z-[9999] pointer-events-none left-0 top-0"
          style={{
            transform: `translate(${cursor.x + 12}px, ${cursor.y + 12}px)`,
          }}
          aria-hidden="true"
        >
          <div className="w-72 rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-base text-white/90 shadow-glowSm info-popover">
            <div className="block font-semibold text-white/95 mb-1">Hint</div>
            <div className="block text-white/80 leading-relaxed font-normal">
              Click on either half of the histogram for explanation on unfairness.
            </div>
          </div>
        </div>,
        document.body,
      )
    : null;

  const criteriaNode = showCriteriaPopover && typeof document !== 'undefined'
    ? createPortal(
        <div
          className="fixed z-[9999] pointer-events-none left-0 top-0"
          style={{ transform: `translate(${cursor.x + 12}px, ${cursor.y + 12}px)` }}
          aria-hidden="true"
        >
          <div className="w-[min(26rem,calc(100vw-2rem))] rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-base text-white/90 shadow-glowSm info-popover">
            <div className="block font-semibold text-white/95 mb-1">{hoveredCaption}</div>
            <div className="block text-white/80 leading-relaxed font-normal whitespace-pre-wrap">
              {criteriaText}
            </div>
          </div>
        </div>,
        document.body,
      )
    : null;

  return (
    <div 
      className="rounded-2xl border border-white/10 bg-white/5 p-5 shadow-glow overflow-visible relative"
      // Hint hover should cover the entire histogram card.
      onMouseEnter={() => setIsChartHovered(true)}
      onPointerEnter={() => setIsChartHovered(true)}
      onMouseLeave={() => {
        setIsChartHovered(false);
        setHoveredBarIndex(null);
        setHoveredBarType(null);
      }}
      onPointerLeave={() => {
        setIsChartHovered(false);
        setHoveredBarIndex(null);
        setHoveredBarType(null);
      }}
      // Keep cursor coordinates fresh (used for the floating hint).
      onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
      onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
    >
      {/* Floating hover hint near cursor (styled like the ? tooltips) */}
      {hintNode}
      {criteriaNode}
      {/* Title row (centered). If title is empty, omit the header. */}
      {title?.trim?.() ? (
        <div className="relative flex items-start justify-center gap-4">
          <h4 className="w-full text-center text-lg font-extrabold text-white">{title}</h4>

          {interactive && (
            <div
              className="absolute right-0 -top-3 flex items-center gap-2 text-white/65"
              // Hovering the Interactive tooltip should NOT show the histogram hint.
              onMouseEnter={() => setSuppressHint(true)}
              onMouseLeave={() => setSuppressHint(false)}
              onPointerEnter={() => setSuppressHint(true)}
              onPointerLeave={() => setSuppressHint(false)}
            >
              <span className="text-sm font-semibold">Interactive</span>
              <Tooltip label="The histogram is updated as Repair MaxSAT Proxy is being calculated.">
                <HelpCircle className="w-5 h-5 text-white/45" />
              </Tooltip>
            </div>
          )}
        </div>
      ) : null}

      <div
        className="relative mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4 overflow-visible"
        // Allow clicking anywhere within the histogram area (including the gap/gray area)
        // and route it to the correct criteria-set explanation.
        onPointerDown={(e) => {
          // Only respond to primary button / primary touch.
          if ((e as any).button !== undefined && (e as any).button !== 0) return;
          const rect = (e.currentTarget as HTMLDivElement).getBoundingClientRect();
          const localX = e.clientX - rect.left;
          const idx = localX < rect.width / 2 ? 0 : 1;
          handleHalfClick(idx);
        }}
      >

        {data.categories.map((cat, i) => {
          const v = data.values[i] ?? 0;
          const trueV = data.trueValues?.[i];

          const h = Math.max(4, (v / maxVal) * chartHeight);

          const hTruth =
            showGroundTruth && typeof trueV === 'number'
              ? Math.max(4, (trueV / maxVal) * chartHeight)
              : null;

          // Muted colors
          // Use a cooler pink (leans toward fuchsia/purple) to better match the UI palette.
          const fillClass = i === 0 ? 'bg-sky-400/70' : 'bg-fuchsia-400/70';
          const truthClass = i === 0 ? 'bg-sky-600/70' : 'bg-fuchsia-600/70';

          return (
            <div key={i} className="flex flex-col items-center">
              <div
                className="relative w-full rounded-2xl border border-white/10 bg-white/5 p-3 overflow-visible cursor-pointer"
                style={{ height: chartHeight + containerExtra }}
              >
                <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[72%] flex items-end justify-center gap-2">
                  {/* Ground truth bar (left, darker) */}
                  {hTruth !== null && (
                    <div className="flex-1 relative">
                      <div className="pointer-events-none absolute left-1/2 -translate-x-1/2 whitespace-nowrap px-1 text-sm font-semibold text-white/90" style={{ bottom: `${hTruth + 4}px` }}>
                        {formatValue(trueV)}
                      </div>
                      <div
                        className={`w-full rounded-t-xl cursor-pointer transition-opacity hover:opacity-80 ${truthClass}`}
                        style={{ height: `${hTruth}px` }}
                        onPointerEnter={() => {
                          setHoveredBarIndex(i);
                          setHoveredBarType('truth');
                        }}
                        onPointerLeave={() => {
                          setHoveredBarIndex((prev) => (prev === i ? null : prev));
                          setHoveredBarType(null);
                        }}
                        onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                        onMouseEnter={() => {
                          setHoveredBarIndex(i);
                          setHoveredBarType('truth');
                        }}
                        onMouseLeave={() => {
                          setHoveredBarIndex((prev) => (prev === i ? null : prev));
                          setHoveredBarType(null);
                        }}
                        onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                        // Click-to-explain is handled by the parent histogram area.
                      />
                    </div>
                  )}

                  {/* Estimated bar (right) */}
                  <div className="flex-1 relative">
                    <div className="pointer-events-none absolute left-1/2 -translate-x-1/2 whitespace-nowrap px-1 text-sm font-semibold text-white/90" style={{ bottom: `${h + 4}px` }}>
                      {formatValue(v)}
                    </div>
                    <div
                      className={`w-full rounded-t-xl cursor-pointer transition-opacity hover:opacity-80 ${fillClass}`}
                      style={{ height: `${h}px` }}
                      onPointerEnter={() => {
                        setHoveredBarIndex(i);
                        setHoveredBarType('noisy');
                      }}
                      onPointerLeave={() => {
                        setHoveredBarIndex((prev) => (prev === i ? null : prev));
                        setHoveredBarType(null);
                      }}
                      onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                      onMouseEnter={() => {
                        setHoveredBarIndex(i);
                        setHoveredBarType('noisy');
                      }}
                      onMouseLeave={() => {
                        setHoveredBarIndex((prev) => (prev === i ? null : prev));
                        setHoveredBarType(null);
                      }}
                      onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                      // Click-to-explain is handled by the parent histogram area.
                    />
                  </div>
                </div>
              </div>

              {/* Category label below the bar */}
              <div
                className="text-center text-base text-white/85 mt-2 chart-caption"
                onMouseEnter={() => {
                  if (criteriaPopovers?.[cat]) {
                    setHoveredCaption(cat);
                    setSuppressHint(true);
                  }
                }}
                onMouseLeave={() => {
                  setHoveredCaption(null);
                  setSuppressHint(false);
                }}
                onPointerEnter={() => {
                  if (criteriaPopovers?.[cat]) {
                    setHoveredCaption(cat);
                    setSuppressHint(true);
                  }
                }}
                onPointerLeave={() => {
                  setHoveredCaption(null);
                  setSuppressHint(false);
                }}
                onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
              >
                {cat}
              </div>
            </div>
          );
        })}
      </div>

      {/* Legend - shown when admin mode is enabled */}
      {showLegend && (
        <div className="mt-6 flex items-center justify-center gap-8">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-sky-600/70 legend-swatch" />
            <span className="text-sm text-white/85 legend-text">True (Criteria set 1)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-sky-400/70 legend-swatch" />
            <span className="text-sm text-white/85 legend-text">Noisy (Criteria set 1)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-fuchsia-600/70 legend-swatch" />
            <span className="text-sm text-white/85 legend-text">True (Criteria set 2)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-fuchsia-400/70 legend-swatch" />
            <span className="text-sm text-white/85 legend-text">Noisy (Criteria set 2)</span>
          </div>
        </div>
      )}

      {/* Explanation modal */}
      {showExplanation && (
        // Render via portal so it is centered in the actual viewport (not affected by
        // any transformed/positioned ancestors).
        typeof document !== 'undefined'
          ? createPortal(
              <div className="fixed inset-0 z-[10000]">
                <div
                  className="absolute inset-0 bg-black/60"
                  onClick={() => setShowExplanation(false)}
                />
                <div className="absolute left-1/2 top-1/2 z-10 w-[min(42rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-white/10 bg-ink-950/95 p-6 shadow-glow max-h-[80vh] overflow-auto info-popover">
                  <div className="flex items-start justify-between gap-4">
                    <h3 className="text-xl font-extrabold text-white">Explanation</h3>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setShowExplanation(false)}
                    >
                      Close
                    </button>
                  </div>

                  <div className="mt-4 rounded-xl border border-white/10 bg-white/5 p-4">
                    {isLoadingExplanation ? (
                      <p className="text-base text-white/75">Generating…</p>
                    ) : (
                      <p className="text-base md:text-lg text-white/85 leading-relaxed whitespace-pre-wrap">
                        {explanationText}
                      </p>
                    )}
                  </div>
                </div>
              </div>,
              document.body,
            )
          : null
      )}
    </div>
  );
}
