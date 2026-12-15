/**
 * InteractiveGraph.tsx - Interactive Histogram Visualization Component
 * 
 * Renders a bar chart with two bars per category (for comparing two criteria sets).
 * Features:
 * - Hover hints showing bar values
 * - Click-to-explain functionality (for repair measure)
 * - Error-bar whiskers (+/-1 std of the DP noise) on the noisy values
 * - Admin mode: displays both ground truth and noisy values side-by-side
 * - Ground truth bars are darker and positioned on the left
 * - Legend showing color scheme (only in admin mode)
 */

import { useEffect, useRef, useState } from 'react';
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
  stdValues?: (number | null)[]; // Std of the DP noise per bar (error bars)
  // Mean |release - truth| over the DP repetitions, with the observed range. Needs the
  // non-private value, so admin mode only. Consumed by the privacy-accuracy trade-off panel.
  measuredError?: { mean: number[]; min: number[]; max: number[]; runs: number } | null;
}

/**
 * Diagonal darker-line hatch used to visually mark noisy (DP-estimated) bars so they are
 * distinguishable from the solid true-value bars. Applied as `backgroundImage`, so it layers
 * on top of the bar's fill color and works in both light and dark themes.
 *
 * This is a repeated 8x8 SVG tile rather than a `repeating-linear-gradient`: an angled gradient
 * is evaluated continuously across the element, so each stripe lands on a different sub-pixel
 * offset and the lines come out visibly uneven. A tile is rasterized once and repeated, so every
 * line is identical no matter the element's size. The two corner strokes complete the diagonals
 * that run off the tile edges, keeping the pattern seamless across tile boundaries.
 */
const NOISY_HATCH_TILE =
  '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">' +
  '<path d="M-1 1 l2 -2 M0 8 l8 -8 M7 9 l2 -2" stroke="rgba(0,0,0,0.30)" stroke-width="1" fill="none"/>' +
  '</svg>';

export const NOISY_HATCH = `url("data:image/svg+xml,${encodeURIComponent(NOISY_HATCH_TILE)}")`;

function formatValue(v: number): string {
  // Keep a stable precision but drop trailing zeros: 1.230 -> 1.23, 375.000 -> 375.
  const s = Number(v).toFixed(3);
  return s.replace(/\.0+$/, '').replace(/(\.[0-9]*?)0+$/, '$1');
}

/**
 * Returns appropriate text size class for a value label, by digit count so the size scales with
 * the number's magnitude. Sizes are enlarged for readability: ≤3 digits (e.g. "0.244") largest,
 * one step down at 4 digits, two down at 5+ digits.
 */
function getTextSizeClass(label: string): string {
  const digits = (label.match(/\d/g) ?? []).length;
  if (digits >= 5) {
    return 'text-base md:text-lg';
  } else if (digits >= 4) {
    return 'text-lg md:text-xl';
  } else {
    return 'text-lg md:text-xl';
  }
}

export default function InteractiveGraph({
  title,
  data,
  showGroundTruth,
  onRequestExplanation,
  interactive = false,
  suppressLegend = false,
  criteriaPopovers,
  colorScheme = 'criteria',
  compactLabels = false,
}: {
  title: string;
  data: BarGraphData;
  showGroundTruth: boolean;
  onRequestExplanation?: (data: BarGraphData, title: string, barIndex: number) => Promise<string>;
  interactive?: boolean;
  suppressLegend?: boolean;
  criteriaPopovers?: Record<string, string>;
  colorScheme?: 'criteria' | 'models';
  compactLabels?: boolean;
}) {
  const showLegend = showGroundTruth && !suppressLegend;
  // Track light/dark theme so the std error bars stay visible in light mode.
  const [isLight, setIsLight] = useState(false);
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const update = () => setIsLight(document.body.classList.contains('theme-light'));
    update();
    const obs = new MutationObserver(update);
    obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    return () => obs.disconnect();
  }, []);
  // Dark grey on the light theme (the one the paper figures are captured in). The dark theme
  // puts the upper half of the whisker against a near-black card, where a dark grey would
  // disappear, so it steps up to a mid grey there rather than switching to white.
  const stdBarColor = isLight ? '#3f3f46' : '#a1a1aa';
  const [hoveredBarIndex, setHoveredBarIndex] = useState<number | null>(null);
  const [hoveredBarType, setHoveredBarType] = useState<'truth' | 'noisy' | null>(null);
  const [isChartHovered, setIsChartHovered] = useState(false);
  const [suppressHint, setSuppressHint] = useState(false);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [hoveredCaption, setHoveredCaption] = useState<string | null>(null);

  const [showExplanation, setShowExplanation] = useState(false);
  const [explanationText, setExplanationText] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);

  // Prevent duplicate /api/explain calls for a single user click.
  // (Some browsers fire both pointer and mouse events; also bubbling can trigger multiple handlers.)
  const explainInFlightRef = useRef(false);

  // Clear hover state when explanation closes to prevent leftover hint popups
  useEffect(() => {
    if (!showExplanation) {
      setIsChartHovered(false);
      setHoveredBarIndex(null);
      setHoveredBarType(null);
      setHoveredCaption(null);
    }
  }, [showExplanation]);

  const normalizeExplanation = (text: string) => {
    const t = (text ?? '').toString();
    // Some backend/SDK errors leak internal variable names. Present a clear, actionable message instead.
    if (/openaiApiKey/i.test(t) || /api\s*key.*not\s*defined/i.test(t)) {
      return (
        "Gemini explanation is unavailable because the Gemini API key isn't configured for the backend.\n\n" +
        "Set GEMINI_API_KEY in backend/.env (or as an environment variable) and restart the backend."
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
      if (!onRequestExplanation) return;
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
    if (!onRequestExplanation) return;
    void triggerExplanation(barIndex ?? 0);
  };

  // Include the whisker's upper end so error-bar caps stay inside the chart area.
  const valuePlusStd = data.values.map((v, i) => v + (data.stdValues?.[i] ?? 0));
  const maxVal = Math.max(1e-9, ...valuePlusStd, ...(data.trueValues ?? []));
  const chartHeight = 150; // px
  const containerExtra = 50; // extra room for value label above bars

  // The hint should always be available when hovering over any part of the histogram
  // (bars OR the gray background), regardless of the "interactive" repair setting.
  // Render it in a portal (document.body) so it can't be clipped by overflow/stacking contexts.
  const explainable = !!onRequestExplanation;

  // If we're already showing a criteria popover, suppress the generic hint.
  const criteriaText = hoveredCaption ? (criteriaPopovers?.[hoveredCaption] ?? "") : "";
  const showHoverHint =
    isChartHovered &&
    !showExplanation &&
    !suppressHint &&
    explainable &&
    !(hoveredCaption && criteriaText.trim().length > 0);
  const criteriaNode =
    hoveredCaption && criteriaText.trim().length > 0 && typeof document !== 'undefined'
      ? createPortal(
          <div
            className="fixed z-[9999] pointer-events-none left-0 top-0"
            style={{ transform: `translate(${cursor.x + 12}px, ${cursor.y + 12}px)` }}
            aria-hidden="true"
          >
            <div className="w-[min(26rem,calc(100vw-2rem))] rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-lg text-white/90 shadow-glowSm">
              <div className="block font-semibold text-white/95 mb-1">{hoveredCaption}</div>
              <div className="block text-white/80 leading-relaxed whitespace-pre-wrap">
                {criteriaText}
              </div>
            </div>
          </div>,
          document.body,
        )
      : null;

  const hintNode = showHoverHint && typeof document !== 'undefined'
    ? createPortal(
        <div
          className="fixed z-[9999] pointer-events-none left-0 top-0"
          style={{
            transform: `translate(${cursor.x + 12}px, ${cursor.y + 12}px)`,
          }}
          aria-hidden="true"
        >
          <div className="w-72 rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-lg text-white/90 shadow-glowSm">
            <div className="block font-semibold text-white/95 mb-1">Hint</div>
            <div className="block text-white/80 leading-relaxed">
              Click on either half of the histogram for explanation on unfairness.
            </div>
          </div>
        </div>,
        document.body,
      )
    : null;

  return (
    <div
      className="rounded-2xl border border-white/10 bg-white/5 p-5 shadow-glow overflow-visible relative h-full flex flex-col"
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
      {criteriaNode}
      {hintNode}
      {/* Title row (centered). If title is empty, omit the header. */}
      {title?.trim?.() ? (
        <div className="relative flex items-start justify-center gap-4">
          <h4 className="w-full text-center text-xl md:text-2xl font-extrabold text-white">{title}</h4>

          {interactive && (
            <div
              className="absolute right-0 -top-5 flex items-center gap-2 text-white/65"
              // Hovering the Interactive tooltip should NOT show the histogram hint.
              onMouseEnter={() => setSuppressHint(true)}
              onMouseLeave={() => setSuppressHint(false)}
              onPointerEnter={() => setSuppressHint(true)}
              onPointerLeave={() => setSuppressHint(false)}
            >
              <span className="text-lg font-semibold">Interactive</span>
              <Tooltip label="The histogram is updated as Repair MaxSAT Proxy is being calculated.">
                <HelpCircle className="w-4 h-4 text-white/45" />
              </Tooltip>
            </div>
          )}
        </div>
      ) : null}

      {/* Growing spacer: when cards are stretched to equal height (measure row),
          this absorbs the slack so every card's chart is pushed to the bottom.
          That keeps the bar-container bottoms aligned across cards regardless of
          how many lines each title wraps to. */}
      <div className="flex-1" aria-hidden />

      <div
        className="relative mt-4 grid grid-cols-1 sm:grid-cols-2 gap-1 overflow-visible"
        // Allow clicking anywhere within the histogram area (including the gap/gray area)
        // and route it to the correct criteria-set explanation.
        onPointerDown={(e) => {
          if (!onRequestExplanation) return;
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
          const formattedV = formatValue(v);
          const formattedTrueV = typeof trueV === 'number' ? formatValue(trueV) : '';

          const h = Math.max(4, (v / maxVal) * chartHeight);

          // Error bar: +/-1 std of the DP noise, i.e. the spread of a single epsilon-DP
          // release, around the plotted mean over the repetitions.
          // Drawn strictly to scale: a measure whose std is tiny relative to its own value (the
          // repair measure, whose Laplace(2*|criteria|/eps) noise is a few units against a value
          // of ~1e4) gets a sub-pixel whisker and so shows almost none at all.
          const std = data.stdValues?.[i] ?? null;
          const stdPx = typeof std === 'number' && std > 0 ? (std / maxVal) * chartHeight : 0;
          const errLow = Math.max(0, h - stdPx);
          const errHigh = h + stdPx;

          const hTruth =
            showGroundTruth && typeof trueV === 'number'
              ? Math.max(4, (trueV / maxVal) * chartHeight)
              : null;

          // Keep the true and noisy value labels at clearly different heights so their (wide)
          // text never collides when the two bars end up at similar heights.
          const trueLabelBottom = (hTruth ?? 0) + 6;
          const noisyTop = stdPx > 0 ? errHigh : h;
          let noisyLabelBottom = noisyTop + 6;
          const LABEL_GAP = 16;
          if (hTruth !== null && Math.abs(noisyLabelBottom - trueLabelBottom) < LABEL_GAP) {
            noisyLabelBottom = trueLabelBottom + LABEL_GAP;
          }

          // Colors
          // Default scheme (measures): sky/fuchsia.
          // Models scheme: green/orange.
          const fillClass =
            colorScheme === 'models'
              ? i === 0
                ? 'bg-emerald-400/70'
                : 'bg-orange-400/70'
              : i === 0
                ? 'bg-sky-400/70'
                : 'bg-fuchsia-400/70';
          const truthClass =
            colorScheme === 'models'
              ? i === 0
                ? 'bg-emerald-600/70'
                : 'bg-orange-600/70'
              : i === 0
                ? 'bg-sky-600/70'
                : 'bg-fuchsia-600/70';

          return (
            <div key={i} className="flex flex-col items-center">
              <div
                className={`relative w-full rounded-2xl border border-white/10 bg-white/5 p-3 overflow-visible ${explainable ? "cursor-pointer" : "cursor-default"}`}
                style={{ height: chartHeight + containerExtra }}
              >
                <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[72%] flex items-end justify-center gap-2">
                  {/* Ground truth bar (left, darker) */}
                  {hTruth !== null && (
                    <div className="flex-1 relative">
                      <div className={`pointer-events-none absolute left-1/2 -translate-x-1/2 whitespace-nowrap px-1 font-semibold text-white/90 ${getTextSizeClass(formattedTrueV)}`} style={{ bottom: `${trueLabelBottom}px` }}>
                        {formattedTrueV}
                      </div>
                      <div
                        className={`w-full rounded-t-xl ${explainable ? "cursor-pointer" : "cursor-default"} transition-opacity hover:opacity-80 ${truthClass}`}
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
                    <div className={`pointer-events-none absolute left-1/2 -translate-x-1/2 whitespace-nowrap px-1 font-semibold text-white/90 ${getTextSizeClass(formattedV)}`} style={{ bottom: `${noisyLabelBottom}px` }}>
                      {formattedV}
                    </div>
                    {/* Standard-deviation whisker: a stem spanning +/-1 std, with a stopper
                        (a short line parallel to the bar top) at each end.
                        The stem spans exactly +/-1 std, but the two stoppers are positioned
                        independently and keep a constant 2px thickness (a line width, not a
                        quantity) instead of being flex children that shrink to nothing inside a
                        sub-pixel container. A std too narrow to see therefore collapses to a
                        single visible line at the top of the bar rather than to nothing. */}
                    {stdPx > 0 && (
                      <>
                        <div
                          className="pointer-events-none absolute left-1/2 -translate-x-1/2 z-10 w-[2px]"
                          style={{ bottom: `${errLow}px`, height: `${errHigh - errLow}px`, backgroundColor: stdBarColor }}
                          aria-hidden="true"
                        />
                        <div
                          className="pointer-events-none absolute left-1/2 -translate-x-1/2 z-10 h-[2px] w-3 rounded"
                          style={{ bottom: `${errHigh}px`, marginBottom: '-1px', backgroundColor: stdBarColor }}
                          aria-hidden="true"
                        />
                        <div
                          className="pointer-events-none absolute left-1/2 -translate-x-1/2 z-10 h-[2px] w-3 rounded"
                          style={{ bottom: `${errLow}px`, marginBottom: '-1px', backgroundColor: stdBarColor }}
                          aria-hidden="true"
                        />
                      </>
                    )}
                    <div
                      className={`w-full rounded-t-xl ${explainable ? "cursor-pointer" : "cursor-default"} transition-opacity hover:opacity-80 ${fillClass}`}
                      style={{
                        height: `${h}px`,
                        backgroundImage: NOISY_HATCH,
                      }}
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
                className="text-center text-lg md:text-xl text-white/85 mt-2"
                onMouseEnter={() => setHoveredCaption(cat)}
                onMouseLeave={() => setHoveredCaption(null)}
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
            <div className="w-6 h-6 rounded bg-sky-600/70" />
            <span className="text-lg md:text-xl text-white/85">True Value</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-sky-400/70" style={{ backgroundImage: NOISY_HATCH }} />
            <span className="text-lg md:text-xl text-white/85">Noisy Value</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-fuchsia-600/70" />
            <span className="text-lg md:text-xl text-white/85">True Value</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-fuchsia-400/70" style={{ backgroundImage: NOISY_HATCH }} />
            <span className="text-lg md:text-xl text-white/85">Noisy Value</span>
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
                <div className="absolute left-1/2 top-1/2 z-10 w-[min(64rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-white/10 bg-ink-950/95 p-6 shadow-glow max-h-[85vh] overflow-auto">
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
                      <p className="text-lg text-white/75">Generating…</p>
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
