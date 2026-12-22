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
import { apiWriteExplanation } from '../api';

/** Explanations are deterministic: the paragraph is composed on the backend from
 *  fixed templates over the DP release (res.summary), so every sentence follows
 *  from a released figure and the same release always reads the same. The LLM
 *  rewrite is kept behind VITE_LLM_EXPLANATIONS=1 and is off by default. */
const USE_LLM_EXPLANATIONS = import.meta.env.VITE_LLM_EXPLANATIONS === '1';

/**
 * One row of the DPXPlain explanation table: a predicate and a confidence
 * interval for its relative influence on the gap.  Definition 4.11 of the paper
 * is a 5-tuple -- it also carries a CI for the predicate's rank among all
 * candidates -- but that one is not released here; see backend/dpxplain.py.
 */
export interface DpExplanationRow {
  predicate: string;
  attribute: string;
  value: string;
  influenceCI: [number, number];
  relInfluenceCI: [number, number] | null;
  /** Admin mode only: the influence before noise, for comparison. */
  trueRelInfluence?: number | null;
  /** Predicates selecting exactly the same rows, merged before scoring so they
   *  cannot take a second slot in the top-k for the same group. */
  aliases?: string[];
}

/** The full result of an adapted-DPXPlain run, as returned by /api/explain. */
export interface DpExplanation {
  measureKey: string;
  higherLabel: string;
  lowerLabel: string;
  higherValue: number;
  lowerValue: number;
  observedGap: number;
  gapCI: [number, number];
  gamma: number;
  epsilon: number;
  questionHolds: boolean;
  rows: DpExplanationRow[];
  predicateSpaceSize: number;
  /** Admin mode: true values accompany the released ones. */
  compareToTruth?: boolean;
  /** How many candidates were dropped as duplicates of another. */
  duplicatesMerged?: number;
  k: number;
  budgetSplit: { topk: number; influenceCI: number };
  /** The two conclusions in plain words, computed on the backend so the dialog,
   *  the plain-text report and the readability pass can never disagree. */
  verdict?: {
    gapHolds: boolean;
    establishedCount: number;
    dampingCount: number;
    candidateCount: number;
    gapLine: string;
    causeLine: string;
  };
  influenceSensitivity?: number;
  noiseScales?: { topkGumbel: number | null; influenceLaplace: number | null; influenceMargin: number | null };
  aborted?: boolean;
  note?: string;
  report: string;
  /** The whole explanation, conclusion first, composed on the backend from
   *  fixed templates over the DP release. This is the text shown (an optional
   *  LLM rewrite replaces it only when VITE_LLM_EXPLANATIONS=1, and never in
   *  Admin mode, since the LLM never sees the true values). */
  summary?: string;
  /** What this explanation cost in privacy budget (none when it was skipped). */
  costLine?: string;
  status?: string;
  cached?: boolean;
}

/**
 * Bar graph data structure containing categories and their values
 * When admin mode is enabled, includes both noisy (with DP) and true (without DP) values
 */
export interface BarGraphData {
  categories: string[];      // Category labels (e.g., "Criteria set 1", "Criteria set 2")
  values: number[];          // Noisy values (with differential privacy)
  trueValues?: number[];     // Ground truth values (only in admin mode)
  stdValues?: (number | null)[]; // Std of the DP noise per bar (error bars)
  runs?: number;             // How many releases each value averages (for the explanation's Phase 2)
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
  footer,
  chartOffsetTop = 0,
}: {
  title: string;
  data: BarGraphData;
  showGroundTruth: boolean;
  onRequestExplanation?: (
    data: BarGraphData,
    title: string,
    barIndex: number,
    onProgress?: (done: number, total: number) => void,
    signal?: AbortSignal
  ) => Promise<DpExplanation>;
  interactive?: boolean;
  suppressLegend?: boolean;
  criteriaPopovers?: Record<string, string>;
  colorScheme?: 'criteria' | 'models';
  compactLabels?: boolean;
  /** Rendered inside the card under the chart -- the legend, so this card and the
   *  trade-off card beside it have the same three parts in the same order. */
  footer?: React.ReactNode;
  /** Extra pixels above the chart. Used by the measure card to drop its plot to
   *  the same line as the trade-off plot beside it: that one sits lower by its
   *  SVG container's padding plus the viewBox's own top margin. Both plots are
   *  the same height, so matching their tops matches their centres. */
  chartOffsetTop?: number;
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
  const [explanation, setExplanation] = useState<DpExplanation | null>(null);
  const [explanationError, setExplanationError] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);
  const [explainProgress, setExplainProgress] = useState<{ done: number; total: number } | null>(null);
  // Wall-clock start of the current scoring run, for the remaining-time estimate.
  const explainStartRef = useRef<number>(0);
  // The written paragraph for the finished explanation. Not optional: it runs
  // on every explanation and is what the reader is shown first. `writeError` is
  // the fallback path -- no key, no network, or a rewrite that invented a
  // number -- in which case the computed report is shown on its own.
  const [explanationText, setExplanationText] = useState<string | null>(null);
  const [isWriting, setIsWriting] = useState(false);
  const [writeError, setWriteError] = useState('');
  const explainAbortRef = useRef<AbortController | null>(null);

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

  const triggerExplanation = async (barIndex: number) => {
    if (explainInFlightRef.current) return;
    explainInFlightRef.current = true;
    setIsLoadingExplanation(true);
    setShowExplanation(true);
    setExplanation(null);
    setExplanationError('');
    setExplainProgress(null);
    setExplanationText(null);
    setWriteError('');
    const controller = new AbortController();
    explainAbortRef.current = controller;
    explainStartRef.current = Date.now();
    try {
      if (!onRequestExplanation) return;
      const res = await onRequestExplanation(
        data,
        title,
        barIndex ?? 0,
        (done, total) => setExplainProgress({ done, total }),
        controller.signal
      );
      setExplanation(res);
      // Optional second step (off by default): an LLM rewrite of the paragraph.
      // Kept out of /api/explain so the progress bar for predicate scoring
      // finishes first and this gets its own status line.
      if (res?.report && USE_LLM_EXPLANATIONS) {
        setIsWriting(true);
        try {
          const w = await apiWriteExplanation(res.report, controller.signal);
          setExplanationText(w.explanation);
        } catch (we: any) {
          if (!controller.signal.aborted && we?.name !== 'AbortError') {
            setWriteError(
              typeof we?.message === 'string' && we.message.trim()
                ? we.message
                : 'Could not write the explanation.'
            );
          }
        } finally {
          setIsWriting(false);
        }
      }
    } catch (e: any) {
      if (controller.signal.aborted || e?.name === 'AbortError') {
        setExplanationError('Explanation cancelled.');
      } else {
        setExplanationError(
          typeof e?.message === 'string' && e.message.trim()
            ? e.message
            : 'Sorry — could not generate an explanation right now.'
        );
      }
    } finally {
      setIsLoadingExplanation(false);
      setExplainProgress(null);
      explainAbortRef.current = null;
      explainInFlightRef.current = false;
    }
  };

  const closeExplanation = () => {
    explainAbortRef.current?.abort();
    setShowExplanation(false);
  };

  const handleHalfClick = (barIndex: number) => {
    // Allow explanation clicks regardless of "interactive" mode.
    // Do NOT gate on hover state; on first click (or on some devices) hover state may not
    // be set yet, which would prevent any /api/explain request from firing.
    if (!onRequestExplanation) return;
    void triggerExplanation(barIndex ?? 0);
  };

  // Remaining-time estimate for predicate scoring. Repair-MaxSAT costs seconds
  // per predicate and the space can run to a hundred, so without this the modal
  // looks hung on exactly the measure where it is slowest. Extrapolated from the
  // run's own throughput rather than a per-measure constant.
  const etaText = (() => {
    if (!explainProgress || explainProgress.done < 2 || !explainStartRef.current) return '';
    const elapsed = (Date.now() - explainStartRef.current) / 1000;
    const remaining = (elapsed / explainProgress.done) * (explainProgress.total - explainProgress.done);
    if (!Number.isFinite(remaining) || remaining < 2) return '';
    if (remaining < 90) return `about ${Math.ceil(remaining)}s left`;
    if (remaining < 5400) return `about ${Math.ceil(remaining / 60)} min left`;
    return `about ${(remaining / 3600).toFixed(1)} h left`;
  })();

  // Include the whisker's upper end so error-bar caps stay inside the chart area.
  const valuePlusStd = data.values.map((v, i) => v + (data.stdValues?.[i] ?? 0));
  const maxVal = Math.max(1e-9, ...valuePlusStd, ...(data.trueValues ?? []));
  const chartHeight = 118; // px
  const containerExtra = 42; // extra room for value label above bars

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
              Click anywhere on the chart for an explanation of the unfairness between the
              two criteria sets.
            </div>
          </div>
        </div>,
        document.body,
      )
    : null;

  return (
    <div
      className={
        'rounded-2xl border border-white/10 bg-white/5 p-5 shadow-glow overflow-visible relative h-full flex flex-col ' +
        (explainable ? 'cursor-pointer' : '')
      }
      // The whole card is one target: hovering anywhere on it raises the hint,
      // and clicking anywhere on it asks for the explanation. Nothing inside is
      // a separate target, because there is only one explanation to give -- the
      // gap between the two criteria sets.
      onPointerDown={(e) => {
        if (!onRequestExplanation) return;
        // React re-dispatches events from portals to their React ancestors, so a
        // press inside the explanation dialog (its Close button included) would
        // otherwise land here and ask for a fresh explanation. Only presses whose
        // DOM target is inside this card count.
        if (!(e.currentTarget as HTMLElement).contains(e.target as Node)) return;
        // Primary button / primary touch only.
        if ((e as any).button !== undefined && (e as any).button !== 0) return;
        // Controls that live in the card are not part of the target.
        if ((e.target as HTMLElement)?.closest?.('[data-no-explain]')) return;
        // The index is passed for the prop's signature only: the explanation is
        // of the gap, which is symmetric, so there is nothing for a click to pick.
        handleHalfClick(0);
      }}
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
              data-no-explain
              className="absolute right-0 -top-5 flex items-center gap-2 text-white/65 cursor-default"
              // Hovering the Interactive tooltip should NOT show the histogram hint,
              // and clicking it should not ask for an explanation -- hence data-no-explain.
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


      <div
        style={chartOffsetTop ? { marginTop: chartOffsetTop } : undefined}
        className="relative mt-4 grid grid-cols-1 sm:grid-cols-2 gap-1 overflow-visible"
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
                // No cursor of its own: the pointer is set on the card, which is what
                // is clickable, and inherits down through here to the bars.
                className="relative w-full rounded-2xl border border-white/10 bg-white/5 p-3 overflow-visible"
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
                        className={`w-full rounded-t-xl ${truthClass}`}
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
                      className={`w-full rounded-t-xl ${fillClass}`}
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
                className="text-center text-xl md:text-2xl text-white/85 mt-2"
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

      {footer}

      {/* Explanation modal: the DPXPlain explanation table. */}
      {showExplanation && (
        // Render via portal so it is centered in the actual viewport (not affected by
        // any transformed/positioned ancestors).
        typeof document !== 'undefined'
          ? createPortal(
              <div className="fixed inset-0 z-[10000]">
                <div className="absolute inset-0 bg-black/60" onClick={closeExplanation} />
                <div className="absolute left-1/2 top-1/2 z-10 w-[min(40rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-white/10 bg-ink-950/95 p-6 shadow-glow max-h-[85vh] overflow-auto">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <h3 className="text-2xl font-extrabold text-white">Explanation</h3>
                    </div>
                    {/* Lifted clear of the heading, and tighter than the shared
                        .btn-secondary padding, which is sized for the main controls
                        rather than for a corner dismiss. */}
                    <button
                      type="button"
                      className="btn-secondary -mt-4 -mr-1 px-3 py-1.5"
                      onClick={closeExplanation}
                    >
                      Close
                    </button>
                  </div>

                  {/* A clear gap under the heading, so the paragraph starts as its own block. */}
                  <div className="mt-4">
                    {isLoadingExplanation ? (
                      <div>
                        <p className="text-lg text-white/75">
                          {!explainProgress
                            ? 'Preparing…'
                            : explainProgress.done === 0
                              ? `Preparing to score ${explainProgress.total} candidate predicates…`
                              : `Scoring explanation predicates… ${explainProgress.done} of ${explainProgress.total}${
                                  etaText ? ` · ${etaText}` : ''
                                }`}
                        </p>
                        {explainProgress && explainProgress.total > 0 && (
                          <div className="mt-3 h-2 w-full rounded-full bg-white/10 overflow-hidden">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-sky-400 to-fuchsia-400 transition-[width] duration-150"
                              style={{ width: `${(100 * explainProgress.done) / explainProgress.total}%` }}
                            />
                          </div>
                        )}
                        <p className="mt-3 text-sm text-white/45">
                          Each candidate predicate costs one re-evaluation of the measure on the
                          data without its rows.
                        </p>
                        {/* Repair-MaxSAT runs a MaxSAT solve per chunk, so one
                            re-evaluation is seconds and a whole predicate space
                            can run to hours on a real dataset. Saying so up front
                            is the difference between a long wait and a hang. */}
                        {title.toLowerCase().includes('repair') && (
                          <p className="mt-2 text-sm text-amber-200/70">
                            Repair-based Unfairness solves a MaxSAT problem on every evaluation, so
                            this can take hours on a large dataset. Close this dialog to cancel —
                            the measure results stay as they are.
                          </p>
                        )}
                      </div>
                    ) : explanationError ? (
                      <p className="text-lg text-rose-300 whitespace-pre-wrap">{explanationError}</p>
                    ) : explanation ? (
                      <ExplanationView
                        res={explanation}
                        text={explanationText}
                        isWriting={isWriting}
                        writeError={writeError}
                      />
                    ) : null}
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

/**
 * Renders a finished DPXPlain explanation: the written paragraph, and nothing
 * else.
 *
 * The released numbers behind it -- the predicates, their influence intervals,
 * the group means, the budget split -- are all still on the result object and
 * all still in `res.report`, which is what the writer was given. They are no
 * longer put on screen: the dialog is for the answer, not the working.
 *
 * The fallback matters because the written paragraph is not optional and can
 * still fail (no key, no network, a rewrite that invented a number). Rather
 * than an empty dialog, it falls back to the verdict the backend computed
 * locally, which is the same two conclusions in blunter words.
 */
function ExplanationView({
  res,
  text,
  isWriting,
  writeError,
}: {
  res: DpExplanation;
  text: string | null;
  isWriting: boolean;
  writeError: string;
}) {
  const body = 'text-xl md:text-2xl text-white/90 leading-relaxed whitespace-pre-wrap';

  if (isWriting) {
    return <p className="text-base text-white/55">Writing the explanation…</p>;
  }
  // In Admin mode the without-noise sentence is part of res.summary itself.
  // The LLM paragraph is DP-only by construction, so in Admin mode the local
  // summary (which carries the true share) is the one to show.
  if (text && !res.compareToTruth) {
    return (
      <div>
        <p className={body}>{text}</p>
      </div>
    );
  }
  if (res.summary) {
    return (
      <div>
        <p className={body}>{res.summary}</p>
      </div>
    );
  }

  const gapLine =
    res.verdict?.gapLine ??
    (res.questionHolds
      ? 'The ordering you see is real, not an artefact of the noise.'
      : 'The ordering you see could be the noise alone.');
  const causeLine =
    res.verdict?.causeLine ??
    (res.rows.some((r) => r.relInfluenceCI && r.relInfluenceCI[0] > 0)
      ? 'Part of the gap is explained by the attributes measured.'
      : 'Nothing here explains the gap at this budget.');

  return (
    <div>
      {writeError && <p className="mb-3 text-base text-amber-200/80">{writeError}</p>}
      <p className={body}>
        {gapLine} {causeLine}
      </p>
    </div>
  );
}
