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

import { useState } from 'react';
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

export default function InteractiveGraph({
  title,
  data,
  showGroundTruth,
  onRequestExplanation,
  interactive = false,
}: {
  title: string;
  data: BarGraphData;
  showGroundTruth: boolean;
  onRequestExplanation: (data: BarGraphData, title: string, barIndex: number) => Promise<string>;
  interactive?: boolean;
}) {
  const showLegend = showGroundTruth;
  const [hoveredBarIndex, setHoveredBarIndex] = useState<number | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const [showExplanation, setShowExplanation] = useState(false);
  const [explanationText, setExplanationText] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);

  const triggerExplanation = async (barIndex: number) => {
    setIsLoadingExplanation(true);
    setShowExplanation(true);
    setExplanationText('');
    try {
      const text = await onRequestExplanation(data, title, barIndex);
      setExplanationText(text);
    } catch {
      setExplanationText('Sorry — could not generate an explanation right now.');
    } finally {
      setIsLoadingExplanation(false);
    }
  };

  const maxVal = Math.max(1e-9, ...data.values, ...(data.trueValues ?? []));
  const chartHeight = 150; // px
  const containerExtra = 50; // extra room for value label above bars

  return (
    <div className="rounded-2xl border border-white/10 bg-white/5 p-5 shadow-glow">
      <div className="flex items-start justify-between gap-4">
        <h4 className="text-lg font-extrabold text-white">{title}</h4>

        {interactive && (
          <div className="flex items-center gap-2 text-white/65">
            <span className="text-sm font-semibold">Interactive</span>
            <Tooltip label="The histogram is updated as Repair MaxSAT Proxy is being calculated.">
              <HelpCircle className="w-4 h-4 text-white/45" />
            </Tooltip>
          </div>
        )}
      </div>

      <div
        className="relative mt-4 grid grid-cols-1 sm:grid-cols-2 gap-4"
        onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
        onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
      >
        {/* Hover hint near cursor (for all histograms) */}
        {hoveredBarIndex !== null && !showExplanation && (
            <div
              className="fixed z-50 pointer-events-none rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-sm text-white/90 shadow-glowSm whitespace-nowrap"
              style={{
                left: `${cursor.x + 12}px`,
                top: `${cursor.y + 12}px`,
              }}
            >
              {interactive
                ? 'Left click for explanation'
                : `${data.categories[hoveredBarIndex]}: ${data.values[hoveredBarIndex]?.toFixed(3) ?? '0.000'}`}
            </div>
          )}

        {data.categories.map((cat, i) => {
          const v = data.values[i] ?? 0;
          const trueV = data.trueValues?.[i];

          const h = Math.max(4, (v / maxVal) * chartHeight);

          const hTruth =
            showGroundTruth && typeof trueV === 'number'
              ? Math.max(4, (trueV / maxVal) * chartHeight)
              : null;

          // Muted colors
          const fillClass = i === 0 ? 'bg-sky-400/70' : 'bg-pink-400/70';
          const truthClass = i === 0 ? 'bg-sky-600/70' : 'bg-pink-600/70';

          return (
            <div key={i} className="flex flex-col items-center">
              <div
                className="relative w-full rounded-2xl border border-white/10 bg-white/5 p-3 overflow-visible"
                style={{ height: chartHeight + containerExtra }}
              >
                {/* Value label – sits right on top of the bar */}
                <div
                  className="pointer-events-none absolute left-1/2 -translate-x-1/2 whitespace-nowrap px-2 text-base text-white/85"
                  style={{ bottom: `${h + 8}px` }}
                >
                  {v.toFixed(3)}
                </div>

                <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[72%] flex items-end justify-center gap-2">
                  {/* Ground truth bar (left, darker) */}
                  {hTruth !== null && (
                    <div
                      className={`flex-1 rounded-t-xl ${truthClass}`}
                      style={{ height: `${hTruth}px` }}
                    />
                  )}

                  {/* Estimated bar (right) */}
                  <div
                    className={`flex-1 rounded-t-xl cursor-pointer transition-opacity hover:opacity-80 ${fillClass}`}
                    style={{ height: `${h}px` }}
                    onPointerEnter={() => {
                      setHoveredBarIndex(i);
                    }}
                    onPointerLeave={() => {
                      setHoveredBarIndex((prev) => (prev === i ? null : prev));
                    }}
                    onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                    onMouseEnter={() => setHoveredBarIndex(i)}
                    onMouseLeave={() => {
                      setHoveredBarIndex((prev) => (prev === i ? null : prev));
                    }}
                    onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                    onPointerDown={(e) => {
                      if (!interactive) return;
                      // only left button
                      if ((e as any).button !== undefined && (e as any).button !== 0) return;
                      void triggerExplanation(i);
                    }}
                    onPointerUp={() => {}}
                    onPointerCancel={() => {}}
                    onMouseDown={(e) => {
                      if (!interactive) return;
                      if (e.button !== 0) return;
                      void triggerExplanation(i);
                    }}
                    onMouseUp={() => {}}
                  />
                </div>
              </div>

              {/* Category label below the bar */}
              <div className="text-center text-base text-white/85 mt-2">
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
            <span className="text-sm text-white/85">Ground Truth (Sky)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-sky-400/70" />
            <span className="text-sm text-white/85">Noisy Value (Sky)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-pink-600/70" />
            <span className="text-sm text-white/85">Ground Truth (Pink)</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded bg-pink-400/70" />
            <span className="text-sm text-white/85">Noisy Value (Pink)</span>
          </div>
        </div>
      )}

      {/* Explanation modal */}
      {showExplanation && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <div
            className="absolute inset-0 bg-black/60"
            onClick={() => setShowExplanation(false)}
          />
          <div className="relative z-10 w-full max-w-2xl rounded-2xl border border-white/10 bg-ink-950/95 p-6 shadow-glow">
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
                <p className="text-sm text-white/70">Generating…</p>
              ) : (
                <p className="text-sm text-white/80 leading-relaxed whitespace-pre-wrap">
                  {explanationText}
                </p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
