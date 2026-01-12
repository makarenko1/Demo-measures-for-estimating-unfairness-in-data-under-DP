import { useEffect, useRef, useState } from 'react';
import { HelpCircle } from 'lucide-react';
import Tooltip from './Tooltip';

export interface BarGraphData {
  categories: string[];
  values: number[];
  trueValues?: number[];
}

const HOLD_MS = 5000;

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
  const [hoveredBarIndex, setHoveredBarIndex] = useState<number | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });

  const [holdProgress, setHoldProgress] = useState(0); // 0..1
  const holdStartRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);
  const holdingIndexRef = useRef<number | null>(null);

  const [showExplanation, setShowExplanation] = useState(false);
  const [explanationText, setExplanationText] = useState('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);

  const cancelHold = () => {
    holdStartRef.current = null;
    holdingIndexRef.current = null;
    setHoldProgress(0);
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  };

  const startHold = (barIndex: number) => {
    if (!interactive) return;
    cancelHold();
    holdingIndexRef.current = barIndex;
    holdStartRef.current = performance.now();

    const tick = (now: number) => {
      if (holdStartRef.current === null) return;
      const elapsed = now - holdStartRef.current;
      const p = Math.min(1, elapsed / HOLD_MS);
      setHoldProgress(p);

      if (p >= 1) {
        // Trigger explanation for this bar
        cancelHold();
        void (async () => {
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
        })();
        return;
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
  };

  useEffect(() => () => cancelHold(), []);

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
        {/* Hover hint near cursor (only while hovering a bar, not while holding) */}
        {interactive &&
          hoveredBarIndex !== null &&
          holdProgress === 0 &&
          !showExplanation && (
            <div
              className="fixed z-50 pointer-events-none rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-base text-white/90 shadow-glowSm"
              style={{ left: cursor.x + 12, top: cursor.y + 12 }}
            >
              Hold for 5 seconds for explanation
            </div>
          )}

        {/* Hold loader stripe near cursor */}
        {interactive && holdProgress > 0 && (
          <div
            className="fixed z-50 pointer-events-none"
            style={{ left: cursor.x + 12, top: cursor.y + 12 }}
          >
            <div className="h-2 w-28 rounded-full bg-white/15 overflow-hidden border border-white/15">
              <div
                className="h-full bg-white/60"
                style={{ width: `${Math.round(holdProgress * 100)}%` }}
              />
            </div>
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
          const truthClass = i === 0 ? 'bg-sky-200/25' : 'bg-pink-200/25';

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

                {/* Ground truth (behind) */}
                {hTruth !== null && (
                  <div
                    className={`absolute bottom-0 left-1/2 -translate-x-1/2 w-[72%] rounded-t-xl ${truthClass}`}
                    style={{ height: `${hTruth}px` }}
                  />
                )}

                {/* Estimated bar (interactive target) */}
                <div
                  className={`absolute bottom-0 left-1/2 -translate-x-1/2 w-[72%] rounded-t-xl ${fillClass}`}
                  style={{ height: `${h}px` }}
                  onPointerEnter={() => {
                    setHoveredBarIndex(i);
                  }}
                  onPointerLeave={() => {
                    setHoveredBarIndex((prev) => (prev === i ? null : prev));
                    cancelHold();
                  }}
                  onPointerMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                  onMouseEnter={() => setHoveredBarIndex(i)}
                  onMouseLeave={() => {
                    setHoveredBarIndex((prev) => (prev === i ? null : prev));
                    cancelHold();
                  }}
                  onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
                  onPointerDown={(e) => {
                    if (!interactive) return;
                    // only left button
                    if ((e as any).button !== undefined && (e as any).button !== 0) return;
                    startHold(i);
                  }}
                  onPointerUp={() => cancelHold()}
                  onPointerCancel={() => cancelHold()}
                  onMouseDown={(e) => {
                    if (!interactive) return;
                    if (e.button !== 0) return;
                    startHold(i);
                  }}
                  onMouseUp={() => cancelHold()}
                />
              </div>

              {/* Category label below the bar */}
              <div className="text-center text-base text-white/85 mt-2">
                {cat}
              </div>
            </div>
          );
        })}
      </div>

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
