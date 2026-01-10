import { useEffect, useRef, useState } from 'react';
import { HelpCircle } from 'lucide-react';

export interface BarGraphData {
  categories: string[];
  values: number[];
  trueValues?: number[];
}

export default function InteractiveGraph({
  title,
  data,
  showGroundTruth,
  onRequestExplanation,
}: {
  title: string;
  data: BarGraphData;
  showGroundTruth: boolean;
  onRequestExplanation?: (graphData: BarGraphData, title: string) => Promise<string>;
}) {
  const [isHovering, setIsHovering] = useState(false);
  const [holdProgress, setHoldProgress] = useState(0);
  const [showExplanation, setShowExplanation] = useState(false);
  const [explanationText, setExplanationText] = useState<string>('');
  const [isLoadingExplanation, setIsLoadingExplanation] = useState(false);
  const holdTimerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number | null>(null);

  const allValues = [
    ...data.values,
    ...(showGroundTruth && data.trueValues ? data.trueValues : []),
  ];
  const maxVal = Math.max(1e-9, ...allValues);

  const startHold = () => {
    if (!onRequestExplanation) return;
    startTimeRef.current = Date.now();
    setHoldProgress(0);

    if (holdTimerRef.current) window.clearInterval(holdTimerRef.current);

    holdTimerRef.current = window.setInterval(async () => {
      if (!startTimeRef.current) return;

      const elapsed = Date.now() - startTimeRef.current;
      const progress = Math.min(elapsed / 10000, 1);
      setHoldProgress(progress);

      if (progress >= 1) {
        if (holdTimerRef.current) window.clearInterval(holdTimerRef.current);
        holdTimerRef.current = null;

        setIsLoadingExplanation(true);
        setShowExplanation(true);
        try {
          const text = await onRequestExplanation(data, title);
          setExplanationText(text);
        } catch {
          setExplanationText('Sorry — could not generate an explanation right now.');
        } finally {
          setIsLoadingExplanation(false);
        }
      }
    }, 90);
  };

  const stopHold = () => {
    if (holdTimerRef.current) window.clearInterval(holdTimerRef.current);
    holdTimerRef.current = null;
    startTimeRef.current = null;
    setHoldProgress(0);
  };

  useEffect(() => {
    return () => {
      if (holdTimerRef.current) window.clearInterval(holdTimerRef.current);
    };
  }, []);

  return (
    <div className="glass-card-sm p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h4 className="text-base font-extrabold tracking-tight text-white">{title}</h4>
          <p className="mt-1 text-xs text-white/60">
            Press & hold for 10s to get an explanation
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs text-white/70">
          <HelpCircle className="w-4 h-4 text-neon-cyan" />
          <span>Interactive</span>
        </div>
      </div>

      {/* graph */}
      <div
        className="mt-4 relative rounded-2xl border border-white/10 bg-ink-900/40 p-4"
        onMouseEnter={() => setIsHovering(true)}
        onMouseLeave={() => {
          setIsHovering(false);
          stopHold();
        }}
        onMouseDown={startHold}
        onMouseUp={stopHold}
      >
        {/* Hover hint */}
        {isHovering && !showExplanation && (
          <div className="absolute -top-3 left-1/2 -translate-x-1/2 z-10">
            <span className="rounded-full border border-white/10 bg-ink-900/90 px-3 py-1 text-[11px] text-white/80 shadow-glowSm">
              Hold 10 seconds for explanation
            </span>
          </div>
        )}

        {/* progress */}
        {holdProgress > 0 && holdProgress < 1 && (
          <div className="absolute inset-x-4 top-3">
            <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${holdProgress * 100}%`,
                  background:
                    'linear-gradient(90deg, rgba(46,233,255,0.95), rgba(255,79,216,0.9), rgba(124,255,107,0.9))',
                }}
              />
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 gap-4 mt-2">
          {data.categories.map((cat, i) => {
            const v = data.values[i] ?? 0;
            const trueV = data.trueValues?.[i];
            const h = Math.max(4, (v / maxVal) * 140);

            const hTruth =
              showGroundTruth && typeof trueV === 'number'
                ? Math.max(4, (trueV / maxVal) * 140)
                : null;

            return (
              <div key={cat} className="flex flex-col gap-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-white/80">{cat}</span>
                  <span className="text-xs text-white/60">{v.toFixed(3)}</span>
                </div>

                <div className="relative h-40 rounded-xl border border-white/10 bg-white/5 overflow-hidden">
                  {/* Ground truth (behind) */}
                  {hTruth !== null && (
                    <div
                      className="absolute bottom-0 left-0 right-0 rounded-t-xl"
                      style={{
                        height: `${hTruth}px`,
                        background: 'linear-gradient(180deg, rgba(99,102,241,0.35), rgba(99,102,241,0.10))',
                      }}
                      title={`Ground truth: ${trueV!.toFixed(3)}`}
                    />
                  )}

                  {/* Estimated */}
                  <div
                    className="absolute bottom-0 left-0 right-0 rounded-t-xl"
                    style={{
                      height: `${h}px`,
                      background:
                        'linear-gradient(180deg, rgba(46,233,255,0.95), rgba(255,79,216,0.75), rgba(124,255,107,0.55))',
                      boxShadow: '0 10px 40px rgba(0,0,0,0.35)',
                    }}
                    title={`Estimated: ${v.toFixed(3)}`}
                  />

                  {/* subtle shimmer */}
                  <div className="absolute inset-0 opacity-20 bg-shimmer bg-[length:200%_100%] animate-shimmer" />
                </div>
              </div>
            );
          })}
        </div>

        {/* legend */}
        {showGroundTruth && (
          <div className="mt-4 flex flex-wrap items-center gap-4 text-[11px] text-white/70">
            <div className="flex items-center gap-2">
              <span
                className="w-3.5 h-3.5 rounded"
                style={{
                  background:
                    'linear-gradient(180deg, rgba(46,233,255,0.95), rgba(255,79,216,0.75), rgba(124,255,107,0.55))',
                }}
              />
              Estimated (DP noisy)
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3.5 h-3.5 rounded" style={{ background: 'rgba(99,102,241,0.35)' }} />
              Ground truth
            </div>
          </div>
        )}
      </div>

      {/* Explanation modal */}
      {showExplanation && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="glass-card w-full max-w-2xl p-6">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h3 className="text-xl font-extrabold text-white">Explanation</h3>
                <p className="mt-1 text-sm text-white/60">{title}</p>
              </div>
              <button
                className="btn-secondary px-3 py-2"
                onClick={() => setShowExplanation(false)}
              >
                Close
              </button>
            </div>

            <div className="mt-4 rounded-2xl border border-white/10 bg-white/5 p-4">
              {isLoadingExplanation ? (
                <div className="flex items-center gap-3 text-white/75">
                  <span className="h-2.5 w-2.5 rounded-full bg-neon-cyan animate-pulse" />
                  <span className="text-sm">Generating explanation…</span>
                </div>
              ) : (
                <p className="text-sm text-white/80 leading-relaxed whitespace-pre-wrap">{explanationText}</p>
              )}
            </div>

            <p className="mt-4 text-xs text-white/55">
              Tip: The explanation is a demo placeholder. You can replace it with a real ChatGPT call.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
