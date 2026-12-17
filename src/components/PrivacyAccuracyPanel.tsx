/**
 * PrivacyAccuracyPanel.tsx - The privacy-accuracy trade-off: error as a function of budget
 *
 * Interactive counterpart to the paper's `run_experiment_3` (relative L1 error vs epsilon).
 *
 * Nothing here is re-measured. Every measure perturbs a deterministic value with a single
 * Laplace(sensitivity / (eps * |criteria|)) draw, and E|Laplace(b)| = b exactly, so the expected
 * error of one release is
 *
 *     E|error|(eps) = b(eps) = C / eps,   C = b(eps_0) * eps_0
 *
 * a constant divided by epsilon. The histogram already carries the exact noise std at the budget
 * the measure was run at, so C follows from numbers the UI holds and the whole curve is drawn
 * without a single extra DP release.
 *
 * That matters beyond convenience: re-running the measure at each slider position would spend
 * epsilon at every step and compose, so dragging the slider would leak far more than any single
 * release -- the demo would commit, live, the failure the paper is about. An analytic curve is a
 * property of the mechanism, derived from a sensitivity that is already public, and costs
 * nothing.
 *
 * Admin mode divides by the non-private value to plot relative error, matching the paper.
 * Without it there is no denominator to divide by, so the panel plots absolute error instead --
 * same 1/eps shape, no reliance on a value the private pipeline never releases.
 */

import { useEffect, useMemo, useRef, useState } from 'react';
import { HelpCircle } from 'lucide-react';
import Tooltip from './Tooltip';
import type { MeasureKey } from './LeftPanel';


const EPS_MIN = 0.01;
// The upper end of the plotted range. Not a constant any more: epsilon used to be
// entered per measure, but it is one central box now and accepts any positive
// number, so a run at eps=25 put the measured marker at x=938 in an 860-wide
// viewBox -- drawn clean off the chart, with the slider pinned silently at 10.
// The axis now stretches to cover whatever budget the run actually used.
const EPS_MAX_DEFAULT = 10;
const L_MIN = Math.log10(EPS_MIN);

// Quantiles of |Laplace(b)| in units of b: P(|X| <= t) = 1 - exp(-t/b), so t = b * ln(1/(1-p)).
// Used for the shaded band. The paper draws a min-max envelope over its repetitions, which is a
// sample extremum and so widens with the number of repetitions; these are fixed properties of
// the mechanism and do not move.
const Q10 = Math.log(1 / 0.9);   // 0.105 -- 10th percentile of |Laplace|/b
const Q90 = Math.log(10);        // 2.303 -- 90th percentile, so the band between
                                 // them is where 80% of single releases land.
                                 // The legend says it that way round: "10th-90th
                                 // percentile of one release" made the reader do
                                 // the subtraction to find out it meant "most of
                                 // them".

// Plot geometry (viewBox units; the SVG itself scales to its container).
const W = 860;
// Chosen so the plot area renders about as tall as the bar charts beside it:
// the SVG scales to the column width (860 -> ~530px), so PH of 382 lands at
// ~236px, the height of a measure or model histogram.
const H = 409;
const M = { l: 152, r: 18, t: 18, b: 92 }; // PH = 409 - 18 - 92 = 299, which renders at ~196px -- the bar charts' height
const PW = W - M.l - M.r;
const PH = H - M.t - M.b;

type Curve = {
  id: string;
  measureKey: MeasureKey;
  title: string;
  setIndex: 0 | 1;
  c: number; // E|error|(eps) = c / eps, already divided by the true value when relative
  // The measured point: mean |release - truth| over the repetitions at the budget the measure
  // actually ran at, in the same units as `c`. This is what the paper's experiment plots, and
  // it is the mean of the errors of individual releases -- not the error of their mean, which
  // would sit a factor of sqrt(runs) below the curve. Absent outside admin mode.
  measured?: { eps: number; mean: number; min: number; max: number; runs: number };
};

/** Colors per measure, one step darker in the light theme so every line keeps its contrast. */
export function measureColor(key: MeasureKey, isLight: boolean): string {
  const dark: Record<MeasureKey, string> = {
    mutual_information_baseline: '#38bdf8', // sky-400
    mi_proxy_tvd: '#e879f9',                // fuchsia-400
    repair_maxsat: '#34d399',               // emerald-400
    tuple_contribution: '#fbbf24',          // amber-400
  };
  const light: Record<MeasureKey, string> = {
    mutual_information_baseline: '#0369a1', // sky-700
    mi_proxy_tvd: '#a21caf',                // fuchsia-700
    repair_maxsat: '#047857',               // emerald-700
    tuple_contribution: '#b45309',          // amber-700
  };
  return (isLight ? light : dark)[key] ?? (isLight ? '#334155' : '#cbd5e1');
}

/** Two significant figures, with the trailing-zero noise stripped. */
function sig(v: number, digits = 2): string {
  return String(parseFloat(v.toPrecision(digits)));
}

function formatEps(e: number): string {
  if (!Number.isFinite(e)) return '—';
  // Integers must survive verbatim: a blanket trailing-zero strip turns 10 into 1.
  if (Number.isInteger(e)) return String(e);
  return e >= 1 ? sig(e, 3) : sig(e);
}

/**
 * Axis tick labels. Ticks sit on exact powers of ten, so render those as plain numbers while
 * they stay short and switch to 1eN past that, rather than letting toExponential print
 * "1.0e-2%" at every decade.
 */
function formatTick(v: number, relative: boolean): string {
  const shown = relative ? v * 100 : v;
  const suffix = relative ? '%' : '';
  const e = Math.round(Math.log10(shown));
  const isPow10 = Math.abs(shown - Math.pow(10, e)) <= Math.abs(shown) * 1e-9;
  if (isPow10 && (e < -3 || e > 4)) return `1e${e}${suffix}`;
  return `${sig(shown, 3)}${suffix}`;
}

/**
 * The budget a result was actually computed at. The backend reports it per measure; the epsilon
 * input is only a fallback for a response predating that, since a user can edit the input after
 * a run and anchoring the curve to it would misplace the whole line.
 */
function runEpsilon(m: any, fallbackEpsilon: string): number {
  const reported = Number(m?.epsilon);
  if (Number.isFinite(reported) && reported > 0) return reported;
  return Number(fallbackEpsilon);
}

/**
 * One legend row, built to match LeftPanel's LegendItem exactly: a 20px swatch,
 * then `text-xl md:text-2xl text-white/85`. The measure histogram sits beside
 * this panel, so anything that reads differently reads as a different kind of
 * thing.  The swatches are the chart's own marks at the chart's own values --
 * same stroke width, same dash pattern, same band opacity -- rather than an
 * approximation that drifts the next time the chart is touched.
 */
function CurveLegendItem({ swatch, label }: { swatch: React.ReactNode; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-5 h-5 flex items-center justify-center shrink-0">{swatch}</span>
      <span className="text-xl md:text-2xl text-white/85">{label}</span>
    </div>
  );
}

export default function PrivacyAccuracyPanel({
  results,
  fallbackEpsilon,
  compareToTruth,
  isLight,
  hideLegend = false,
}: {
  results: { measures: any[] } | null;
  /** The central budget, used only if a result predates the backend reporting its own. */
  fallbackEpsilon: string;
  compareToTruth: boolean;
  isLight: boolean;
  /** The measure card and this one share a single legend below them, so neither
   *  carries its own. */
  hideLegend?: boolean;
}) {
  // Start the slider where the run actually sits, so the panel opens on the user's own result
  // rather than an arbitrary budget.
  const runEps = results?.measures?.map((m) => runEpsilon(m, fallbackEpsilon)).find((e) => Number.isFinite(e) && e > 0);
  // Always include the run itself, rounded up to the next decade so the axis
  // still lands on clean powers of ten.
  const EPS_MAX =
    runEps && runEps > EPS_MAX_DEFAULT
      ? Math.pow(10, Math.ceil(Math.log10(runEps)))
      : EPS_MAX_DEFAULT;
  const L_MAX = Math.log10(EPS_MAX);
  const [epsilon, setEpsilon] = useState(() => Math.max(EPS_MIN, runEps ?? 1));

  // Re-anchor on every new run. The initializer alone only fires on first mount,
  // so after a second run at a different budget the slider still pointed at the
  // previous one -- and once the axis shrank back it sat silently pinned at the
  // new maximum. Dragging within a run is still respected; only a change of run
  // moves it.
  const lastRunEps = useRef(runEps);
  useEffect(() => {
    if (runEps && runEps !== lastRunEps.current) {
      lastRunEps.current = runEps;
      setEpsilon(Math.max(EPS_MIN, runEps));
    }
  }, [runEps]);

  // Theme-dependent chrome. Kept as explicit values rather than Tailwind classes because the
  // SVG needs them as paint attributes, and `.theme-light` rules do not reach into stroke/fill.
  const ink = isLight ? '#0f172a' : 'rgba(255,255,255,0.92)';
  const muted = isLight ? '#475569' : 'rgba(255,255,255,0.62)';
  const grid = isLight ? 'rgba(15,23,42,0.10)' : 'rgba(255,255,255,0.09)';
  const axis = isLight ? 'rgba(15,23,42,0.35)' : 'rgba(255,255,255,0.30)';
  const markerColor = isLight ? '#3f3f46' : '#a1a1aa';
  const panelBg = isLight ? 'rgba(15,23,42,0.03)' : 'rgba(255,255,255,0.04)';

  // Build one curve per (measure, criteria set) from data the histograms already carry.
  const { curves, relative } = useMemo(() => {
    const out: Curve[] = [];
    let anyMissingTruth = false;

    // Relative error needs the non-private value as a denominator. It only exists in admin
    // mode, and a measure sitting at ~0 would blow the ratio up, so the whole panel falls back
    // to absolute error unless every curve has a usable one. A chart mixing both would be
    // unreadable: the two have different units.
    const usableDenom = (m: any, k: number): number | null => {
      const t = m?.main?.trueValues?.[k];
      if (!compareToTruth || typeof t !== 'number' || !Number.isFinite(t) || Math.abs(t) <= 0) {
        return null;
      }
      return Math.abs(t);
    };

    const candidates: Array<{ m: any; k: 0 | 1 }> = [];
    for (const m of results?.measures ?? []) {
      for (const k of [0, 1] as const) {
        const std0 = m?.main?.stdValues?.[k];
        const eps0 = runEpsilon(m, fallbackEpsilon);
        if (typeof std0 !== 'number' || !Number.isFinite(std0) || std0 <= 0) continue;
        if (!Number.isFinite(eps0) || eps0 <= 0) continue;
        candidates.push({ m, k });
      }
    }

    const allRelative =
      compareToTruth && candidates.length > 0 && candidates.every(({ m, k }) => usableDenom(m, k) !== null);
    if (compareToTruth && !allRelative && candidates.length > 0) anyMissingTruth = true;

    for (const { m, k } of candidates) {
      const std0 = m.main.stdValues[k] as number;
      const eps0 = runEpsilon(m, fallbackEpsilon);
      // std = sqrt(2) * b, and b scales as 1/eps, so C = b(eps_0) * eps_0 pins the whole curve.
      let c = (std0 / Math.SQRT2) * eps0;
      const denom = allRelative ? usableDenom(m, k)! : 1;
      c /= denom;

      const me = m?.main?.measuredError;
      const meanErr = me?.mean?.[k];
      const measured =
        typeof meanErr === 'number' && Number.isFinite(meanErr) && meanErr > 0
          ? {
              eps: eps0,
              mean: meanErr / denom,
              min: Math.max(Number(me.min?.[k] ?? meanErr), 0) / denom,
              max: Number(me.max?.[k] ?? meanErr) / denom,
              runs: Number(me.runs ?? 0),
            }
          : undefined;

      out.push({
        id: `${m.measureKey}-${k}`,
        measureKey: m.measureKey,
        title: m.title,
        setIndex: k,
        c,
        measured,
      });
    }

    return { curves: out, relative: allRelative, missingTruth: anyMissingTruth };
  }, [results, fallbackEpsilon, compareToTruth]);

  // Log-log scales. Every curve is C/eps, so each is a straight line of slope -1 here; they are
  // parallel and never cross, which is why eight of them stay readable at once.
  const yBounds = useMemo(() => {
    if (!curves.length) return null;
    let lo = Infinity;
    let hi = -Infinity;
    for (const cu of curves) {
      lo = Math.min(lo, (cu.c / EPS_MAX) * Q10);
      hi = Math.max(hi, (cu.c / EPS_MIN) * Q90);
      if (cu.measured) {
        if (cu.measured.min > 0) lo = Math.min(lo, cu.measured.min);
        hi = Math.max(hi, cu.measured.max);
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo <= 0) return null;
    return { lo: Math.pow(10, Math.floor(Math.log10(lo))), hi: Math.pow(10, Math.ceil(Math.log10(hi))) };
  }, [curves]);

  const x = (e: number) => M.l + ((Math.log10(e) - L_MIN) / (L_MAX - L_MIN)) * PW;
  const y = (v: number) => {
    if (!yBounds) return M.t;
    const lo = Math.log10(yBounds.lo);
    const hi = Math.log10(yBounds.hi);
    return M.t + ((hi - Math.log10(Math.max(v, Number.MIN_VALUE))) / (hi - lo)) * PH;
  };

  const xTicks = useMemo(() => {
    const out: number[] = [];
    for (let d = Math.ceil(L_MIN); d <= Math.floor(L_MAX); d++) out.push(Math.pow(10, d));
    return out;
  }, [L_MAX]);
  const yTicks = useMemo(() => {
    if (!yBounds) return [];
    const out: number[] = [];
    const from = Math.log10(yBounds.lo);
    const to = Math.log10(yBounds.hi);
    // Thin the labels out on a tall axis so they never overlap.
    const step = Math.max(1, Math.ceil((to - from) / 7));
    for (let d = from; d <= to + 1e-9; d += step) out.push(Math.pow(10, d));
    // Drop the bottom decade. It sits on the axis line, is the least useful
    // number on the chart, and crowds the x-axis labels directly under it.
    return out.slice(1);
  }, [yBounds]);

  // The slider holds its position across re-runs, so a run at eps=25 followed by
  // one at eps=1 would leave it pointing outside the (now shorter) axis. Clamp
  // for display rather than resetting it, which would throw away the position
  // the user dragged to.
  const epsShown = Math.min(EPS_MAX, Math.max(EPS_MIN, epsilon));
  const sliderT = (Math.log10(epsShown) - L_MIN) / (L_MAX - L_MIN);

  const hasData = curves.length > 0 && yBounds !== null;
  const metricLabel = relative ? 'relative error' : 'absolute error';

  const legendColor = curves.length ? measureColor(curves[0].measureKey, isLight) : ink;

  return (
    <div className="rounded-2xl border border-white/10 bg-white/5 p-5 shadow-glow h-full flex flex-col">
      <div className="relative flex items-start justify-center gap-4">
        <h4 className="w-full text-center text-xl md:text-2xl font-extrabold text-white">
          Error vs. Privacy Budget
        </h4>
        <div className="absolute right-0 top-0">
          <Tooltip
            wide
            label={
              <span className="block space-y-2">
                <span className="block">
                  Expected error of a single ε-DP release, as a function of the privacy budget.
                  Drag the slider to read the trade-off at any ε — the curve is derived from each
                  measure's sensitivity, so nothing is recomputed and no additional budget is spent.
                </span>
                <span className="block">
                  <span className="font-semibold text-white/95">Why “relative”?</span> The error is
                  divided by the measure's true, non-private value, so it reads as a share of what
                  is being measured. The two criteria sets score far apart, and the same amount of
                  noise matters much more to the smaller one — a ratio makes them comparable, and
                  it is what the paper plots. Outside admin mode there is no true value to divide
                  by, so the axis switches to absolute error in the measure's own units.
                </span>
              </span>
            }
          >
            <HelpCircle className="w-6 h-6 text-white/45 hover:text-white/80" />
          </Tooltip>
        </div>
      </div>

      {!hasData ? (
        <div
          className="mt-4 rounded-2xl border border-white/10 p-8 text-center text-xl text-white/65"
          style={{ backgroundColor: panelBg }}
        >
          Run the measures first — the curve is built from the noise scale reported with each
          measure's score.
        </div>
      ) : (
        <>
          <div className="mt-4">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="w-full h-auto"
              role="img"
              aria-label={`Expected ${metricLabel} of each measure as a function of the privacy budget epsilon`}
            >
              <defs>
                <clipPath id="ebp-clip">
                  <rect x={M.l} y={M.t} width={PW} height={PH} />
                </clipPath>
              </defs>

              {/* Grid */}
              {xTicks.map((t) => (
                <line key={`gx-${t}`} x1={x(t)} y1={M.t} x2={x(t)} y2={M.t + PH} stroke={grid} strokeWidth={1} />
              ))}
              {yTicks.map((t) => (
                <line key={`gy-${t}`} x1={M.l} y1={y(t)} x2={M.l + PW} y2={y(t)} stroke={grid} strokeWidth={1} />
              ))}

              {/* Bands and curves. Each is a straight line on log-log, so four corners suffice. */}
              <g clipPath="url(#ebp-clip)">
                {curves.map((cu) => {
                  const color = measureColor(cu.measureKey, isLight);
                  const loL = (cu.c / EPS_MIN) * Q10;
                  const loR = (cu.c / EPS_MAX) * Q10;
                  const hiL = (cu.c / EPS_MIN) * Q90;
                  const hiR = (cu.c / EPS_MAX) * Q90;
                  return (
                    <polygon
                      key={`band-${cu.id}`}
                      points={`${x(EPS_MIN)},${y(hiL)} ${x(EPS_MAX)},${y(hiR)} ${x(EPS_MAX)},${y(loR)} ${x(EPS_MIN)},${y(loL)}`}
                      fill={color}
                      opacity={0.1}
                    />
                  );
                })}
                {curves.map((cu) => {
                  const color = measureColor(cu.measureKey, isLight);
                  return (
                    <line
                      key={`line-${cu.id}`}
                      x1={x(EPS_MIN)}
                      y1={y(cu.c / EPS_MIN)}
                      x2={x(EPS_MAX)}
                      y2={y(cu.c / EPS_MAX)}
                      stroke={color}
                      strokeWidth={2.5}
                      strokeDasharray={cu.setIndex === 1 ? '7 5' : undefined}
                      strokeLinecap="round"
                    />
                  );
                })}

                {/* Measured points: where the actual runs landed, at the budget they ran at.
                    Hollow so they read as observations against the derived lines, with a
                    whisker over the min-max of the individual releases. */}
                {curves.map((cu) =>
                  // Only while the slider is still on the budget the run used.
                  // These are observations at one epsilon; leaving them pinned
                  // there while the reader drags elsewhere invites reading them
                  // against a curve they say nothing about.
                  cu.measured && Math.abs(Math.log10(epsShown) - Math.log10(cu.measured.eps)) < 0.01 ? (
                    <g key={`meas-${cu.id}`}>
                      <line
                        x1={x(cu.measured.eps)}
                        y1={y(cu.measured.max)}
                        x2={x(cu.measured.eps)}
                        y2={y(Math.max(cu.measured.min, yBounds!.lo))}
                        stroke={measureColor(cu.measureKey, isLight)}
                        strokeWidth={2}
                        opacity={0.75}
                      />
                      <circle
                        cx={x(cu.measured.eps)}
                        cy={y(cu.measured.mean)}
                        r={6}
                        fill={isLight ? '#ffffff' : '#0B1020'}
                        stroke={measureColor(cu.measureKey, isLight)}
                        strokeWidth={2.5}
                      />
                    </g>
                  ) : null,
                )}

                {/* Slider marker: a rule at the chosen budget, with a dot where it meets each curve. */}
                <line
                  x1={x(epsShown)}
                  y1={M.t}
                  x2={x(epsShown)}
                  y2={M.t + PH}
                  stroke={markerColor}
                  strokeWidth={2}
                />
                {curves.map((cu) => (
                  <circle
                    key={`dot-${cu.id}`}
                    cx={x(epsShown)}
                    cy={y(cu.c / epsShown)}
                    r={5}
                    fill={measureColor(cu.measureKey, isLight)}
                    stroke={isLight ? '#ffffff' : '#0B1020'}
                    strokeWidth={1.5}
                  />
                ))}
              </g>

              {/* Axes */}
              <line x1={M.l} y1={M.t + PH} x2={M.l + PW} y2={M.t + PH} stroke={axis} strokeWidth={1.5} />
              <line x1={M.l} y1={M.t} x2={M.l} y2={M.t + PH} stroke={axis} strokeWidth={1.5} />

              {xTicks.map((t) => (
                <text key={`tx-${t}`} x={x(t)} y={M.t + PH + 36} textAnchor="middle" fontSize={30} fill={muted}>
                  {formatEps(t)}
                </text>
              ))}
              {yTicks.map((t) => (
                <text key={`ty-${t}`} x={M.l - 14} y={y(t) + 10} textAnchor="end" fontSize={29} fill={muted}>
                  {formatTick(t, relative)}
                </text>
              ))}

              <text x={M.l + PW / 2} y={H - 12} textAnchor="middle" fontSize={34} fill={ink} fontWeight={500}>
                privacy budget ε (log scale)
              </text>
              <text
                x={28}
                y={H / 2}
                textAnchor="middle"
                fontSize={34}
                fill={ink}
                fontWeight={500}
                transform={`rotate(-90 28 ${H / 2})`}
              >
                {metricLabel} (log scale)
              </text>
            </svg>
          </div>

          {/* Budget slider */}
          <div className="mt-4 flex items-center justify-center gap-4">
            <span className="text-2xl font-extrabold text-white whitespace-nowrap">ε = {formatEps(epsShown)}</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.001}
              value={sliderT}
              onChange={(e) => {
                const t = Number(e.target.value);
                setEpsilon(Math.pow(10, L_MIN + t * (L_MAX - L_MIN)));
              }}
              className="eps-slider w-72 max-w-[65%]"
              aria-label="Privacy budget epsilon"
            />
          </div>

          {/* Legend. Normally hidden: the measure card and this one share a single
              legend below them, so neither repeats the other's rows. Kept behind
              the flag so the panel still stands on its own. */}
          {!hideLegend && (
            <div className="mt-auto pt-4 flex justify-center">
              <div className="grid grid-cols-2 gap-y-2 gap-x-6">
                <CurveLegendItem
                  label="Criteria set 1"
                  swatch={
                    <svg width="20" height="20" aria-hidden>
                      <line x1="0" y1="10" x2="20" y2="10" stroke={legendColor}
                        strokeWidth={2.5} strokeLinecap="round" />
                    </svg>
                  }
                />
                <CurveLegendItem
                  label="Criteria set 2"
                  swatch={
                    <svg width="20" height="20" aria-hidden>
                      <line x1="0" y1="10" x2="20" y2="10" stroke={legendColor}
                        strokeWidth={2.5} strokeDasharray="7 5" strokeLinecap="round" />
                    </svg>
                  }
                />
                <CurveLegendItem
                  label="80% of noisy values"
                  swatch={
                    <span className="block w-5 h-4 rounded"
                      style={{ backgroundColor: legendColor, opacity: 0.1 }} />
                  }
                />
                {curves.some((c) => c.measured) && (
                  <CurveLegendItem
                    label={`Measured (${Math.max(...curves.map((c) => c.measured?.runs ?? 0))} runs)`}
                    swatch={
                      <svg width="20" height="20" aria-hidden>
                        <line x1="10" y1="2" x2="10" y2="18" stroke={legendColor}
                          strokeWidth={2} opacity={0.75} />
                        <circle cx="10" cy="10" r="5" fill={isLight ? '#ffffff' : '#0B1020'}
                          stroke={legendColor} strokeWidth={2.5} />
                      </svg>
                    }
                  />
                )}
              </div>
            </div>

          )}
        </>
      )}
    </div>
  );
}
