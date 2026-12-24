/**
 * ErrorBudgetChart.tsx - Error against privacy budget, both axes logarithmic
 *
 * Interactive counterpart to the paper's `run_experiment_3` (relative L1 error vs epsilon).
 *
 * Nothing here is re-measured. Every measure perturbs a deterministic value with a single
 * Laplace(b) draw, and E|Laplace(b)| = b exactly, so the expected error of one release is
 *
 *     E|error|(eps) = b(eps) = C / eps,   C = b(eps_run) * eps_run
 *
 * a constant divided by epsilon. The readout already carries the exact noise std at the budget
 * the measure ran at, and std = b * sqrt(2), so C follows from numbers the sheet already holds
 * and the whole curve is drawn without a single extra DP release.
 *
 * That matters beyond convenience: re-running the measure at each slider position would spend
 * epsilon at every step and compose, so dragging the slider would leak far more than any single
 * release -- the demo would commit, live, the failure the paper is about. An analytic curve is a
 * property of the mechanism, derived from a sensitivity that is already public, and costs
 * nothing.
 *
 * Admin mode divides by the non-private value to plot relative error, matching the paper.
 * Without it there is no denominator to divide by, so the chart plots absolute error instead --
 * same 1/eps shape, no reliance on a value the private pipeline never releases.
 *
 * The slider runs under the plot at exactly its width, so it doubles as the epsilon axis. One SVG
 * unit is one screen pixel, so the text keeps its size and the chart fills its cell at any width.
 */

import { useEffect, useRef, useState } from 'react';
import { EPS_MAX, EPS_MIN } from './ConfigRow';
import type { BarGraphData } from '../lib/types';

// Half the slider's thumb: the track starts and ends under the plot's edges.
const THUMB = 14;

// Quantiles of |Laplace(b)| in units of b: P(|X| <= t) = 1 - exp(-t/b), so t = b * ln(1/(1-p)).
// The band between them is where 80% of single releases land.
const Q10 = 0.105; // ln(1/0.9)
const Q90 = 2.303; // ln(10)

export default function ErrorBudgetChart({
  name,
  data,
  running,
  admin,
  epsRun,
  epsilon,
  setEpsilon,
}: {
  /** The measure the curve is about, or null before any measure has run. */
  name: string | null;
  data: BarGraphData | null;
  /** The measure is running and has not returned anything yet. */
  running: boolean;
  admin: boolean;
  /** The budget the result on screen was actually computed at. */
  epsRun: number;
  /** The budget in the configuration box, which the slider writes to. */
  epsilon: number;
  setEpsilon: (v: number) => void;
}) {
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [{ W, H, F }, setSize] = useState({ W: 430, H: 180, F: 23 });

  useEffect(() => {
    const el = plotRef.current;
    if (!el) return;
    const measure = () => setSize({ W: el.clientWidth || 430, H: el.clientHeight || 180, F: parseFloat(getComputedStyle(el).fontSize) || 23 });
    measure();
    const obs = new ResizeObserver(measure);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // One text size, the row's; the margins are what that text needs.
  const TICK = F;
  const SUP = Math.round(F * 0.83);
  const LABEL = F;
  const u = F / 23;
  const M = { l: Math.round(97 * u), r: Math.round(67 * u), t: Math.round(18 * u), b: Math.round(31 * u) };
  const PW = Math.max(1, W - M.l - M.r);
  const PH = Math.max(1, H - M.t - M.b);
  const lx = (e: number) => M.l + (PW * (Math.log10(e) + 2)) / 3;

  // C for each set: the expected |error| of one release, carried to eps = 1.
  const cs = [0, 1].map((i) => {
    const std = Number(data?.stdValues?.[i]);
    const tru = Number(data?.trueValues?.[i]);
    const denom = admin && Number.isFinite(tru) && Math.abs(tru) > 0 ? Math.abs(tru) : 1;
    return (std / Math.SQRT2 / denom) * (epsRun > 0 ? epsRun : 1);
  });
  const usable = !!data && cs.every((c) => Number.isFinite(c) && c > 0);

  // The y range hugs the bands, with a little room; before a run it shows 10^-3 to 10^2.
  let L0 = -3;
  let L1 = 2;
  if (usable) {
    L0 = Math.log10(Math.min(...cs) / EPS_MAX * Q10) - 0.15;
    L1 = Math.log10(Math.max(...cs) / EPS_MIN * Q90) + 0.15;
  }
  const ly = (v: number) => M.t + PH * (1 - (Math.log10(v) - L0) / (L1 - L0));
  // Powers of ten, thinned until their labels stand clear of each other.
  const step = Math.max(1, Math.ceil((28 * u * (L1 - L0)) / PH));
  const decades: number[] = [];
  for (let d = Math.ceil(L0); d <= Math.floor(L1); d++) if (d % step === 0) decades.push(d);

  // Labels sit just past the right end of each line, outside the plot, kept apart.
  const ends = usable ? cs.map((c, i) => ({ i, y: ly(c / EPS_MAX) })).sort((p, q) => p.y - q.y) : [];
  for (let k = 1; k < ends.length; k++) if (ends[k].y - ends[k - 1].y < 24 * u) ends[k].y = ends[k - 1].y + 24 * u;
  const over = ends.length ? Math.max(0, ends[ends.length - 1].y - (M.t + PH)) : 0;

  const epsShown = Math.min(EPS_MAX, Math.max(EPS_MIN, epsilon));
  const epsText = epsShown >= 1 ? parseFloat(epsShown.toFixed(1)) : parseFloat(epsShown.toPrecision(2));
  const ex = lx(epsShown);
  const yTitle = `${admin ? 'relative' : 'absolute'} error`;

  return (
    <div className="cell err curve">
      <div className="ehead">
        <h3>{name ? `${name} error` : 'Error'} vs ε</h3>
      </div>

      <div className="plot" ref={plotRef}>
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Expected ${yTitle} of each criteria set against the privacy budget, both on log scales`}>
          <title>Line: expected error of one release. Band: where 80% of releases fall.</title>
          {decades.map((d) => (
            <g key={d}>
              <line className="gr" x1={M.l} x2={M.l + PW} y1={ly(10 ** d)} y2={ly(10 ** d)} />
              <text x={M.l - 8} y={ly(10 ** d) + 6 * u} textAnchor="end" fontSize={TICK}>
                10
                <tspan dy={-8 * u} fontSize={SUP}>
                  {String(d).replace('-', '−')}
                </tspan>
              </text>
            </g>
          ))}
          {[0.01, 0.1, 1, 10].map((e) => (
            <g key={e}>
              <line className="gr" x1={lx(e)} x2={lx(e)} y1={M.t} y2={M.t + PH} />
              <text x={lx(e)} y={M.t + PH + 23 * u} textAnchor="middle" fontSize={TICK}>
                {e}
              </text>
            </g>
          ))}

          {usable &&
            cs.map((c, i) => (
              <g key={i} className={`c${i + 1}`}>
                {/* The set's band: where 80% of single releases land. */}
                <polygon
                  points={
                    `${lx(EPS_MIN)},${ly((c / EPS_MIN) * Q90)} ${lx(EPS_MAX)},${ly((c / EPS_MAX) * Q90)} ` +
                    `${lx(EPS_MAX)},${ly((c / EPS_MAX) * Q10)} ${lx(EPS_MIN)},${ly((c / EPS_MIN) * Q10)}`
                  }
                />
                <line x1={lx(EPS_MIN)} y1={ly(c / EPS_MIN)} x2={lx(EPS_MAX)} y2={ly(c / EPS_MAX)} />
              </g>
            ))}
          {ends.map((e) => (
            <text key={e.i} className={`t${e.i + 1}`} x={M.l + PW + 8} y={Math.max(M.t + 14 * u, e.y - over + 6 * u)} fontSize={LABEL}>
              Set {e.i + 1}
            </text>
          ))}
          {!usable && (
            <text x={M.l + PW / 3} y={M.t + PH / 2 + 7} textAnchor="middle" fontSize={LABEL} className="none">
              {data ? 'No std yet' : running ? 'Running' : 'Not run yet'}
            </text>
          )}

          <line className="ax" x1={ex} x2={ex} y1={M.t} y2={M.t + PH} />
          {usable &&
            cs.map((c, i) => (
              <rect key={i} className={`k${i + 1}`} x={ex - 6} y={ly(c / epsShown) - 6} width="12" height="12" />
            ))}
          <polyline className="ax" points={`${M.l},${M.t} ${M.l},${M.t + PH} ${M.l + PW},${M.t + PH}`} />
          <text x={19 * u} y={M.t + PH / 2} textAnchor="middle" fontSize={TICK - 1} transform={`rotate(-90 ${19 * u} ${M.t + PH / 2})`} className="yt">
            {yTitle}
          </text>
        </svg>
      </div>

      <label
        className="sl"
        htmlFor="slide"
        style={{ ['--p' as string]: `${(((Math.log10(epsShown) + 2) / 3) * 100).toFixed(2)}%` }}
      >
        <span style={{ width: M.l - THUMB }}>ε={epsText}</span>
        <input
          id="slide"
          type="range"
          min={-2}
          max={1}
          step={0.01}
          value={Math.log10(epsShown)}
          aria-valuetext={`ε = ${epsText}`}
          style={{ flex: 'none', width: PW + 2 * THUMB }}
          onChange={(e) => setEpsilon(10 ** Number(e.target.value))}
        />
      </label>
    </div>
  );
}
