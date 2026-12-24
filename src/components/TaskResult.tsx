/**
 * TaskResult.tsx - What stands under the scale after a task has run, beside the measure's error curve
 *
 * The scale only shows which set is heavier and by how much. For a model, this shows what the
 * tilt leaves out: how far the noise moves each gap, as a whisker of one standard deviation on a
 * common axis. For the queries it shows where each gap comes from: one bar per group, on a scale
 * both queries share, so the gap is the step between the tallest bar and the shortest.
 * In admin mode the true value is written beside or under the noisy one, as in the table above.
 */

import { num } from './ResultStage';
import type { AggQueryResult, BarGraphData } from '../lib/types';

/** Holds the place of the detail until the task has returned something. */
export const TaskRunning = ({ name }: { name: string }) => (
  <div className="cell err task">
    <div className="ehead">
      <h3>{name}</h3>
    </div>
    <p className="wait">Running</p>
  </div>
);

/** A round number at or above x, and the ticks up to it. */
function axis(x: number) {
  const mag = 10 ** Math.floor(Math.log10(x || 1));
  const step = [0.2, 0.25, 0.5, 1, 2].map((m) => m * mag).find((s) => x / s <= 4) ?? 2 * mag;
  const n = Math.max(1, Math.ceil(x / step - 1e-9));
  return { top: n * step, ticks: Array.from({ length: n + 1 }, (_, i) => parseFloat((i * step).toPrecision(6))) };
}

export function ModelDetail({ name, data, admin }: { name: string; data: BarGraphData; admin: boolean }) {
  const sd = [0, 1].map((i) => Number(data.stdValues?.[i] ?? 0) || 0);
  const t = [0, 1].map((i) => (admin && typeof data.trueValues?.[i] === 'number' ? data.trueValues[i] : null));
  const { top, ticks } = axis(Math.max(...[0, 1].map((i) => data.values[i] + sd[i]), 1e-6));
  const p = (x: number) => `${Math.max(0, Math.min(100, (100 * x) / top))}%`;
  return (
    <div className="cell err task">
      <div className="ehead">
        <h3>{name} gap ± std</h3>
      </div>
      <div className={admin ? 'mb adm' : 'mb'}>
        <div className="mr hd">
          <span />
          <span />
          <span>noisy</span>
          {admin && <span>true</span>}
        </div>
        {[0, 1].map((i) => (
          <div key={i} className="mr">
            <span>Set {i + 1}</span>
            <div className="mt">
              {ticks.map((x) => (
                <i key={x} className="gl" style={{ left: p(x) }} />
              ))}
              <i className="fl" style={{ width: p(data.values[i]), background: `var(--set${i + 1})` }} />
              {sd[i] > 0 && (
                <i className="wh" style={{ left: p(data.values[i] - sd[i]), right: `calc(100% - ${p(data.values[i] + sd[i])})` }} />
              )}
            </div>
            <b>{num(data.values[i])}</b>
            {admin && <em>{t[i] != null ? num(t[i] as number) : ''}</em>}
          </div>
        ))}
        <div className="mr ax">
          <span />
          <div className="mt">
            {ticks.map((x) => (
              <span key={x} style={{ left: p(x) }}>
                {x}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

/** What a bar carries: 5.1, 0.28, 128. The exact value is in the bar's title. */
const short = (x: number) => x.toFixed(Math.abs(x) >= 10 ? 0 : Math.abs(x) >= 1 ? 1 : 2);

export function QueryDetail({
  results,
  admin,
}: {
  results: { q1: AggQueryResult | null; q2: AggQueryResult | null };
  admin: boolean;
}) {
  const qs = [results.q1, results.q2];
  const all = qs
    .flatMap((q) => q?.rows ?? [])
    .map((r) => r.value)
    .filter(Number.isFinite);
  const top = Math.max(...all, 1e-9);
  const h = (v: number) => `${Math.max(0, (100 * v) / top)}%`;
  const n = qs.reduce((s, q) => s + (q?.rows.length ?? 0), 0);
  return (
    <div className="cell err task">
      <div className="ehead">
        <h3>Query result per group</h3>
      </div>
      <div className="qr" style={{ gridTemplateColumns: 'auto ' + qs.map((q) => `minmax(4.8em, ${q?.rows.length || 1}fr)`).join(' ') }}>
        <div className="rh">
          <span>noisy</span>
          {admin && <span>true</span>}
        </div>
        {qs.map((q, i) => {
          const rows = q?.rows ?? [];
          const vs = rows.map((r) => r.value);
          return (
            <figure key={i} className={admin ? 'cols adm' : 'cols'} style={{ ['--n' as string]: rows.length || 1 }}>
              {rows.map((r, j) => {
                // With many groups only the two that make the gap keep their number.
                const show = n <= 9 || r.value === Math.max(...vs) || r.value === Math.min(...vs);
                return (
                  <div key={j} title={`${q?.groupLabel} ${r.group}: ${num(r.value)}${admin && typeof r.trueValue === 'number' ? `, true ${num(r.trueValue)}` : ''}`}>
                    <b>{show ? short(r.value) : ''}</b>
                    {admin && <em>{show && typeof r.trueValue === 'number' ? short(r.trueValue) : ''}</em>}
                    <span className="col">
                      <i style={{ height: h(r.value), background: `var(--set${i + 1})` }} />
                    </span>
                    <span>{r.group}</span>
                  </div>
                );
              })}
              <figcaption>
                Set {i + 1}: {q?.groupLabel}
              </figcaption>
            </figure>
          );
        })}
      </div>
    </div>
  );
}
