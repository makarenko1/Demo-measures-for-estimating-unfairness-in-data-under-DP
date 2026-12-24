/**
 * ResultStage.tsx - The result row: one measure, one task, one scale
 *
 * Two rows that never change place: the measure, numbered like the step whose Run button fills
 * it, and the downstream task, numbered like its own. The measure is on the scale, in the shaded
 * row, and choosing the other row puts that one on instead. The row that is not on the scale
 * stays over it as a dashed outline, so one look answers whether the task tips the way the
 * measure said it would.
 *
 * Under the scale stand the two details side by side, each named in its own heading (`detail`). A measure can be explained, so while one is on the scale pointing at it
 * offers the explanation, and clicking it opens that.
 */

import Balance from './Balance';
import Numeral from './Numeral';
import { MEASURE_OPTIONS, TASK_OPTIONS } from '../lib/options';
import type { Weighing, WeighingKey } from '../lib/types';

export type Kind = 'measure' | 'task';

/** Three decimals below 1, two below 100, one above; whole numbers stay whole: 0.040, 2.51, 2608. */
export const num = (x: number) =>
  Number.isInteger(x) ? String(x) : x.toFixed(Math.abs(x) >= 100 ? 1 : Math.abs(x) >= 1 ? 2 : 3);

const OPTIONS = [...MEASURE_OPTIONS, ...TASK_OPTIONS];
export const optionOf = (k: WeighingKey) => OPTIONS.find((o) => o.key === k) ?? OPTIONS[0];

const finite = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
export const pairOf = (w: Weighing | null): [number, number] | null =>
  w && finite(w.data.values[0]) && finite(w.data.values[1]) ? [w.data.values[0], w.data.values[1]] : null;

const ROWS: Array<{ kind: Kind; step: number; name: string }> = [
  { kind: 'measure', step: 4, name: 'Measure' },
  { kind: 'task', step: 5, name: 'Task' },
];

export default function ResultStage({
  results,
  on,
  onPick,
  running,
  done,
  admin,
  onExplain,
  detail,
}: {
  /** The latest measure and the latest task, or null where none has run. */
  results: Record<Kind, Weighing | null>;
  /** Which of the two is on the scale, or null when nothing has run. */
  on: Kind | null;
  onPick: (k: Kind) => void;
  /** A run that has not returned anything yet, by row. */
  running: Record<Kind, WeighingKey | null>;
  /** How far the running measure is, 0 to 1, where that is known. */
  done: number | null;
  admin: boolean;
  onExplain: () => void;
  /** What stands under the scale: the measure's error curve and the task's own detail. */
  detail: React.ReactNode;
}) {
  const active = on ? results[on] : null;
  const other = on ? results[on === 'measure' ? 'task' : 'measure'] : null;
  const vs = pairOf(active);
  const can = on === 'measure' && !!vs;
  const label =
    vs && active
      ? `${optionOf(active.key).title}: the scale tips toward criteria set ${vs[0] >= vs[1] ? 1 : 2}. Set 1 weighs ${num(vs[0])}, set 2 ${num(vs[1])}.`
      : 'The scale is level: nothing has run yet.';
  // The budget is only worth a word when the two rows do not share one.
  const mixed = !!results.measure && !!results.task && results.measure.eps !== results.task.eps;

  return (
    <section className="grid stage" id="stage" aria-label="Results">
      <div className="cell rhead">
        <h2>Results</h2>
      </div>
      <div className="cell weigh">
        <div className={can ? 'bal can' : 'bal'} onClick={can ? onExplain : undefined}>
          <Balance values={vs} ghost={pairOf(other)} label={label} />
          {can && (
            <button className="prompt" type="button">
              Click for explanation
            </button>
          )}
        </div>
        <div className="wbox">
          <table className="wt">
            {/* The number columns share one width, so every heading stands over the middle of its own. */}
            <colgroup>
              <col />
              {Array.from({ length: admin ? 4 : 2 }, (_, i) => (
                <col key={i} className={!admin ? 'c2' : i % 2 ? 'c4' : 'c4 n'} />
              ))}
            </colgroup>
            <thead>
              <tr>
                <td rowSpan={2} />
                {[1, 2].map((n) => (
                  <th key={n} scope="colgroup" colSpan={admin ? 2 : 1} className={`h${n}`}>
                    Criteria set {n}
                  </th>
                ))}
              </tr>
              <tr className="sub">
                {[1, 2].map((n) => [
                  <th key={`n${n}`} scope="col">
                    noisy
                  </th>,
                  admin && (
                    <th key={`t${n}`} scope="col">
                      true
                    </th>
                  ),
                ])}
              </tr>
            </thead>
            <tbody>
              {ROWS.map(({ kind, step, name }) => {
                const w = results[kind];
                const isOn = !!w && kind === on;
                const shown = w?.key ?? running[kind];
                const key = (
                  <>
                    <i className={isOn ? 'ln' : w ? 'ln dash' : 'ln none'} aria-hidden="true" />
                    <i className="disc" aria-hidden="true">
                      <Numeral n={step} />
                    </i>
                    <span>
                      <small>
                        {name}
                        {w && mixed && `, ε = ${parseFloat(w.eps.toPrecision(3))}`}
                      </small>
                      {shown && optionOf(shown).short}
                    </span>
                  </>
                );
                if (!w) {
                  return (
                    <tr key={kind} className="todo">
                      <th scope="row">
                        <span className="nm">{key}</span>
                      </th>
                      <td colSpan={admin ? 4 : 2}>
                        {!running[kind] && 'Not run yet'}
                        {running[kind] && (kind === 'measure' && done != null ? `Running, ${Math.floor(100 * done)}%` : 'Running')}
                        {running[kind] && kind === 'measure' && done != null && (
                          <span className="bar" aria-hidden="true">
                            <i style={{ transform: `scaleX(${done})` }} />
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                }
                return (
                  <tr key={kind} className={isOn ? 'on' : undefined} onClick={() => onPick(kind)}>
                    <th scope="row">
                      <button className="nm" type="button" aria-pressed={isOn}>
                        {key}
                      </button>
                    </th>
                    {[0, 1].map((i) => {
                      const sd = w.data.stdValues?.[i];
                      const t = w.data.trueValues?.[i];
                      return [
                        <td key={`n${i}`} className="nv">
                          <b>{num(w.data.values[i])}</b>
                          {/* No std until a second iteration has completed; "± 0" would claim no noise. */}
                          {finite(sd) && <span className="sd">std ± {num(sd)}</span>}
                        </td>,
                        admin && (
                          <td key={`t${i}`} className="tv">
                            {finite(t) ? num(t) : ''}
                          </td>
                        ),
                      ];
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
      {detail}
    </section>
  );
}
