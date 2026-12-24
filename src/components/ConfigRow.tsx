/**
 * ConfigRow.tsx - Step 3: the budget, k, and admin mode
 *
 * Three boxes, each a label, its help mark and its control. Every private step in the app draws
 * on this one epsilon: the measure, the model, the aggregate queries and the explanation. The
 * slider under the trade-off chart writes to the same number, so the budget shown here is always
 * the budget the next run will spend.
 *
 * The design bounds epsilon to the chart's range, [0.01, 10], and the box clamps to it.
 */

import Help from './Help';

export const EPS_MIN = 0.01;
export const EPS_MAX = 10;

export default function ConfigRow({
  epsilon,
  setEpsilon,
  tupleK,
  setTupleK,
  admin,
  setAdmin,
}: {
  epsilon: string;
  setEpsilon: (v: string) => void;
  tupleK: number;
  setTupleK: (v: number) => void;
  admin: boolean;
  setAdmin: (v: boolean) => void;
}) {
  return (
    <section className="grid ctl" aria-label="Configuration">
      <div className="cell">
        <label className="lab" htmlFor="eps">
          Privacy budget <span className="eps">ε</span>
        </label>
        <Help about="the privacy budget">Smaller ε gives stronger privacy and noisier results.</Help>
        <input
          id="eps"
          type="number"
          min={EPS_MIN}
          step={0.1}
          value={epsilon}
          onChange={(e) => {
            const raw = e.target.value;
            const v = Number(raw);
            if (raw !== '' && Number.isFinite(v) && v > 0) {
              setEpsilon(String(Math.min(EPS_MAX, Math.max(EPS_MIN, v))));
            } else {
              setEpsilon(raw);
            }
          }}
        />
      </div>

      <div className="cell">
        <label className="lab" htmlFor="k">
          k
        </label>
        <Help about="k">How many top tuples the Contribution-based measure uses.</Help>
        <input
          id="k"
          type="number"
          min={1}
          value={Number.isFinite(tupleK) ? tupleK : ''}
          onChange={(e) => setTupleK(Math.max(1, Math.floor(Number(e.target.value) || 1)))}
        />
      </div>

      <div className="cell">
        <label className="lab" htmlFor="admin">
          Admin mode
        </label>
        <Help about="admin mode">Shows the true, noise-free value beside each result.</Help>
        <input
          id="admin"
          className="switch"
          type="checkbox"
          checked={admin}
          onChange={(e) => setAdmin(e.target.checked)}
        />
      </div>
    </section>
  );
}
