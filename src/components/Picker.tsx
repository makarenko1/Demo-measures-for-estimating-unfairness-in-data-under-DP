/**
 * Picker.tsx - The segmented control the measure and the downstream task are chosen with
 *
 * Each option is a choice plus its own help mark, so the four explanations stay separate --
 * they are only really meaningful next to each other. The label and its mark are centred together,
 * the mark right after the word as everywhere else. The whole option can be clicked.
 *
 * The label size follows the row's width (a share of it, 22 to 33px; 20px on a phone), so the
 * longest label and its mark always fit on one line. On a narrow screen the shared last word
 * ("Unfairness", "(baseline)", "Model") is dropped instead of wrapping.
 */

import Help from './Help';
import type { Option } from '../lib/options';

/** Splits a trailing shared word off the label so CSS can hide it when the row narrows. */
function splitLabel(label: string): [string, string | null] {
  const m = label.match(/^(.*?)( Unfairness| \(baseline\)| Model)$/);
  return m ? [m[1], m[2]] : [label, null];
}

export default function Picker<K extends string>({
  options,
  value,
  onChange,
  ariaLabel,
  name,
  cols,
}: {
  options: Array<Option<K>>;
  value: K;
  onChange: (k: K) => void;
  ariaLabel: string;
  /** Used to build unique tooltip ids, so two pickers on the sheet cannot collide. */
  name: string;
  /** Columns in the row. The measures sit two across; the tasks three. */
  cols: number;
}) {
  return (
    <div
      className="seg"
      role="group"
      aria-label={ariaLabel}
      style={{ ['--cols' as string]: String(cols) }}
    >
      {options.map((o) => {
        const [head, tail] = splitLabel(o.label);
        const on = o.key === value;
        return (
          <div className={on ? 'opt on' : 'opt'} key={o.key}>
            <button
              className="choice"
              type="button"
              aria-pressed={on}
              onClick={() => onChange(o.key)}
            >
              <span>
                {head}
                {tail && <span className="long">{tail}</span>}
              </span>
            </button>
            <Help about={o.label} id={`tip-${name}-${o.key}`}>
              {o.desc}
            </Help>
          </div>
        );
      })}
    </div>
  );
}
