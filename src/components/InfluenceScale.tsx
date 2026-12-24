/**
 * InfluenceScale.tsx - The explanation, drawn as the scale it explains
 *
 * The most influential groups stand as weights on the balance: on the side of the set each one
 * tips the score toward, with the area of its influence. The beam leans the way the measure
 * itself leans, so this is the scale of the Results section with its load taken apart. The
 * weights need not add up to the tilt: groups overlap, and only the most influential are shown.
 *
 * The weights are the released influences. The true one (admin mode) is written under each, as
 * everywhere else, and has no mark of its own.
 *
 * An influence of 1, the whole gap, has the same area in every window, so the explanations of two
 * measures can be compared. Only a release too large for the window shrinks the scale.
 *
 * Text is HTML over the SVG, one unit is one pixel, and the height is what the labels need, so
 * the window has no empty room and the type keeps its size at any width.
 */

import { Fragment, useLayoutEffect, useRef, useState } from 'react';

export type Weight = {
  label: string;
  aliases: string[];
  /** The released influence, positive toward the higher set, and its half-interval. */
  v: number;
  margin: number;
  tru: number | null;
};

/** Signed, two decimals, with a true minus and no negative zero. */
export const sgn = (x: number) =>
  Math.abs(x) < 0.005 ? '0.00' : `${x < 0 ? '−' : ''}${Math.abs(x).toFixed(2)}`;

// Sizes at a text of 23px.
const UNIT = 36; // the side of a weight with an influence of 1
const BIG = 100; // no weight is wider than this
const TILT = 2; // degrees; enough to say which way, little enough to stay compact

/** "priors_count = 3": breaks before the equals sign, or after an underscore if it must. */
function Name({ text }: { text: string }) {
  const [attr, ...rest] = text.split(' = ');
  const value = rest.join(' = ');
  return (
    <>
      {attr.split('_').map((p, i) => (
        <Fragment key={i}>
          {i > 0 && (
            <>
              _<wbr />
            </>
          )}
          {p}
        </Fragment>
      ))}
      {value && ' '}
      {value && <span className={value.length <= 20 ? 'whole' : undefined}>={'\u00a0'}
        {value}</span>}
    </>
  );
}

/** How wide the text of a label is on one line, at a font size of `px`. */
let pen: CanvasRenderingContext2D | null = null;
function widthOf(w: Weight, px: number) {
  pen ??= document.createElement('canvas').getContext('2d');
  if (!pen) return px * 0.55 * w.label.length;
  pen.font = `700 ${px}px Karla, sans-serif`;
  return Math.max(pen.measureText(w.label).width, pen.measureText(`noisy ${sgn(w.v)} ± ${w.margin.toFixed(2)}`).width);
}

export default function InfluenceScale({ weights, hi }: { weights: Weight[]; hi: 1 | 2 }) {
  const box = useRef<HTMLDivElement | null>(null);
  const [{ W, F }, setSize] = useState({ W: 720, F: 23 });
  const [heights, setHeights] = useState<number[]>([]);

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => {
      setSize({ W: el.clientWidth || 720, F: parseFloat(getComputedStyle(el).fontSize) || 23 });
      const h = [...el.querySelectorAll<HTMLElement>('.wl')].map((x) => x.offsetHeight);
      setHeights((old) => (old.length === h.length && old.every((x, i) => x === h[i]) ? old : h));
    };
    measure();
    const obs = new ResizeObserver(measure);
    obs.observe(el);
    el.querySelectorAll('.wl').forEach((x) => obs.observe(x));
    return () => obs.disconnect();
  }, [weights]);

  // The drawing grows with the text, so the window looks the same at every size.
  const k = Math.max(0.8, F / 23);
  const [HALF, FOOT] = [5 * k, 32 * k];

  // Which arm each group stands on, the heaviest furthest out.
  const setOf = (w: Weight) => (w.v >= 0 ? hi : 3 - hi);
  const arm = (s: number) =>
    weights.map((w, i) => ({ w, i })).filter(({ w }) => setOf(w) === s).sort((p, q) => Math.abs(q.w.v) - Math.abs(p.w.v));
  const left = arm(1);
  const right = arm(2).reverse();

  // Every name stands on one line, and each label gets the room its own text needs. Names too long
  // for the window shrink together, to 12px at the least; past that, as on a phone, they wrap.
  const gap = 0.7 * F;
  const wide = weights.map((w) => widthOf(w, F) + gap);
  const all = wide.reduce((s, n) => s + n, 0);
  const bare = left.length && right.length ? 0 : 3 * F; // the least an arm with nothing on it takes
  const fit = Math.min(1, (W - bare) / all);
  const one = F * fit >= 12;
  const need = (gs: Array<{ i: number }>) => gs.reduce((s, g) => s + wide[g.i] * fit, 0);
  const [nl, nr] = [left.length ? need(left) : bare, right.length ? need(right) : bare];
  // The pivot stands in the middle unless one arm needs more than half.
  const px = Math.min(Math.max(W / 2, nl), W - nr);

  const mx = Math.max(...weights.map((w) => Math.abs(w.v)), 1e-9);
  const unit = Math.min(UNIT * k, (BIG * k) / Math.sqrt(mx));
  const side = (v: number) => unit * Math.sqrt(Math.abs(v));
  const rad = ((hi === 1 ? -TILT : TILT) * Math.PI) / 180;

  // What an arm has to spare is shared out evenly between its groups.
  const spread = <T extends { i: number }>(gs: T[], from: number, len: number) => {
    const spare = (len - need(gs)) / Math.max(1, gs.length);
    let x = from;
    return gs.map((g) => {
      const room = wide[g.i] * fit + spare;
      x += room;
      return { ...g, x: x - room / 2, room };
    });
  };
  const placed = [
    ...spread(left, 0, px),
    ...spread(right, px, W - px),
  ].map((g) => {
    const a = Math.max(8, side(g.w.v));
    const d = (g.x - px) / Math.cos(rad);
    // The label stands over the weight, on the tilted beam.
    const top = d * Math.sin(rad) - HALF - a - 5;
    return { ...g, a, d, top };
  });

  const up = Math.max(...placed.map((g) => (heights[g.i] ?? 80) - g.top), 40);
  const py = Math.ceil(up) + 2;
  // Room under the lower end of the beam for the caption of its side.
  const drop = (hi === 1 ? px : W - px) * Math.sin(Math.abs(rad));
  // The pivot's foot may reach over a caption when it stands near an end of the beam.
  const cap = 6.6 * F;
  const near = px - 34 * k < cap || px + 34 * k > W - cap;
  const H = py + Math.ceil(Math.max(FOOT + 6 + (near ? F + 4 : 0), drop + HALF + F + 12 * k));
  const arms = [px / Math.cos(rad) - 6, (W - px) / Math.cos(rad) - 6];

  return (
    <div className="iscale" ref={box} style={{ height: H }}>
      <svg width={W} height={H} aria-hidden="true">
        <polygon className="ink" points={`${px},${py} ${px - 24 * k},${py + FOOT} ${px + 24 * k},${py + FOOT}`} />
        <rect className="ink" x={px - 34 * k} y={py + FOOT} width={68 * k} height={5 * k} />
        <g transform={`translate(${px} ${py}) rotate(${(rad * 180) / Math.PI})`}>
          {placed.map((g) => (
            <g key={g.i}>
              <rect
                className={`w${setOf(g.w)}`}
                x={g.d - g.a / 2}
                y={-HALF - g.a}
                width={g.a}
                height={g.a}
              />
            </g>
          ))}
          <rect className="ink" x={-arms[0]} y={-HALF} width={arms[0] + arms[1]} height={2 * HALF} />
        </g>
        <circle className="pin" cx={px} cy={py} r={6 * k} />
      </svg>
      {placed.map((g) => (
        <div
          key={g.i}
          className={one ? 'wl one' : 'wl'}
          title={g.w.aliases.length ? `Same rows: ${g.w.aliases.join(', ')}` : undefined}
          style={{ left: g.x, bottom: H - py - g.top, width: g.room, fontSize: one ? F * fit : undefined }}
        >
          <span className="wname">
            {one ? g.w.label : <Name text={g.w.label} />}
          </span>
          <span className="wn">
            noisy <b>{sgn(g.w.v)}</b> <span>± {g.w.margin.toFixed(2)}</span>
          </span>
          {g.w.tru != null && <span className="wn">true {sgn(g.w.tru)}</span>}
        </div>
      ))}
      <span className="side s-l">Toward set 1</span>
      <span className="side s-r">Toward set 2</span>
    </div>
  );
}
