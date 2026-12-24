/**
 * Balance.tsx - The one scale on the sheet
 *
 * A geometric balance whose two weights are flat squares, each with the area of one set's score,
 * on a beam that tips toward the heavier set. Area rather than height, because the two scores
 * can differ by an order of magnitude and a bar pair would read as "one of them is nothing".
 *
 * Every weighing is normalised to its own heavier set, so the tilt has no unit: a repair cost in
 * tuples, a TVD score and a model's parity gap can share the scale. That is what the dashed
 * outline is for: it is a second weighing, laid over the first, and the question it answers is
 * whether the two tip the same way.
 *
 * When the two weighings trade places each glides to where the other was, so the eye can follow
 * which one is now solid. With reduced motion they are simply there.
 *
 * The viewBox hugs what is drawn, so there is no empty room above the weights.
 */

import { useLayoutEffect, useRef, useState } from 'react';

const L = 160; // half the beam
const BIG = 120; // the side of the heavier weight
const LIFT = 6; // the weights stand on the beam's top edge
const FOOT = 84;

type Pair = [number, number];

function weigh([a, b]: Pair) {
  const mx = Math.max(a, b);
  const deg = 14 * Math.max(-1, Math.min(1, mx > 0 ? (a - b) / mx : 0));
  const side = (v: number) => (mx > 0 ? Math.max(12, BIG * Math.sqrt(Math.max(v, 0) / mx)) : 12);
  return { deg, w: [side(a), side(b)] as Pair };
}

/** The highest point and the sideways reach of a tilted beam with its weights. */
function extent(deg: number, w: Pair) {
  const r = (-deg * Math.PI) / 180;
  const pts = [
    [-L, 6], [L, 6],
    [-L, -w[0] - LIFT], [-L + w[0], -w[0] - LIFT],
    [L, -w[1] - LIFT], [L - w[1], -w[1] - LIFT],
  ].map(([x, y]) => [x * Math.cos(r) - y * Math.sin(r), x * Math.sin(r) + y * Math.cos(r)]);
  return { top: Math.min(...pts.map((p) => p[1])), reach: Math.max(...pts.map((p) => Math.abs(p[0]))) };
}

const GLIDE = 420; // ms; the row's shade and line in index.css take as long
const inOut = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);

/** A weighing on its way from where it was drawn last. A new one starts on a level beam if `level`. */
function useGlide(to: ReturnType<typeof weigh> | null, level: boolean) {
  const [now, setNow] = useState(to);
  const at = useRef(to);
  const key = to ? [to.deg, ...to.w].join() : '';
  useLayoutEffect(() => {
    const show = (x: typeof to) => {
      at.current = x;
      setNow(x);
    };
    const from = at.current ?? (to && level ? { ...to, deg: 0 } : null);
    if (!to || !from || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return show(to);
    let id = 0;
    let t0 = 0;
    const mix = (a: number, b: number, k: number) => a + (b - a) * k;
    const tick = (t: number) => {
      t0 ||= t;
      const k = inOut(Math.min(1, (t - t0) / GLIDE));
      show({ deg: mix(from.deg, to.deg, k), w: [mix(from.w[0], to.w[0], k), mix(from.w[1], to.w[1], k)] });
      if (t - t0 < GLIDE) id = requestAnimationFrame(tick);
    };
    show(from);
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
    // `key` is the whole of `to`; the object itself is new on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, level]);
  return now;
}

export default function Balance({
  values,
  ghost,
  label,
}: {
  /** The two scores on the scale, or null when nothing has been weighed. */
  values: Pair | null;
  /** A second weighing, drawn as a dashed outline over the first. */
  ghost: Pair | null;
  label: string;
}) {
  const mainTo = values ? weigh(values) : null;
  const otherTo = values && ghost ? weigh(ghost) : null;
  const main = useGlide(mainTo, true);
  const other = useGlide(otherTo, false);
  const idle: Pair = [84, 84];
  // Framed for where they are going, which is the same frame when they trade places.
  const ext = [extent(mainTo?.deg ?? 0, mainTo?.w ?? idle), ...(otherTo ? [extent(otherTo.deg, otherTo.w)] : [])];
  const top = Math.floor(Math.min(...ext.map((e) => e.top))) - 4;
  const half = Math.ceil(Math.max(...ext.map((e) => e.reach))) + 4;

  const outline = (w: Pair, cls: string) => (
    <>
      <rect className={`${cls} o1`} x={-L} y={-w[0] - LIFT} width={w[0]} height={w[0]} />
      <rect className={`${cls} o2`} x={L - w[1]} y={-w[1] - LIFT} width={w[1]} height={w[1]} />
    </>
  );

  return (
    <svg className="scale" viewBox={`${-half} ${top} ${2 * half} ${FOOT + 14 - top}`} role="img" aria-label={label}>
      <polygon className="ink" points={`0,4 -46,${FOOT} 46,${FOOT}`} />
      <rect className="ink" x="-110" y={FOOT} width="220" height="10" />
      <g transform={`rotate(${-(main?.deg ?? 0)})`}>
        <rect className="ink" x={-L} y="-6" width={2 * L} height="12" />
        {main ? (
          <>
            <rect className="w1" x={-L} y={-main.w[0] - LIFT} width={main.w[0]} height={main.w[0]} />
            <rect className="w2" x={L - main.w[1]} y={-main.w[1] - LIFT} width={main.w[1]} height={main.w[1]} />
          </>
        ) : (
          outline(idle, 'empty')
        )}
      </g>
      {other && (
        <g transform={`rotate(${-other.deg})`}>
          {/* One contour, the beam's top edge with the weights on it, so no two dashed lines run side by side. */}
          <path
            className="ghost"
            d={`M${-L},${-LIFT} v${-other.w[0]} h${other.w[0]} v${other.w[0]} M${-L},${-LIFT} H${L} M${L},${-LIFT} v${-other.w[1]} h${-other.w[1]} v${other.w[1]}`}
          />
        </g>
      )}
      <circle className="pin" r="10" />
    </svg>
  );
}
