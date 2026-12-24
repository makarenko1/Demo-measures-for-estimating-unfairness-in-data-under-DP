/**
 * StepMarks.tsx - The flow numbers
 *
 * A big numbered disc on the left border of each step's first cell: 1 dataset, 2 fairness
 * criteria sets, 3 configuration, 4 measure, 5 downstream tasks. Done steps fill in and get a check; the next
 * one to do pulses. They are positioned against the sheet rather than placed in the flow, so
 * they can straddle a cell border -- which is what makes them read as marks on a drawing
 * instead of another column of UI.
 *
 * Every disc sits at the same height from the top of its cell: its top edge rises a little
 * above the cell's top border.
 */

import Numeral from './Numeral';
import { useCallback, useEffect, useLayoutEffect, useRef } from 'react';

const STEPNAME = ['', 'Dataset', 'Fairness criteria sets', 'Configuration', 'Measure', 'Downstream tasks'];

export default function StepMarks({
  sheetRef,
  done,
}: {
  sheetRef: React.RefObject<HTMLElement>;
  /** Steps 1 to 5, in order. */
  done: [boolean, boolean, boolean, boolean, boolean];
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const shown = useRef(false);

  const place = useCallback(() => {
    const sheet = sheetRef.current;
    const marks = ref.current;
    if (!sheet || !marks) return;
    const sh = sheet.getBoundingClientRect();
    const d = marks.querySelector<HTMLElement>('.step')?.offsetHeight ?? 84;
    const at = (sel: string) => {
      const r = sheet.querySelector(sel)?.getBoundingClientRect();
      return r ? { x: r.left - sh.left + 1.5, y: r.top - sh.top + d * 0.52 } : null;
    };
    const pos: Record<string, { x: number; y: number } | null> = {
      '1': at('.data'),
      '2': at('.set.s1'),
      '3': at('.ctl .cell'),
      '4': at('.pick.mpick .head'),
      '5': at('#tpick .head'),
    };
    marks.querySelectorAll<HTMLElement>('.step').forEach((el) => {
      const p = pos[el.dataset.step ?? ''];
      if (!p) return;
      el.style.left = `${p.x}px`;
      el.style.top = `${p.y}px`;
    });
  }, [sheetRef]);

  useLayoutEffect(place);

  useEffect(() => {
    const sheet = sheetRef.current;
    if (!sheet) return;
    let frame = 0;
    const update = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(place);
    };
    const ro = new ResizeObserver(update);
    ro.observe(sheet);
    window.addEventListener('resize', update);
    void document.fonts?.ready.then(() => {
      place();
      if (!shown.current) {
        shown.current = true;
        requestAnimationFrame(() => ref.current?.classList.add('steps-in'));
      }
    });
    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
      window.removeEventListener('resize', update);
    };
  }, [sheetRef, place]);

  const flags = [false, ...done];
  const now = [1, 2, 3, 4, 5].find((n) => !flags[n]);

  return (
    <div className="stepmarks" ref={ref}>
      {[1, 2, 3, 4, 5].map((n, i) => {
        const isDone = flags[n];
        const state = isDone ? 'done' : n === now ? 'next' : 'to do';
        return (
          <span
            key={n}
            className={`step${isDone ? ' done' : ''}${n === now ? ' now' : ''}`}
            data-step={n}
            style={{ ['--i' as string]: String(i) }}
            role="img"
            aria-label={`Step ${n} of 5, ${STEPNAME[n]}: ${state}`}
          >
            <Numeral n={n} />
            <i className="ok" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="18" height="18">
                <path
                  d="M5 12.5l4.5 4.5L19 7.5"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="3.5"
                  strokeLinecap="square"
                />
              </svg>
            </i>
          </span>
        );
      })}
    </div>
  );
}
