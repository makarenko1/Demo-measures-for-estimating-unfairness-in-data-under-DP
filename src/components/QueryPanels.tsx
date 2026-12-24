/**
 * QueryPanels.tsx - Step 5, when the task is the aggregate queries: the two queries themselves
 *
 * One per criteria set, headed in its colour. They are part of choosing the task, so they stand
 * under the picker and above the result: read the query, choose average or median, run it, and
 * see what it returned below.
 */

import { useEffect, useLayoutEffect, useRef, useState } from 'react';

/** Highlights the attributes taken from the criterion, in bold. */
function SqlHighlight({ code, attrs }: { code: string; attrs: string[] }) {
  const set = new Set(attrs.filter(Boolean));
  return (
    <>
      {code.split(/(\s+|[(),;])/).map((tok, i) => {
        if (set.has(tok)) return <span key={i} className="sqlattr">{tok}</span>;
        return <span key={i}>{tok}</span>;
      })}
    </>
  );
}

export type QuerySpec = {
  sql: string;
  attrs: string[];
  description: string;
  agg: 'average' | 'median';
  onAggChange: (v: 'average' | 'median') => void;
};

/** `n` is the longest line of the two queries, so both are set in one size. */
function Panel({ index, q, n }: { index: 0 | 1; q: QuerySpec; n: number }) {
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const tip = useRef<HTMLDivElement | null>(null);

  // Only a hand moves it: when the page scrolls under a resting pointer, as after a run, the
  // browser reports a move of nothing, and the description must not cover the results.
  useEffect(() => {
    if (!cursor) return;
    const hide = () => setCursor(null);
    window.addEventListener('scroll', hide, { passive: true });
    return () => window.removeEventListener('scroll', hide);
  }, [cursor]);

  // Beside the pointer, and always whole inside the window.
  useLayoutEffect(() => {
    const el = tip.current;
    if (!el || !cursor) return;
    const vw = document.documentElement.clientWidth;
    const x = Math.max(8, Math.min(cursor.x + 14, vw - el.offsetWidth - 8));
    const below = cursor.y + 14;
    const y = below + el.offsetHeight + 8 <= window.innerHeight ? below : Math.max(8, cursor.y - 14 - el.offsetHeight);
    el.style.transform = `translate(${x}px, ${y}px)`;
  }, [cursor]);

  return (
    <div className={`q q${index + 1}`}>
      <div className="qhead">
        <h3>Query for Criteria set {index + 1}</h3>
        <div className="agg" role="group" aria-label={`Aggregate function for query ${index + 1}`}>
          {(['average', 'median'] as const).map((o) => (
            <button key={o} type="button" aria-pressed={q.agg === o} onClick={() => q.onAggChange(o)}>
              {o === 'average' ? 'Avg' : 'Median'}
            </button>
          ))}
        </div>
      </div>
      {q.sql ? (
        <pre
          style={{ ['--n' as string]: String(n) }}
          onMouseMove={(e) => (e.movementX || e.movementY) && setCursor({ x: e.clientX, y: e.clientY })}
          onMouseLeave={() => setCursor(null)}
        >
          <SqlHighlight code={q.sql} attrs={q.attrs} />
        </pre>
      ) : (
        <p>Add a criterion to this set to generate a query.</p>
      )}
      {cursor && q.description && (
        <div className="qdesc" ref={tip} aria-hidden="true">
          <b>What this query does</b>
          {q.description}
        </div>
      )}
    </div>
  );
}

export default function QueryPanels({ queries }: { queries: [QuerySpec, QuerySpec] }) {
  const n = Math.max(...queries.flatMap((q) => q.sql.split('\n').map((l) => l.length)));
  return (
    <div className="queries">
      <Panel index={0} q={queries[0]} n={n} />
      <Panel index={1} q={queries[1]} n={n} />
    </div>
  );
}
