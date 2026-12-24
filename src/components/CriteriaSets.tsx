/**
 * CriteriaSets.tsx - Step 2: the two fairness criteria sets, edited in place
 *
 * The pair is the comparison the whole sheet is about, so they sit side by side as two flat
 * fields, blue for set 1 and red for set 2 -- the same two colours that then code the balance
 * weights, the chart bands, the readout rules and the query panels.
 *
 * Each field keeps one height whatever the number of criteria: the list has a fixed height and
 * scrolls inside it, so adding a criterion never shunts the page down. Opening one editor grows
 * both fields together, and the other set's list fills the extra room.
 */

import { useLayoutEffect, useRef } from 'react';
import type { CriteriaTriple } from '../lib/types';
import { critText } from '../lib/queries';

function SetField({
  index,
  criteria,
  setCriteria,
  columns,
  editing,
  setEditing,
  draft,
  setDraft,
}: {
  index: 0 | 1;
  criteria: CriteriaTriple[];
  setCriteria: (v: CriteriaTriple[]) => void;
  columns: string[];
  editing: boolean;
  setEditing: (v: boolean) => void;
  draft: CriteriaTriple;
  setDraft: (v: CriteriaTriple) => void;
}) {
  const n = index + 1;
  const listRef = useRef<HTMLElement | null>(null);
  const toEndRef = useRef(false);
  const aRef = useRef<HTMLSelectElement | null>(null);
  const bRef = useRef<HTMLSelectElement | null>(null);
  const openRef = useRef<HTMLButtonElement | null>(null);
  // Where to put the caret after the next render: into the editor when it opens, back onto
  // the button that closed it otherwise, so the keyboard never lands back at the top of the
  // page mid-task.
  const focusNext = useRef<'edit' | 'open' | null>(null);

  // After adding, the new criterion is the one to look at, so the list scrolls to it.
  useLayoutEffect(() => {
    if (toEndRef.current && listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
      toEndRef.current = false;
    }
    if (focusNext.current === 'edit') aRef.current?.focus({ preventScroll: true });
    if (focusNext.current === 'open') openRef.current?.focus({ preventScroll: true });
    focusNext.current = null;
  });

  const add = () => {
    const missing = [aRef.current, bRef.current].filter((s) => s && !s.value) as HTMLSelectElement[];
    [aRef.current, bRef.current].forEach((s) => s?.removeAttribute('aria-invalid'));
    if (missing.length) {
      missing.forEach((s) => s.setAttribute('aria-invalid', 'true'));
      missing[0].focus();
      return;
    }
    toEndRef.current = true;
    focusNext.current = 'edit';
    setCriteria([...criteria, { a: draft.a, b: draft.b, c: draft.c || undefined }]);
    setDraft({ a: '', b: '', c: '' });
  };

  const opts = columns.map((c) => (
    <option key={c} value={c}>
      {c}
    </option>
  ));

  return (
    <div className={`cell set s${n}${editing ? ' open' : ''}`} data-i={index}>
      <h2>Fairness criteria set {n}</h2>

      {criteria.length ? (
        <ul className="crit" aria-label={`Criteria in fairness criteria set ${n}`} ref={listRef as never}>
          {criteria.map((t, j) => (
            <li key={j}>
              <span>{critText(t)}</span>
              <button
                className="x"
                type="button"
                aria-label={`Remove criterion ${j + 1} from fairness criteria set ${n}`}
                onClick={() => setCriteria(criteria.filter((_, i) => i !== j))}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <div className="crit none" ref={listRef as never}>
          <p>No criteria yet</p>
        </div>
      )}

      {editing ? (
        <div className="ed">
          <div className="line">
            <select
              aria-label="Column 1"
              ref={aRef}
              value={draft.a}
              onChange={(e) => setDraft({ ...draft, a: e.target.value })}
            >
              <option value="" disabled>
                Column 1
              </option>
              {opts}
            </select>{' '}
            independent of{' '}
            <select
              aria-label="Column 2"
              ref={bRef}
              value={draft.b}
              onChange={(e) => setDraft({ ...draft, b: e.target.value })}
            >
              <option value="" disabled>
                Column 2
              </option>
              {opts}
            </select>{' '}
            <span className="unit">
              given{' '}
              <select
                aria-label="Column 3, optional"
                value={draft.c ?? ''}
                onChange={(e) => setDraft({ ...draft, c: e.target.value })}
              >
                <option value="">(optional)</option>
                {opts}
              </select>
            </span>
            <span className="acts">
              <button className="btn" type="button" onClick={add}>
                Add
              </button>
              <button
                className="btn"
                type="button"
                onClick={() => {
                  focusNext.current = 'open';
                  setEditing(false);
                }}
              >
                Close
              </button>
            </span>
          </div>
        </div>
      ) : (
        <div className="tailrow">
          <button
            className="btn"
            type="button"
            ref={openRef}
            disabled={!columns.length}
            onClick={() => {
              focusNext.current = 'edit';
              setEditing(true);
            }}
          >
            Add criterion
          </button>
          {criteria.length > 0 && (
            <span className="count">
              {criteria.length} criteri{criteria.length === 1 ? 'on' : 'a'}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

export default function CriteriaSets({
  columns,
  criteria1,
  setCriteria1,
  criteria2,
  setCriteria2,
  editing,
  setEditing,
  drafts,
  setDrafts,
}: {
  columns: string[];
  criteria1: CriteriaTriple[];
  setCriteria1: (v: CriteriaTriple[]) => void;
  criteria2: CriteriaTriple[];
  setCriteria2: (v: CriteriaTriple[]) => void;
  editing: [boolean, boolean];
  setEditing: (v: [boolean, boolean]) => void;
  drafts: [CriteriaTriple, CriteriaTriple];
  setDrafts: (v: [CriteriaTriple, CriteriaTriple]) => void;
}) {
  return (
    <section
      className={editing[0] || editing[1] ? 'grid sets editing' : 'grid sets'}
      aria-label="The two fairness criteria sets"
    >
      <SetField
        index={0}
        criteria={criteria1}
        setCriteria={setCriteria1}
        columns={columns}
        editing={editing[0]}
        setEditing={(v) => setEditing([v, editing[1]])}
        draft={drafts[0]}
        setDraft={(d) => setDrafts([d, drafts[1]])}
      />
      <SetField
        index={1}
        criteria={criteria2}
        setCriteria={setCriteria2}
        columns={columns}
        editing={editing[1]}
        setEditing={(v) => setEditing([editing[0], v])}
        draft={drafts[1]}
        setDraft={(d) => setDrafts([drafts[0], d])}
      />
    </section>
  );
}
