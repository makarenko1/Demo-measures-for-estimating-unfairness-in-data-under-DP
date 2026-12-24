/**
 * ExplanationDialog.tsx - The groups DPXPlain released
 *
 * What is being explained is the tilt of one measure, so the title names the measure and the way
 * it tips, and the answer is the same scale with the most influential groups as its weights (see
 * InfluenceScale). The dialog is as small as it can be read at: it goes into the paper as a figure.
 *
 * The released interval is a gamma-confidence interval, so the point shown is its midpoint and
 * the "±" is its half-width: a confidence margin, not a standard deviation.
 *
 * Scoring the groups costs one re-evaluation of the measure per candidate, which is a long time
 * for Repair-MaxSAT. The progress bar and the estimate exist for that case; closing the dialog
 * aborts the run.
 */

import { useEffect, useRef, useState } from 'react';
import Help from './Help';
import InfluenceScale, { type Weight } from './InfluenceScale';
import type { DpExplanation } from '../lib/types';

type Share = { v: number; margin: number };

/** The share of the gap a row carries, as a midpoint and a half-width. */
function share(row: Record<string, unknown>): Share | null {
  const ci = (row.shareCI ?? row.relInfluenceCI ?? row.influenceCI) as [number, number] | null | undefined;
  if (!ci || !Number.isFinite(ci[0]) || !Number.isFinite(ci[1])) return null;
  return { v: (ci[0] + ci[1]) / 2, margin: Math.abs(ci[1] - ci[0]) / 2 };
}

export default function ExplanationDialog({
  open,
  admin,
  title,
  values,
  request,
  onClose,
}: {
  open: boolean;
  admin: boolean;
  /** The measure being explained, and its two scores: the title names both. */
  title: string;
  values: [number, number] | null;
  /** Runs /api/explain. Reports scoring progress and honours the abort signal. */
  request: (onProgress: (done: number, total: number) => void, signal: AbortSignal) => Promise<DpExplanation>;
  onClose: () => void;
}) {
  const ref = useRef<HTMLDialogElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inFlight = useRef(false);
  const startedAt = useRef(0);

  const [res, setRes] = useState<DpExplanation | null>(null);
  const [err, setErr] = useState('');
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [loading, setLoading] = useState(false);

  // Open and close the native dialog in step with the prop, so Esc and the backdrop close it
  // through the same path as the Close button.
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  useEffect(() => {
    if (!open || inFlight.current) return;
    inFlight.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    startedAt.current = Date.now();
    setRes(null);
    setErr('');
    setProgress(null);
    setLoading(true);
    request((done, total) => setProgress({ done, total }), controller.signal)
      .then((r) => setRes(r))
      .catch((e: unknown) => {
        const err = e as { name?: string; message?: string };
        if (controller.signal.aborted || err?.name === 'AbortError') setErr('Explanation cancelled.');
        else setErr(err?.message?.trim() || 'Sorry — could not generate an explanation right now.');
      })
      .finally(() => {
        setLoading(false);
        setProgress(null);
        abortRef.current = null;
        inFlight.current = false;
      });
  }, [open, request]);

  const close = () => {
    abortRef.current?.abort();
    onClose();
  };

  // Extrapolated from the run's own throughput rather than a per-measure constant, so the
  // slowest measure is the one it helps most.
  const eta = (() => {
    if (!progress || progress.done < 2 || !startedAt.current) return '';
    const elapsed = (Date.now() - startedAt.current) / 1000;
    const remaining = (elapsed / progress.done) * (progress.total - progress.done);
    if (!Number.isFinite(remaining) || remaining < 2) return '';
    if (remaining < 90) return `about ${Math.ceil(remaining)}s left`;
    if (remaining < 5400) return `about ${Math.ceil(remaining / 60)} min left`;
    return `about ${(remaining / 3600).toFixed(1)} h left`;
  })();

  const weights = (res?.rows ?? []).flatMap((r): Weight[] => {
    const row = r as unknown as Record<string, unknown>;
    const s = share(row);
    const t = row.trueShare ?? row.trueRelInfluence;
    if (!s) return [];
    return [{ label: r.label || r.predicate, aliases: r.aliases ?? [], ...s, tru: admin && typeof t === 'number' ? t : null }];
  });
  const hi: 1 | 2 = res?.higherLabel?.trim().endsWith('2') ? 2 : 1;
  const gamma = res?.gamma ?? 0.95;

  const about = (
    <Help about="influence">
      How much of the difference between the two sets disappears without the group&rsquo;s rows: 1 is
      all of it, and below 0 the group tips the scale the other way. The area of a weight is its
      influence. The ± is its confidence interval (CI); when that includes 0, the influence may be only noise.
    </Help>
  );

  return (
    <dialog
      className="xd"
      ref={ref}
      aria-labelledby="xtitle"
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div className="xhead">
        <h3 id="xtitle">
          What tips {title}{' '}
          <span>toward set {values && values[1] > values[0] ? 2 : 1}</span>
        </h3>
        <button className="xx" type="button" aria-label="Close" onClick={close}>
          ×
        </button>
      </div>

      <div className="xbody">
        {loading && (
          <div className="xnote">
            <p>
              {progress
                ? `Scoring explanation predicates… ${progress.done} of ${progress.total}${eta ? ` — ${eta}` : ''}`
                : 'Preparing to score the candidate predicates…'}
            </p>
            <div className="bar">
              <i style={{ transform: `scaleX(${progress && progress.total ? progress.done / progress.total : 0})` }} />
            </div>
            <p>
              Each candidate costs one re-evaluation of the measure on the data without that
              group. Closing this dialog cancels the run.
            </p>
          </div>
        )}

        {!loading && err && (
          <div className="xnote">
            <p>{err}</p>
          </div>
        )}

        {!loading && !err && res && weights.length === 0 && (
          <div className="xnote">
            <p>No group was released for this result.</p>
            {res.note && <p>{res.note}</p>}
          </div>
        )}

        {!loading && !err && weights.length > 0 && (
          <>
            <InfluenceScale weights={weights} hi={hi} />
            <ul className="xkey">
              <li>
                <i className="nkey" />
                Noisy influence {about} ± {Math.round(100 * gamma)}% CI
              </li>
            </ul>
          </>
        )}
      </div>
    </dialog>
  );
}
