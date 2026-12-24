/**
 * App.tsx - The sheet
 *
 * One ruled page, read top to bottom, with the five steps marked on its left edge:
 *
 *   1  the dataset            the title rule, and the file being measured
 *   2  the criteria sets      the two coloured fields
 *   3  the configuration      the budget, k and admin mode
 *   4  the measure            the picker
 *   5  the downstream task    the picker
 *
 * and under them one result row: the measure, the task, and a single scale that weighs either.
 *
 * This component holds every piece of state the sheet needs and does all four calls to the
 * backend; the sections below it are drawing only. The one thing worth saying twice: a result
 * on screen belongs to the run that produced it, never to whatever the pickers say now. Picking
 * a different measure changes what the next run will do and leaves the result alone, and each
 * `Weighing` carries its own key, budget and criteria -- otherwise asking for an explanation
 * after switching the picker could start a MaxSAT solve that takes hours.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import DatasetRow from './components/DatasetRow';
import CriteriaSets from './components/CriteriaSets';
import ConfigRow, { EPS_MAX, EPS_MIN } from './components/ConfigRow';
import Picker from './components/Picker';
import ErrorBudgetChart from './components/ErrorBudgetChart';
import QueryPanels from './components/QueryPanels';
import ResultStage, { optionOf, pairOf, type Kind } from './components/ResultStage';
import { ModelDetail, QueryDetail, TaskRunning } from './components/TaskResult';
import ExplanationDialog from './components/ExplanationDialog';
import StepMarks from './components/StepMarks';
import ErrorModal from './components/ErrorModal';
import { apiExplainStreaming, apiQuery, apiRunStreaming } from './api';
import { parseCsv } from './lib/csv';
import { MEASURE_OPTIONS, TASK_OPTIONS, makeMeasureTitle, taskOption } from './lib/options';
import { buildAggregateQuery, buildQueryDescription } from './lib/queries';
import type {
  AggQueryResult,
  AppConfigState,
  CriteriaTriple,
  MeasureConfigState,
  MeasureKey,
  UploadedDataset,
  VerifyKey,
  Weighing,
  WeighingKey,
} from './lib/types';
import type { Results } from './types';

/** Validates the privacy budget. Positive and finite, or the run does not start. */
function validateEpsilon(label: string, raw: string): number {
  if (raw.trim().length === 0) throw new Error(`${label}: ε is required (must be a positive number).`);
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) throw new Error(`${label}: ε must be a positive number.`);
  return n;
}

const EMPTY_DRAFT: CriteriaTriple = { a: '', b: '', c: '' };

export default function App() {
  const sheetRef = useRef<HTMLElement | null>(null);

  // ---- dataset ----
  const [dataset, setDataset] = useState<UploadedDataset | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);

  // ---- the two fairness criteria sets ----
  const [criteria1, setCriteria1] = useState<CriteriaTriple[]>([]);
  const [criteria2, setCriteria2] = useState<CriteriaTriple[]>([]);
  const [editing, setEditing] = useState<[boolean, boolean]>([false, false]);
  const [drafts, setDrafts] = useState<[CriteriaTriple, CriteriaTriple]>([EMPTY_DRAFT, EMPTY_DRAFT]);

  // ---- configuration ----
  // Admin mode shows the true, noise-free value beside each released one.
  const [admin, setAdmin] = useState(true);
  const [config, setConfig] = useState<AppConfigState>({ epsilon: '1', iterations: '5' });
  const [measures, setMeasures] = useState<MeasureConfigState>({ selected: 'mi_proxy_tvd', tupleK: 200 });
  const [task, setTask] = useState<VerifyKey>('random_forest');

  // ---- results ----
  // One measure and one task at most, and which of the two is on the scale.
  const [results, setResults] = useState<Record<Kind, Weighing | null>>({ measure: null, task: null });
  const [picked, setPicked] = useState<Kind>('measure');
  const [queryResults, setQueryResults] = useState<{ q1: AggQueryResult | null; q2: AggQueryResult | null } | null>(null);
  /** What is running now, and what of that has not returned anything yet. */
  const [running, setRunning] = useState<{ measure: MeasureKey | null; task: VerifyKey | null }>({ measure: null, task: null });
  const [waiting, setWaiting] = useState<Record<Kind, WeighingKey | null>>({ measure: null, task: null });
  // How far a running measure is, 0 to 1; null where the measure does not say.
  const [done, setDone] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [needMeasure, setNeedMeasure] = useState('');
  const [needTask, setNeedTask] = useState('');
  const [explainOpen, setExplainOpen] = useState(false);

  const measureAbort = useRef<AbortController | null>(null);
  const taskAbort = useRef<AbortController | null>(null);

  // ---- aggregate queries ----
  const [aggFn1, setAggFn1] = useState<'average' | 'median'>('average');
  const [aggFn2, setAggFn2] = useState<'average' | 'median'>('average');

  const columns = dataset?.columns ?? [];

  const tableName = useMemo(() => {
    const base = (dataset?.file.name ?? '').replace(/\.[^./\\]+$/, '').trim();
    return base || 'dataset';
  }, [dataset]);

  // Only the first criterion of each set is used, per the paper's setup.
  const sql1 = useMemo(() => buildAggregateQuery(criteria1[0], aggFn1, tableName), [criteria1, aggFn1, tableName]);
  const sql2 = useMemo(() => buildAggregateQuery(criteria2[0], aggFn2, tableName), [criteria2, aggFn2, tableName]);
  const attrs1 = useMemo(() => [criteria1[0]?.a, criteria1[0]?.b, criteria1[0]?.c].filter(Boolean) as string[], [criteria1]);
  const attrs2 = useMemo(() => [criteria2[0]?.a, criteria2[0]?.b, criteria2[0]?.c].filter(Boolean) as string[], [criteria2]);
  const desc1 = useMemo(() => buildQueryDescription(criteria1[0], aggFn1), [criteria1, aggFn1]);
  const desc2 = useMemo(() => buildQueryDescription(criteria2[0], aggFn2), [criteria2, aggFn2]);

  // Clear stale query results, so the bars shown always match the query shown.
  useEffect(() => {
    setQueryResults(null);
    setResults((p) => (p.task?.key === 'queries' ? { ...p, task: null } : p));
  }, [aggFn1, aggFn2, criteria1, criteria2, dataset]);

  // ---- the two results ----
  const sig = useMemo(
    () => JSON.stringify([dataset?.file.name, dataset?.file.size, dataset?.file.lastModified, criteria1, criteria2]),
    [dataset, criteria1, criteria2]
  );

  /** A result takes its row and goes on the scale. A row that measured something else leaves. */
  const record = useCallback((w: Weighing) => {
    setResults((p) => {
      const o: Kind = w.kind === 'measure' ? 'task' : 'measure';
      return { [w.kind]: w, [o]: p[o]?.sig === w.sig ? p[o] : null } as Record<Kind, Weighing | null>;
    });
    setWaiting((p) => ({ ...p, [w.kind]: null }));
  }, []);

  /** The row of the run that just started reads Running, and the result row comes into view. */
  const announce = useCallback((kind: Kind, key: WeighingKey) => {
    setWaiting((p) => ({ ...p, [kind]: key }));
    // The measure keeps the scale: a task is compared to it, as the dashed outline, until its row
    // is chosen. With no measure to compare to, the task goes on the scale itself.
    setPicked('measure');
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    requestAnimationFrame(() =>
      document.getElementById('stage')?.scrollIntoView({ block: 'nearest', behavior: still ? 'auto' : 'smooth' })
    );
  }, []);

  // ---- what is on screen ----
  // While a run has returned nothing, its row is empty: the old result is not the new one's.
  const seen: Record<Kind, Weighing | null> = {
    measure: waiting.measure ? null : results.measure,
    task: waiting.task ? null : results.task,
  };
  const other: Kind = picked === 'measure' ? 'task' : 'measure';
  const on: Kind | null = seen[picked] ? picked : seen[other] ? other : null;
  const measured = seen.measure;
  const tested = seen.task;

  // ---- what is missing before a run, in words ----
  const missing = useCallback(() => {
    if (!dataset) return 'Upload a CSV dataset first.';
    const empty = [criteria1, criteria2].map((c, i) => (c.length ? 0 : i + 1)).filter(Boolean);
    if (!empty.length) return '';
    return empty.length === 2
      ? 'Add a criterion to each fairness criteria set first.'
      : `Add a criterion to fairness criteria set ${empty[0]} first.`;
  }, [dataset, criteria1, criteria2]);

  useEffect(() => {
    if (!missing()) {
      setNeedMeasure('');
      setNeedTask('');
    }
  }, [missing]);

  // ---- dataset upload ----
  const onPickFile = async (file: File) => {
    setParseError(null);
    try {
      const parsed = await parseCsv(file);
      setDataset(parsed);
      // Results belong to the dataset they were computed on. Keeping them would leave the
      // previous file's balance and curve on screen under the new file's name.
      setResults({ measure: null, task: null });
      setQueryResults(null);
      setCriteria1([]);
      setCriteria2([]);
      setEditing([false, false]);
      setDrafts([EMPTY_DRAFT, EMPTY_DRAFT]);
    } catch (e: unknown) {
      setParseError((e as Error)?.message ?? 'Failed to parse CSV');
    }
  };

  // ---- step 4: run the measure ----
  const runMeasure = async () => {
    const why = missing();
    setNeedMeasure(why);
    if (why || !dataset) return;

    const key = measures.selected;
    let eps: number;
    try {
      eps = validateEpsilon(makeMeasureTitle(key), config.epsilon);
    } catch (e: unknown) {
      setError((e as Error).message);
      return;
    }
    if (key === 'tuple_contribution' && (!Number.isFinite(measures.tupleK) || measures.tupleK < 1)) {
      setError('k value must be at least 1.');
      return;
    }

    const iters = Math.floor(Number(config.iterations));
    const iterations = Number.isFinite(iters) && iters >= 1 ? iters : 5;

    setRunning((p) => ({ ...p, measure: key }));
    setDone(null);
    announce('measure', key);
    const controller = new AbortController();
    measureAbort.current = controller;
    try {
      const csv_text = await dataset.file.text();
      await apiRunStreaming(
        {
          csv_text,
          criteria1,
          criteria2,
          compare_to_truth: admin,
          models: [],
          measures: [{ key, epsilon: eps, tuple_k: key === 'tuple_contribution' ? measures.tupleK : undefined, iterations }],
          dataset_filename: dataset.file.name,
        },
        (raw: unknown) => {
          const partial = raw as Results & { error?: string };
          if (partial?.error) return;
          const m = partial.measures?.[0];
          if (!m?.main) return;
          // No score until the first noisy one is released; until then there is only progress.
          if (!Number(m.main.runs)) {
            setDone(m.progress?.total ? m.progress.done / m.progress.total : null);
            return;
          }
          record({
            key,
            kind: 'measure',
            data: m.main,
            eps: Number(m.epsilon) > 0 ? Number(m.epsilon) : eps,
            runs: Math.max(1, Number(m.main.runs ?? m.runs ?? 1) || 1),
            criteria: [criteria1, criteria2],
            sig,
          });
        },
        controller.signal
      );
    } catch (e: unknown) {
      const err = e as { name?: string; message?: string };
      if (!controller.signal.aborted && err?.name !== 'AbortError') setError(err?.message ?? 'Run failed');
    } finally {
      setRunning((p) => ({ ...p, measure: null }));
      setWaiting((p) => ({ ...p, measure: null }));
      measureAbort.current = null;
    }
  };

  const stopMeasure = () => {
    measureAbort.current?.abort();
    measureAbort.current = null;
    setRunning((p) => ({ ...p, measure: null }));
    setWaiting((p) => ({ ...p, measure: null }));
  };

  // ---- step 5: run the downstream task ----
  const runTask = async () => {
    const why = missing();
    setNeedTask(why);
    if (why || !dataset) return;

    let eps: number;
    try {
      eps = validateEpsilon(taskOption(task).label, config.epsilon);
    } catch (e: unknown) {
      setError((e as Error).message);
      return;
    }

    setRunning((p) => ({ ...p, task }));
    announce('task', task);
    const controller = new AbortController();
    taskAbort.current = controller;
    try {
      const csv_text = await dataset.file.text();
      if (task === 'queries') {
        if (!criteria1[0]?.a || !criteria1[0]?.b || !criteria2[0]?.a || !criteria2[0]?.b) {
          throw new Error('Each set needs a complete first criterion to build its query.');
        }
        const res = (await apiQuery(
          {
            csv_text,
            dataset_filename: dataset.file.name,
            compare_to_truth: admin,
            queries: [
              { criterion: criteria1[0], agg: aggFn1, epsilon: eps },
              { criterion: criteria2[0], agg: aggFn2, epsilon: eps },
            ],
          },
          controller.signal
        )) as { results?: AggQueryResult[] };
        const [q1 = null, q2 = null] = res.results ?? [];
        setQueryResults({ q1, q2 });
        // What the scale weighs is each query's gap: the largest group minus the smallest.
        const gap = (q: AggQueryResult | null, of: 'value' | 'trueValue') => {
          const xs = (q?.rows ?? []).map((r) => r[of]).filter((x): x is number => typeof x === 'number');
          return xs.length ? Math.max(...xs) - Math.min(...xs) : NaN;
        };
        const trues = [gap(q1, 'trueValue'), gap(q2, 'trueValue')];
        record({
          key: 'queries',
          kind: 'task',
          data: {
            categories: ['Criteria set 1', 'Criteria set 2'],
            values: [gap(q1, 'value'), gap(q2, 'value')],
            trueValues: trues.every(Number.isFinite) ? trues : undefined,
          },
          eps,
          runs: 1,
          criteria: [criteria1, criteria2],
          sig,
        });
      } else {
        const iters = Math.floor(Number(config.iterations));
        const iterations = Number.isFinite(iters) && iters >= 1 ? iters : 5;
        await apiRunStreaming(
          {
            csv_text,
            criteria1,
            criteria2,
            compare_to_truth: admin,
            models: [task],
            model_eps: { [task]: eps },
            model_iterations: { [task]: iterations },
            measures: [],
            dataset_filename: dataset.file.name,
          },
          (raw: unknown) => {
            const partial = raw as Results & { error?: string };
            if (partial?.error) return;
            const data = (partial.models?.[0] as { data?: Weighing['data'] } | undefined)?.data;
            if (data) record({ key: task, kind: 'task', data, eps, runs: iterations, criteria: [criteria1, criteria2], sig });
          },
          controller.signal
        );
      }
    } catch (e: unknown) {
      const err = e as { name?: string; message?: string };
      if (!controller.signal.aborted && err?.name !== 'AbortError') {
        setError(err?.message ?? 'Run failed');
      }
    } finally {
      setRunning((p) => ({ ...p, task: null }));
      setWaiting((p) => ({ ...p, task: null }));
      taskAbort.current = null;
    }
  };

  const stopTask = () => {
    taskAbort.current?.abort();
    taskAbort.current = null;
    setRunning((p) => ({ ...p, task: null }));
    setWaiting((p) => ({ ...p, task: null }));
  };

  /**
   * Runs adapted DPXPlain for the result on screen.
   *
   * Phase 2 reuses the released scores to say whether the gap survives the DP noise, then
   * Phase 3 spends the central budget to name the attribute values that drive it. Nothing about
   * an individual record leaves the machine: the only things released are the noisy influences,
   * the rank bounds, and intervals around them.
   */
  const requestExplanation = useCallback(
    async (onProgress: (done: number, total: number) => void, signal: AbortSignal) => {
      const shown = results.measure;
      const values = shown?.data.values ?? [];
      if (!shown || values.length < 2) throw new Error('Run the measure first — an explanation needs both released scores.');

      // The explanation spends the budget set in Configuration; the released scores it explains
      // still come from the run on screen.
      const cfgEps = Number(config.epsilon);
      const eps = Number.isFinite(cfgEps) && cfgEps > 0 ? cfgEps : shown.eps;
      if (!Number.isFinite(eps) || eps <= 0) {
        throw new Error('Set a positive privacy budget ε in Configuration before asking for an explanation.');
      }

      const key = shown.key;
      return (await apiExplainStreaming(
        {
          measure_key: key,
          criteria1: shown.criteria[0],
          criteria2: shown.criteria[1],
          values: [values[0] ?? 0, values[1] ?? 0],
          stds: shown.data.stdValues ?? null,
          epsilon: eps,
          k: 3,
          gamma: 0.95,
          tuple_k: key === 'tuple_contribution' ? measures.tupleK : undefined,
          compare_to_truth: admin,
          runs: shown.runs,
        },
        onProgress,
        signal
      )) as never;
    },
    [results.measure, config.epsilon, measures.tupleK, admin]
  );

  const setsDone = criteria1.length > 0 && criteria2.length > 0;
  const stepsDone: [boolean, boolean, boolean, boolean, boolean] = [
    !!dataset,
    setsDone,
    // The configuration has working defaults, so it counts as done once the sets are.
    setsDone && Number(config.epsilon) > 0 && measures.tupleK >= 1,
    !!measured,
    !!tested,
  ];

  return (
    <>
      <main className="sheet" ref={sheetRef}>
        <DatasetRow dataset={dataset} onPickFile={onPickFile} parseError={parseError} />

        <CriteriaSets
          columns={columns}
          criteria1={criteria1}
          setCriteria1={setCriteria1}
          criteria2={criteria2}
          setCriteria2={setCriteria2}
          editing={editing}
          setEditing={setEditing}
          drafts={drafts}
          setDrafts={setDrafts}
        />

        <ConfigRow
          epsilon={config.epsilon}
          setEpsilon={(v) => setConfig({ ...config, epsilon: v })}
          tupleK={measures.tupleK}
          setTupleK={(v) => setMeasures({ ...measures, tupleK: v })}
          admin={admin}
          setAdmin={setAdmin}
        />

        <section className="grid pick mpick" aria-label="Choose measure to estimate unfairness">
          <div className="cell head">
            <h2>Choose measure to estimate unfairness</h2>
          </div>
          <div className="cell body">
            <div className="row">
              <Picker
                options={MEASURE_OPTIONS}
                value={measures.selected}
                onChange={(k) => setMeasures({ ...measures, selected: k })}
                ariaLabel="Measure"
                name="m"
                cols={2}
              />
              <button
                className={running.measure ? 'btn running' : 'btn'}
                type="button"
                onClick={running.measure ? stopMeasure : runMeasure}
              >
                {running.measure && <Spinner />}
                {running.measure ? 'Stop measure' : 'Run measure'}
              </button>
            </div>
            <p className="need" role="status">
              {needMeasure}
            </p>
          </div>
        </section>

        <section className="grid pick" id="tpick" aria-label="Compare to downstream tasks’ unfairness">
          <div className="cell head">
            <h2>Compare to downstream tasks’ unfairness</h2>
          </div>
          <div className="cell body">
            <div className="row">
              <Picker
                options={TASK_OPTIONS}
                value={task}
                onChange={setTask}
                ariaLabel="Downstream task"
                name="t"
                cols={3}
              />
              <button
                className={running.task ? 'btn running' : 'btn'}
                type="button"
                onClick={running.task ? stopTask : runTask}
              >
                {running.task && <Spinner />}
                {running.task ? 'Stop task' : 'Run task'}
              </button>
            </div>
            <p className="need" role="status">
              {needTask}
            </p>
            {task === 'queries' && (
              <QueryPanels
                queries={[
                  { sql: sql1, attrs: attrs1, description: desc1, agg: aggFn1, onAggChange: setAggFn1 },
                  { sql: sql2, attrs: attrs2, description: desc2, agg: aggFn2, onAggChange: setAggFn2 },
                ]}
              />
            )}
          </div>
        </section>

        <ResultStage
          results={seen}
          on={on}
          onPick={setPicked}
          running={waiting}
          done={done}
          admin={admin}
          onExplain={() => setExplainOpen(true)}
          detail={
            // Both details stand under the scale, so running a task never hides the measure's error curve.
            <>
              {(measured || waiting.measure || !(tested || waiting.task)) && (
                <ErrorBudgetChart
                  name={measured ? optionOf(measured.key).short : waiting.measure ? optionOf(waiting.measure).short : null}
                  data={measured?.data ?? null}
                  running={!!waiting.measure}
                  admin={admin}
                  epsRun={measured?.eps ?? 1}
                  epsilon={Number(config.epsilon) || 1}
                  setEpsilon={(v) =>
                    setConfig({
                      ...config,
                      epsilon: String(parseFloat(Math.min(EPS_MAX, Math.max(EPS_MIN, v)).toPrecision(2))),
                    })
                  }
                />
              )}
              {waiting.task ? (
                <TaskRunning name={optionOf(waiting.task).short} />
              ) : tested?.key === 'queries' ? (
                queryResults && <QueryDetail results={queryResults} admin={admin} />
              ) : (
                tested && <ModelDetail name={optionOf(tested.key).short} data={tested.data} admin={admin} />
              )}
            </>
          }
        />

        <StepMarks sheetRef={sheetRef} done={stepsDone} />
      </main>

      <ExplanationDialog
        open={explainOpen}
        admin={admin}
        title={results.measure ? optionOf(results.measure.key).label : ''}
        values={pairOf(results.measure)}
        request={requestExplanation}
        onClose={() => setExplainOpen(false)}
      />

      <ErrorModal isOpen={error !== null} message={error ?? undefined} onClose={() => setError(null)} />
    </>
  );
}

/** The ring that turns while a run is in flight, inside the button that started it. */
function Spinner() {
  return (
    <svg className="spin" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeWidth="3" opacity="0.3" />
      <path d="M12 3a9 9 0 0 1 9 9" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}
