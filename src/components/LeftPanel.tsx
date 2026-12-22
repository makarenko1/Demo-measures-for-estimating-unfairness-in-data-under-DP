import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Plus, Upload, HelpCircle } from 'lucide-react';
import Tooltip from './Tooltip';
import InteractiveGraph, { BarGraphData, DpExplanation, NOISY_HATCH } from './InteractiveGraph';
import PrivacyAccuracyPanel, { measureColor } from './PrivacyAccuracyPanel';
import { apiQuery } from '../api';

export type UploadedDataset = {
  file: File;
  columns: string[];
  rowCount: number; // excludes header
  previewRows: string[][]; // up to 5 rows
};

export type CriteriaTriple = { a: string; b: string; c?: string };

export type MeasureKey = 'mi_proxy_tvd' | 'repair_maxsat' | 'tuple_contribution' | 'mutual_information_baseline';

/**
 * The one place the privacy budget and the repetition count are set.
 *
 * Every differentially private step in the app draws from these: the measures,
 * the models, the aggregate queries, and the DPXPlain explanations. Keeping a
 * single epsilon on screen is what makes the privacy-accuracy trade-off legible
 * -- with a budget per component, the curve shown beside a measure would be
 * anchored to a number the user had to go hunting for.
 */
export type AppConfigState = {
  epsilon: string; // validated positive
  iterations: string; // DP repetitions to average over (default 5)
};

export type MeasureConfigState = {
  selected: MeasureKey; // exactly one measure runs at a time
  tupleK: number;
};

export type ModelKey = 'random_forest' | 'neural_network';

export type ModelConfigState = {
  selected: ModelKey; // exactly one model runs at a time
};

function parseCsvLine(line: string): string[] {
  // Minimal CSV parser (handles quotes). Good enough for demo datasets.
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out.map((s) => s.trim());
}

async function readFileText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read file'));
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.readAsText(file);
  });
}

async function parseCsv(file: File): Promise<UploadedDataset> {
  const text = await readFileText(file);
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (!lines.length) return { file, columns: [], rowCount: 0, previewRows: [] };

  const columns = parseCsvLine(lines[0]);
  const rows = lines.slice(1).map(parseCsvLine);

  // Validate: reject NaNs / missing values and reject non-categorical string columns.
  // (Categorical strings are allowed; free-form strings are not.)
  const maxScan = Math.min(rows.length, 2000);
  const uniques: Array<Set<string>> = columns.map(() => new Set());
  const stringCounts: number[] = columns.map(() => 0);

  const uniqueThreshold = Math.min(50, Math.max(10, Math.floor(rows.length * 0.2)));

  for (let i = 0; i < maxScan; i++) {
    const r = rows[i] ?? [];
    for (let j = 0; j < columns.length; j++) {
      const raw = (r[j] ?? '').trim();

      // NaN / missing check
      if (raw.length === 0 || /^nan$/i.test(raw)) {
        throw new Error(`Invalid value detected: NaN/missing in column "${columns[j]}" (row ${i + 2}).`);
      }

      // string vs numeric check
      const num = Number(raw);
      const isNumeric = Number.isFinite(num) && raw !== '';
      if (!isNumeric) {
        stringCounts[j] += 1;
        if (uniques[j].size <= uniqueThreshold + 1) uniques[j].add(raw);
      }
    }
  }

  for (let j = 0; j < columns.length; j++) {
    if (stringCounts[j] === 0) continue; // numeric column
    // If there are too many unique string values, treat as free-form strings and reject.
    if (uniques[j].size > uniqueThreshold) {
      throw new Error(
        `String data detected in column "${columns[j]}" that does not look categorical (too many unique values). ` +
          `Please encode it as categorical or numeric before uploading.`
      );
    }
  }

  return { file, columns, rowCount: rows.length, previewRows: rows.slice(0, 5) };
}

function formatCriteriaList(items: CriteriaTriple[]): string {
  if (!items.length) return '';
  return items.map((t) => (t.c ? `"${t.a}" independent of "${t.b}", given "${t.c}"` : `"${t.a}" independent of "${t.b}"`)).join(' ; ');
}

/** The measures, with the text that used to live in each row's own tooltip. */
const MEASURE_OPTIONS: Array<{ key: MeasureKey; label: string; description: string }> = [
  {
    key: 'mutual_information_baseline',
    label: 'Mutual Information (baseline)',
    description:
      'Mutual information between the criteria attributes, reported with Laplace noise for ' +
      'differential privacy. In admin mode the non-private value is shown beside it as a reference.',
  },
  {
    key: 'mi_proxy_tvd',
    label: 'TVD-based Unfairness',
    description:
      'Estimates dependence between the protected attribute and the outcome through a proxy ' +
      'mutual information measure, in a TVD-based formulation.',
  },
  {
    key: 'repair_maxsat',
    label: 'Repair-based Unfairness',
    description:
      'Approximates unfairness by the cost of repairing the data, formulated as a MaxSAT ' +
      'optimisation. Much slower than the others: a MaxSAT solve per evaluation.',
  },
  {
    key: 'tuple_contribution',
    label: 'Contribution-based Unfairness',
    description:
      'Ranks tuples by their contribution to the unfairness and estimates the measure from the ' +
      'top-k most influential ones.',
  },
];

/** The models, likewise. */
const MODEL_OPTIONS: Array<{ key: ModelKey; label: string; description: string }> = [
  {
    key: 'random_forest',
    label: 'Random Forest Model',
    description:
      'A tree-based classifier that handles tabular features well. We train it and measure how ' +
      'much the predicted positive rate differs between protected groups. Larger gaps are ' +
      'stronger evidence of unfairness under the selected criteria.',
  },
  {
    key: 'neural_network',
    label: 'Neural Network Model',
    description:
      'A small feed-forward model trained with DP-SGD, which can capture non-linear relationships. ' +
      'Running it after the Random Forest shows whether the signal holds across model families.',
  },
];

/**
 * The measure / model picker.
 *
 * Four radio rows, each carrying its own help icon, spent a screenful on a
 * choice of one. A select states the same thing in one line, and the four
 * descriptions collapse into a single tooltip for the category -- which also
 * reads better, because the options are only really meaningful next to each
 * other.
 */
/** Everything the estimates can be checked against: the two models, and the
 *  aggregate queries that were a tab of their own until they became a third
 *  way of verifying the same thing. */
type VerifyKey = ModelKey | 'queries';
const VERIFY_OPTIONS: Array<{ key: VerifyKey; label: string; description: string }> = [
  ...MODEL_OPTIONS,
  {
    key: 'queries',
    label: 'Aggregate Queries',
    description:
      'Aggregate queries derived from the first criterion of each set, run under the same ' +
      'privacy budget. Execute them to see how the released answers differ between the two sets.',
  },
];

/**
 * The measure / model picker, as a segmented control.
 *
 * A column of radio rows spent five lines and most of the panel's width on a
 * choice of one, and the width went to whitespace. A segment row uses the same
 * width to show every option at once, on one line, in the pattern the Aggregate
 * Queries tab already uses for Average/Median.
 *
 * Segments carry the short name; the full name and the explanation live in the
 * one help icon beside the control, which shows whichever option is selected --
 * so the explanations stay separate, one per option.
 */
function SelectorSegments<T extends string>({
  value,
  onChange,
  options,
  isLight,
  ariaLabel,
  colClass = 'auto-cols-fr',
  evenly = false,
  accent = 'violet',
}: {
  value: T;
  onChange: (v: T) => void;
  options: Array<{ key: T; label: string; description: string }>;
  isLight: boolean;
  ariaLabel: string;
  /** Grid auto-column class. Capping the column makes a long label wrap instead
   *  of setting the whole group's width; pass a literal Tailwind class so the
   *  JIT can see it. Ignored when `evenly` is set. */
  colClass?: string;
  /** Let each button take its own width and spread them across the row, rather
   *  than forcing one width on all of them. Buttons still share a height,
   *  because the row stretches them. */
  evenly?: boolean;
  /** Light theme only: the tint of the selected option, matched to the colour of
   *  the Run button it feeds (violet for measures, emerald for verification). */
  accent?: 'violet' | 'emerald';
}) {
  // Separate outlined buttons on the card's own background, rather than tiles in
  // a shared trough: the gaps between them are the card showing through. The
  // selected one fills with the same grey the selected tab uses. The two still
  // read apart because the shapes differ -- the tabs are one continuous bar with
  // an underline, these are discrete boxes with space between them.
  // Both themes: options with a hairline border, and the selected one tinted in
  // the accent colour rather than filled grey, so the choice reads at a glance.
  // The accent matches the Run button the picker feeds.
  const active = isLight
    ? accent === 'emerald'
      ? 'bg-emerald-50 border-emerald-500 text-emerald-800 ring-1 ring-emerald-500/40 shadow-sm'
      : 'bg-violet-50 border-violet-500 text-violet-800 ring-1 ring-violet-500/40 shadow-sm'
    : accent === 'emerald'
      ? 'bg-emerald-400/15 border-emerald-400 text-emerald-100 ring-1 ring-emerald-400/40'
      : 'bg-violet-400/15 border-violet-400 text-violet-100 ring-1 ring-violet-400/40';
  const idle = isLight
    ? 'bg-white border-slate-200 text-slate-600 shadow-sm hover:border-slate-300 hover:text-slate-900'
    : 'bg-white/[0.03] border-white/15 text-white/70 hover:border-white/30 hover:text-white';
  return (
    <div className="mt-4 flex justify-center">
      <div
        role="group"
        aria-label={ariaLabel}
        className={
          evenly
            ? 'flex w-full flex-wrap items-stretch justify-evenly gap-3'
            : 'inline-grid grid-flow-col max-w-full gap-3 ' + colClass
        }
      >
      {options.map((o) => (
        <button
          key={o.key}
          type="button"
          aria-pressed={value === o.key}
          onClick={() => onChange(o.key)}
          className={
            'min-w-0 min-h-[78px] px-4 py-2 text-2xl font-semibold leading-tight rounded-2xl ' +
            'border flex items-center justify-center transition-colors ' +
            (value === o.key ? active : idle)
          }
        >
          <span className="flex items-center justify-center gap-4">
            <span className="min-w-0 text-center">{o.label}</span>
            {/* Its own icon with its own text, so the explanation for an option
                you have not picked is still one hover away. */}
            <Tooltip label={o.description}>
              <HelpCircle className="w-6 h-6 shrink-0 opacity-60 hover:opacity-100" />
            </Tooltip>
          </span>
        </button>
      ))}
      </div>
    </div>
  );
}

/**
 * The centralized configuration panel: one privacy budget, plus k for the
 * Contribution-based measure.
 *
 * Everything differentially private in the app spends from the epsilon set
 * here -- the selected measure, the selected model, the aggregate queries, and
 * the DPXPlain explanation. The repetition count is not a control: it only
 * repeats each computation so the spread of the noise can be shown, and every
 * repetition spends epsilon again, so exposing it would let the real privacy
 * cost change without the user seeing it. It stays at its default (5).
 *
 * k is always shown, so the full set of parameters is visible up front, and is
 * labelled with the one measure that uses it.
 */
function ConfigPanel({
  config,
  setConfig,
  tupleK,
  onTupleKChange,
}: {
  config: AppConfigState;
  setConfig: (v: AppConfigState) => void;
  tupleK: number;
  onTupleKChange: (v: number) => void;
}) {
  const inputCls =
    'cfg-input w-44 px-3 py-2 rounded-xl bg-slate-900/40 border border-white/10 text-white ' +
    'placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-aurora-500/60 text-xl';

  return (
    <div className="mt-4 rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3 space-y-2">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="text-2xl font-semibold text-white/65">Privacy budget ε</span>
          <Tooltip
            label={
              'Privacy budget (ε) is the parameter in differential privacy that controls the ' +
              'trade-off between privacy and accuracy. Smaller ε means stronger privacy and a ' +
              'noisier result; larger ε means a more accurate result and weaker privacy. ' +
              'Every private step in the app — the measure, the model, the aggregate queries ' +
              'and the explanation — spends this budget. Each result is computed five times to ' +
              'show the spread of the noise, and the budget is applied to each run.'
            }
          >
            <HelpCircle className="w-6 h-6 text-white/50 hover:text-white" />
          </Tooltip>
        </div>
        <input
          type="number"
          min={0}
          step={0.1}
          placeholder="e.g., 1.0"
          value={config.epsilon}
          onChange={(e) => setConfig({ ...config, epsilon: e.target.value })}
          className={inputCls}
        />
      </div>

      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className="text-2xl font-semibold text-white/65">k (for Contribution-based measure)</span>
          <Tooltip label="Used only by the Contribution-based measure: k is the number of top-contributing tuples it includes (higher k uses more tuples, typically reducing variance but increasing computation).">
            <HelpCircle className="w-6 h-6 text-white/50 hover:text-white" />
          </Tooltip>
        </div>
        <input
          type="number"
          min={1}
          value={tupleK}
          onChange={(e) => onTupleKChange(parseInt(e.target.value) || 1)}
          className={inputCls}
        />
      </div>
    </div>
  );
}

const selectClass =
  'criteria-select w-40 px-2 py-1 rounded-lg bg-slate-900/70 text-white border border-white/20 text-base ' +
  'focus:outline-none focus:ring-2 focus:ring-fuchsia-500/70';


function criteriaSetToText(criteria: CriteriaTriple[]): string {
  if (!criteria || criteria.length === 0) return "No criteria defined.";
  const lines = criteria.map((t) => {
    const a = (t.a || "").trim();
    const b = (t.b || "").trim();
    const c = (t.c || "").trim();
    if (a && b && c) return `${a} independent of ${b}, given ${c}`;
    if (a && b) return `${a} independent of ${b}`;
    return "(incomplete criterion)";
  });
  return lines.join("; ");
}

// Canonical display order for measure cards: Mutual Information, TVD, Repair, Contribution.
const MEASURE_ORDER: MeasureKey[] = [
  'mutual_information_baseline',
  'mi_proxy_tvd',
  'repair_maxsat',
  'tuple_contribution',
];
function measureOrderIndex(key: MeasureKey): number {
  const i = MEASURE_ORDER.indexOf(key);
  return i === -1 ? MEASURE_ORDER.length : i;
}

/**
 * Builds an aggregate SQL query for a fairness criterion "a independent of b, given c".
 *  - a (first attribute)  → the protected attribute; the query groups its results BY this
 *  - b (second attribute) → the score column being aggregated (e.g. decile_score)
 *  - c → the admissible/given attribute conditioned on (inner grouping); optional
 * Results are reported by protected group (and, when present, averaged over the admissible group).
 * The aggregate function (AVG / MEDIAN) is chosen per query and adjusts dynamically.
 */
function buildAggregateQuery(
  criterion: CriteriaTriple | undefined,
  agg: 'average' | 'median',
  table: string
): string {
  const prot = (criterion?.a || '').trim();    // protected -> results grouped BY this
  const score = (criterion?.b || '').trim();   // aggregated score
  const adm = (criterion?.c || '').trim();     // admissible/given -> inner conditioning
  if (!prot || !score) {
    return ''; // no criterion yet — QueryWindow renders a plain-text placeholder
  }
  const fn = agg === 'average' ? 'AVG' : 'MEDIAN';
  const alias = `${agg === 'average' ? 'avg' : 'med'}_${score}`;
  if (adm) {
    return (
      `SELECT ${prot}, ${fn}(${alias}) AS ${alias}\n` +
      `FROM (SELECT ${prot}, ${adm}, ${fn}(${score}) AS ${alias}\n` +
      `      FROM ${table} GROUP BY ${prot}, ${adm}) t\n` +
      `GROUP BY ${prot};`
    );
  }
  return (
    `SELECT ${prot}, ${fn}(${score}) AS ${alias}\n` +
    `FROM ${table}\n` +
    `GROUP BY ${prot};`
  );
}

/**
 * Plain-language description of what an aggregate query does (shown on hover over the SQL).
 * Mirrors buildAggregateQuery: aggregate the second attribute, grouped by the first, given c.
 */
function buildQueryDescription(
  criterion: CriteriaTriple | undefined,
  agg: 'average' | 'median'
): string {
  const prot = (criterion?.a || '').trim();
  const score = (criterion?.b || '').trim();
  const adm = (criterion?.c || '').trim();
  if (!prot || !score) return '';
  const word = agg === 'average' ? 'average' : 'median';
  if (adm) {
    return (
      `For each combination of "${prot}" and "${adm}", the query computes the ${word} of "${score}". ` +
      `It then takes the ${word} of those values across "${adm}" within each "${prot}" group, giving one ` +
      `${word} "${score}" per protected group "${prot}" — i.e. how "${score}" varies with "${prot}", ` +
      `conditioned on the admissible attribute "${adm}".`
    );
  }
  return (
    `For each value of the protected attribute "${prot}", the query computes the ${word} of "${score}" — ` +
    `one ${word} "${score}" per "${prot}" group.`
  );
}

// Result of one aggregate query (computed by the Python backend, /api/query).
// value = running mean of the private (Laplace-noised) results across iterations;
// trueValue = non-private result (admin mode only); std = std across iterations (final message only).
type AggQueryResult = {
  groupLabel: string; // the "given" column name, or '' when there is none
  valueLabel: string; // aggregated column alias
  rows: Array<{ group: string; value: number; trueValue: number | null }>;
};

export default function LeftPanel({
  dataset,
  setDataset,
  criteria1,
  setCriteria1,
  criteria2,
  setCriteria2,
  config,
  setConfig,
  measures,
  setMeasures,
  compareToTruth,
  setCompareToTruth,
  models,
  setModels,
  onClearResults,
  onRunMeasures,
  onStopMeasures,
  onRunModels,
  onStopModels,
  canRunMeasures,
  canRunModels,
  runningMeasures,
  runningModels,
  results,
  onRequestExplanation,
}: {
  dataset: UploadedDataset | null;
  setDataset: (d: UploadedDataset | null) => void;
  criteria1: CriteriaTriple[];
  setCriteria1: (v: CriteriaTriple[]) => void;
  criteria2: CriteriaTriple[];
  setCriteria2: (v: CriteriaTriple[]) => void;
  config: AppConfigState;
  setConfig: (v: AppConfigState) => void;
  measures: MeasureConfigState;
  setMeasures: (v: MeasureConfigState) => void;
  compareToTruth: boolean;
  setCompareToTruth: (v: boolean) => void;
  models: ModelConfigState;
  setModels: (v: ModelConfigState) => void;
  onClearResults: () => void;
  onRunMeasures: () => void;
  onStopMeasures: () => void;
  onRunModels: () => void;
  onStopModels: () => void;
  canRunMeasures: boolean;
  canRunModels: boolean;
  runningMeasures: boolean;
  runningModels: boolean;
  results: { measures: any[]; models?: any[] } | null;
  onRequestExplanation: (
    graphData: BarGraphData,
    title: string,
    barIndex: number,
    onProgress?: (done: number, total: number) => void,
    signal?: AbortSignal
  ) => Promise<DpExplanation>;
}) {
  const previewRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    // Always show the preview from the top when dataset changes
    if (previewRef.current) previewRef.current.scrollTop = 0;
  }, [dataset]);

  
  const criteriaPopovers = useMemo(() => {
    return {
      "Criteria set 1": criteriaSetToText(criteria1),
      "Criteria set 2": criteriaSetToText(criteria2),
    };
  }, [criteria1, criteria2]);

const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [parseError, setParseError] = useState<string | null>(null);

  // Track theme so native <select>/<option> styling can follow light/dark mode.
  const [isLight, setIsLight] = useState(false);
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const update = () => setIsLight(document.body.classList.contains('theme-light'));
    update();
    const obs = new MutationObserver(update);
    obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
    return () => obs.disconnect();
  }, []);

  const optionStyle: React.CSSProperties = useMemo(
    () => ({
      backgroundColor: isLight ? '#ffffff' : '#0f172a',
      color: isLight ? '#0f172a' : '#ffffff',
    }),
    [isLight]
  );

  const [openC1, setOpenC1] = useState(false);
  const [openC2, setOpenC2] = useState(false);

  const [modelsTab, setModelsTab] = useState<'ml_models' | 'aggregate_queries'>('ml_models');
  const tabBarRef = useRef<HTMLDivElement | null>(null);
  const pendingTabTopRef = useRef<number | null>(null);

  // Switch tabs while keeping the tab bar at the same viewport position, so the
  // screen doesn't jump when the (shorter/taller) other tab is rendered.
  const switchModelsTab = (tab: 'ml_models' | 'aggregate_queries') => {
    if (tab === modelsTab) return;
    if (tabBarRef.current) {
      pendingTabTopRef.current = tabBarRef.current.getBoundingClientRect().top;
    }
    setModelsTab(tab);
  };

  useLayoutEffect(() => {
    if (pendingTabTopRef.current == null || !tabBarRef.current) return;
    const newTop = tabBarRef.current.getBoundingClientRect().top;
    const delta = newTop - pendingTabTopRef.current;
    if (delta !== 0) window.scrollBy(0, delta);
    pendingTabTopRef.current = null;
  }, [modelsTab]);

  const columns = dataset?.columns ?? [];
  const [c1Draft, setC1Draft] = useState<CriteriaTriple>({ a: '', b: '', c: '' });
  const [c2Draft, setC2Draft] = useState<CriteriaTriple>({ a: '', b: '', c: '' });

  const criteria1Text = useMemo(() => formatCriteriaList(criteria1), [criteria1]);
  const criteria2Text = useMemo(() => formatCriteriaList(criteria2), [criteria2]);

  // Aggregate Queries tab: per-query aggregate function choice and derived SQL.
  const [aggFn1, setAggFn1] = useState<'average' | 'median'>('average');
  const [aggFn2, setAggFn2] = useState<'average' | 'median'>('average');
  const [runningQueries, setRunningQueries] = useState(false);
  const queryAbortRef = useRef<AbortController | null>(null);
  const [queryResults, setQueryResults] = useState<{ q1: AggQueryResult | null; q2: AggQueryResult | null } | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);

  const tableName = useMemo(() => {
    // Use the uploaded filename without its extension (e.g. "adult.csv" -> "adult").
    const base = (dataset?.file.name ?? '').replace(/\.[^./\\]+$/, '').trim();
    return base || 'dataset';
  }, [dataset]);

  // Only the first criterion of each set is used (per requirements).
  const aggregateQuery1 = useMemo(
    () => buildAggregateQuery(criteria1[0], aggFn1, tableName),
    [criteria1, aggFn1, tableName]
  );
  const aggregateQuery2 = useMemo(
    () => buildAggregateQuery(criteria2[0], aggFn2, tableName),
    [criteria2, aggFn2, tableName]
  );

  // Attributes taken from the first criterion of each set (highlighted orange in the query).
  const queryAttrs1 = useMemo(
    () => [criteria1[0]?.a, criteria1[0]?.b, criteria1[0]?.c].filter(Boolean) as string[],
    [criteria1]
  );
  const queryAttrs2 = useMemo(
    () => [criteria2[0]?.a, criteria2[0]?.b, criteria2[0]?.c].filter(Boolean) as string[],
    [criteria2]
  );

  // Plain-language descriptions shown when hovering over each query's SQL.
  const queryDesc1 = useMemo(() => buildQueryDescription(criteria1[0], aggFn1), [criteria1, aggFn1]);
  const queryDesc2 = useMemo(() => buildQueryDescription(criteria2[0], aggFn2), [criteria2, aggFn2]);

  // Both queries need a dataset and a valid first criterion in each set.
  const canRunQueries =
    !!dataset && !!criteria1[0]?.a && !!criteria1[0]?.b && !!criteria2[0]?.a && !!criteria2[0]?.b;

  // Clear stale results whenever the queries change, so the shown table always
  // matches the shown query (results only appear right after a run).
  useEffect(() => {
    setQueryResults(null);
    setQueryError(null);
  }, [aggFn1, aggFn2, config.epsilon, criteria1, criteria2, dataset]);

  const handleRunQueries = async () => {
    if (!dataset || runningQueries) return;
    setRunningQueries(true);
    setQueryError(null);
    const controller = new AbortController();
    queryAbortRef.current = controller;
    try {
      // Both queries run at the one central budget (see Configuration).
      const eps = Number(config.epsilon);
      if (!Number.isFinite(eps) || eps <= 0) throw new Error('ε must be a positive number.');

      const csv_text = await dataset.file.text();
      const payload = {
        csv_text,
        dataset_filename: dataset.file.name,
        compare_to_truth: compareToTruth,
        queries: [
          { criterion: criteria1[0], agg: aggFn1, epsilon: eps },
          { criterion: criteria2[0], agg: aggFn2, epsilon: eps },
        ],
      };
      const res = (await apiQuery(payload, controller.signal)) as { results?: AggQueryResult[] };
      const [q1 = null, q2 = null] = res.results ?? [];
      setQueryResults({ q1, q2 });
    } catch (e: any) {
      // Ignore user-initiated stops; only surface real errors.
      if (!(controller.signal.aborted || e?.name === 'AbortError')) {
        setQueryError(e?.message ?? 'Failed to run queries.');
        setQueryResults(null);
      }
    } finally {
      setRunningQueries(false);
      queryAbortRef.current = null;
    }
  };

  const handleStopQueries = () => {
    if (queryAbortRef.current) {
      queryAbortRef.current.abort();
      setRunningQueries(false);
      queryAbortRef.current = null;
    }
  };

  const onPickFile = async (file: File) => {
    setParseError(null);
    try {
      const parsed = await parseCsv(file);
      setDataset(parsed); // overwrites old dataset

      // Results belong to the dataset they were computed on. Keeping them would
      // leave the previous file's histogram and trade-off curve on screen under
      // the new file's name, and an explanation clicked from there would be run
      // against whichever dataset the backend cached last.
      onClearResults();

      // Reset criteria when dataset changes
      setCriteria1([]);
      setCriteria2([]);
      setOpenC1(false);
      setOpenC2(false);
      setC1Draft({ a: '', b: '', c: '' });
      setC2Draft({ a: '', b: '', c: '' });
    } catch (e: any) {
      setParseError(e?.message ?? 'Failed to parse CSV');
      alert(e?.message ?? 'Failed to parse CSV');
    }
  };

  return (
    <div className="glass-card p-6">
      {/* Upload */}
      <div className="space-y-2">
        <label className="label text-3xl font-extrabold text-white">Dataset Initialization</label>

        <div
          className={[
            'group flex flex-col gap-2 items-center justify-center w-full px-4 py-7 border-2 border-dashed rounded-2xl cursor-pointer transition-colors',
            isDragging
              ? 'border-aurora-400/80 bg-slate-900/10'
              : 'border-white/15 hover:border-aurora-400/70 hover:bg-slate-900/10',
          ].join(' ')}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            const file = e.dataTransfer.files?.[0];
            if (file) void onPickFile(file);
          }}
        >
          <div className="flex items-center gap-2 text-white">
            <Upload className="w-5 h-5 text-neon-cyan" />
            <span className="text-2xl font-semibold">Click to upload or drag & drop</span>
          </div>
          <span className="text-2xl text-white/55 upload-helper">CSV only • New upload overwrites previous</span>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void onPickFile(file);
              e.currentTarget.value = '';
            }}
          />
        </div>

        {parseError && <div className="text-base text-red-300">{parseError}</div>}

        {/* File info + stats */}
        {dataset && (
          <div className="mt-3 rounded-2xl border border-white/10 bg-slate-900/5 p-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-xl font-semibold text-white">{dataset.file.name}</div>
                <div className="text-xl text-white/65 mt-1">
                  {dataset.rowCount} rows • {dataset.columns.length} columns
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setDataset(null);
                  setCriteria1([]);
                  setCriteria2([]);
                  setCompareToTruth(true);
                  setConfig({ epsilon: "1", iterations: "5" });
                  setMeasures({ selected: 'mi_proxy_tvd', tupleK: 200 });
                  setModels({ selected: 'random_forest' });
                  onClearResults();
                  setOpenC1(false);
                  setOpenC2(false);
                  setC1Draft({ a: '', b: '', c: '' });
                  setC2Draft({ a: '', b: '', c: '' });
                }}
                className="btn-secondary"
              >
                Remove
              </button>
            </div>

            {/* preview */}
            <div className="mt-3">
              <div className="text-lg font-semibold text-white/80 mb-2">Preview (first rows)</div>
              <div ref={previewRef} className="preview-box max-h-36 overflow-auto rounded-xl border border-white/10 bg-ink-900/40">
                <table className="min-w-full text-xs">
                  <thead className="preview-head sticky top-0 bg-ink-900/70 backdrop-blur">
                    <tr>
                      {dataset.columns.map((c) => (
                        <th
                          key={c}
                          className="px-2 py-2 text-left font-semibold text-white/80 border-b border-white/10"
                        >
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {dataset.previewRows.map((r, idx) => (
                      <tr key={idx} className="preview-row odd:bg-slate-900/[0.03]">
                        {dataset.columns.map((_, j) => (
                          <td key={j} className="px-2 py-2 text-white/75 border-b border-white/5 align-top">
                            {r[j] ?? ''}
                          </td>
                        ))}
                      </tr>
                    ))}
                    {dataset.previewRows.length === 0 && (
                      <tr>
                        <td colSpan={dataset.columns.length || 1} className="px-2 py-3 text-white text-center">
                          No data rows found.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Criteria builder: the two sets side by side, so they read as the pair
          being compared (stacked on narrow screens). */}
      <div className="mt-6 grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Criteria set 1 */}
        <div>
          <div className="flex items-center justify-between">
            <label className="label text-3xl font-extrabold text-white flex items-center gap-2">
              Fairness Criteria Set 1
              <Tooltip
                label={
                  'These are the independencies we wish to hold for the data to be considered fair. ' +
                  'Lower scores mean the independencies hold more strongly, and the data is considered more fair.'
                }
              >
                <HelpCircle className="w-6 h-6 text-white/45 hover:text-white/80" />
              </Tooltip>
            </label>
          </div>

          <div className="flex items-center gap-2 mt-2">
            <input type="text" readOnly value={criteria1Text} placeholder="Click + to add criteria" className="input !text-xl" />
            <button
              type="button"
              className="btn-secondary px-3 py-3"
              onClick={() => {
                if (!dataset) return;
                setOpenC1((v) => !v);
              }}
              aria-label="Add criterion to set 1"
            >
              <Plus className="w-7 h-7" />
            </button>
          </div>

          {openC1 && dataset && (
            <div className="mt-2 p-4 rounded-2xl border border-white/10 bg-slate-900/5">
              <div className="flex flex-wrap gap-2 items-center">
                <select
                  className={selectClass}
                  value={c1Draft.a}
                  onChange={(e) => setC1Draft({ ...c1Draft, a: e.target.value })}
                  style={{ fontSize: '20px' }}
                >
                  <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                    Column 1
                  </option>
                  {columns.map((c) => (
                    <option style={optionStyle} key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>

                <span className="text-2xl font-semibold">independent of</span>

                <select
                  className={selectClass}
                  value={c1Draft.b}
                  onChange={(e) => setC1Draft({ ...c1Draft, b: e.target.value })}
                  style={{ fontSize: '20px' }}
                >
                  <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                    Column 2
                  </option>
                  {columns.map((c) => (
                    <option style={optionStyle} key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>

                <span className="text-2xl flex items-center gap-2">
                  <span className="text-2xl">(</span>
                  <span className="text-2xl font-semibold">, given</span>
                  <select
                    className={selectClass}
                    value={c1Draft.c}
                    onChange={(e) => setC1Draft({ ...c1Draft, c: e.target.value })}
                    style={{ fontSize: '20px' }}
                  >
                    <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                      Column 3
                    </option>
                    {columns.map((c) => (
                      <option style={optionStyle} key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <span className="text-2xl">)</span> - <span className="text-2xl">optional</span>
                </span>

                <div className="ml-auto flex gap-2">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      if (!c1Draft.a || !c1Draft.b) return;
                      setCriteria1([...criteria1, { ...c1Draft, c: c1Draft.c || undefined }]);
                      setC1Draft({ a: '', b: '', c: '' });
                    }}
                  >
                    Add
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => setOpenC1(false)}>
                    Close
                  </button>
                </div>
              </div>

              {criteria1.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {criteria1.map((t, idx) => (
                    <span key={idx} className="pill">
                      {t.c ? `"${t.a}" independent of "${t.b}", given "${t.c}"` : `"${t.a}" independent of "${t.b}"`}
                      <button
                        type="button"
                        className="ml-1 text-white/60 hover:text-white"
                        onClick={() => setCriteria1(criteria1.filter((_, i) => i !== idx))}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Criteria set 2 */}
        <div>
          <div className="flex items-center justify-between">
            <label className="label text-3xl font-extrabold text-white flex items-center gap-2">
              Fairness Criteria Set 2
              <Tooltip
                label={
                  'These are the independencies we wish to hold for the data to be considered fair. ' +
                  'Lower scores mean the independencies hold more strongly, and the data is considered more fair.'
                }
              >
                <HelpCircle className="w-6 h-6 text-white/45 hover:text-white/80" />
              </Tooltip>
            </label>
          </div>

          <div className="flex items-center gap-2 mt-2">
            <input type="text" readOnly value={criteria2Text} placeholder="Click + to add criteria" className="input !text-xl" />
            <button
              type="button"
              className="btn-secondary px-3 py-3"
              onClick={() => {
                if (!dataset) return;
                setOpenC2((v) => !v);
              }}
              aria-label="Add criterion to set 2"
            >
              <Plus className="w-7 h-7" />
            </button>
          </div>

          {openC2 && dataset && (
            <div className="mt-2 p-4 rounded-2xl border border-white/10 bg-slate-900/5">
              <div className="flex flex-wrap gap-2 items-center">
                <select
                  className={selectClass}
                  value={c2Draft.a}
                  onChange={(e) => setC2Draft({ ...c2Draft, a: e.target.value })}
                  style={{ fontSize: '20px' }}
                >
                  <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                    Column 1
                  </option>
                  {columns.map((c) => (
                    <option style={optionStyle} key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>

                <span className="text-2xl font-semibold">independent of</span>

                <select
                  className={selectClass}
                  value={c2Draft.b}
                  onChange={(e) => setC2Draft({ ...c2Draft, b: e.target.value })}
                  style={{ fontSize: '20px' }}
                >
                  <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                    Column 2
                  </option>
                  {columns.map((c) => (
                    <option style={optionStyle} key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>

                <span className="text-2xl flex items-center gap-2">
                  <span className="text-2xl">(</span>
                  <span className="text-2xl font-semibold">, given</span>
                  <select
                    className={selectClass}
                    value={c2Draft.c}
                    onChange={(e) => setC2Draft({ ...c2Draft, c: e.target.value })}
                    style={{ fontSize: '20px' }}
                  >
                    <option style={{ ...optionStyle, fontWeight: 700, fontSize: '20px' }} value="" disabled>
                      Column 3
                    </option>
                    {columns.map((c) => (
                      <option style={optionStyle} key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <span className="text-2xl">)</span> - <span className="text-2xl">optional</span>
                </span>

                <div className="ml-auto flex gap-2">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      if (!c2Draft.a || !c2Draft.b) return;
                      setCriteria2([...criteria2, { ...c2Draft, c: c2Draft.c || undefined }]);
                      setC2Draft({ a: '', b: '', c: '' });
                    }}
                  >
                    Add
                  </button>
                  <button type="button" className="btn-secondary" onClick={() => setOpenC2(false)}>
                    Close
                  </button>
                </div>
              </div>

              {criteria2.length > 0 && (
                <div className="mt-3 flex flex-wrap gap-2">
                  {criteria2.map((t, idx) => (
                    <span key={idx} className="pill">
                      {t.c ? `"${t.a}" independent of "${t.b}", given "${t.c}"` : `"${t.a}" independent of "${t.b}"`}
                      <button
                        type="button"
                        className="ml-1 text-white/60 hover:text-white"
                        onClick={() => setCriteria2(criteria2.filter((_, i) => i !== idx))}
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Centralized configuration */}
      <div className="mt-6">
        <h3 className="text-3xl font-extrabold text-white">Configuration</h3>
        <ConfigPanel
          config={config}
          setConfig={setConfig}
          tupleK={measures.tupleK}
          onTupleKChange={(v) => setMeasures({ ...measures, tupleK: v })}
        />
      </div>

      <div className="divider" />

      {/* Admin Mode */}
      <div className="mt-6">
        <h3 className="text-3xl font-extrabold text-white">Admin Mode</h3>
        <p className="mt-1 text-2xl text-white"><span className="text-white/65">Display the non-noisy values to compare to ground truth values.</span></p>
        <div className="mt-4 flex items-start gap-3 rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
          <input
            type="checkbox"
            id="compareTruth"
            checked={compareToTruth}
            onChange={(e) => setCompareToTruth(e.target.checked)}
            className="mt-1 cool-check"
          />
          <label htmlFor="compareTruth" className="text-2xl font-semibold text-white">
            Activate admin mode
          </label>
        </div>
      </div>

      <div className="divider" />

      {/* Measures */}
      <div className="mt-6">
        <div>
          <h3 className="text-3xl font-extrabold text-white">Choose Measure to Estimate</h3>
          <p className="mt-1 text-2xl text-white/90 section-instruction">
            <span className="text-white/65">Select one to quantify the unfairness of each criteria set.</span>
          </p>
        </div>

        <SelectorSegments
          colClass="auto-cols-[18rem]"
          isLight={isLight}
          ariaLabel="Measure for estimating the unfairness"
          value={measures.selected}
          onChange={(v) => setMeasures({ ...measures, selected: v })}
          options={MEASURE_OPTIONS}
        />
      </div>

      {/* Run Measures button */}
      {(
        <div className="mt-6">
          <button
            type="button"
            className="btn-run w-full"
            disabled={(!canRunMeasures && !runningMeasures) || false}
            onClick={runningMeasures ? onStopMeasures : onRunMeasures}
            title={!canRunMeasures && !runningMeasures ? 'Upload a dataset and add at least one criterion to each set' : undefined}
          >
            <PlayIcon spinning={runningMeasures} />
            {runningMeasures ? 'Stop Measure' : 'Run Measure'}
          </button>
          {!canRunMeasures && !runningMeasures && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV and add at least one criterion to each set.
            </p>
          )}
        </div>
      )}

      {/* Measures Results -- the selected measure's histogram beside its own
          privacy-accuracy curve. The curve used to live in a tab of its own;
          with one measure running at a time it belongs next to the result it
          describes, so the score and the budget that bought it are read
          together. */}
      {results && results.measures.length > 0 && (
        <div className="mt-6">
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 items-stretch">
            <div className="flex flex-col">
              {[...results.measures]
                .sort((a, b) => measureOrderIndex(a.measureKey) - measureOrderIndex(b.measureKey))
                .map((m) => (
                  <InteractiveGraph
                    key={m.measureKey}
                    title={m.title}
                    data={m.main}
                    showGroundTruth={compareToTruth}
                    onRequestExplanation={onRequestExplanation}
                    interactive={m.measureKey === 'repair_maxsat' && !dataset?.file.name.toLowerCase().includes('healthcare')}
                    suppressLegend={true}
                    compactLabels={m.measureKey === 'repair_maxsat'}
                    chartOffsetTop={28}
                    criteriaPopovers={{
                      'Criteria set 1': (criteria1Text || '').replace(/\s*;\s*/g, '; '),
                      'Criteria set 2': (criteria2Text || '').replace(/\s*;\s*/g, '; '),
                    }}
                  />
                ))}
            </div>

            <PrivacyAccuracyPanel
              results={results}
              fallbackEpsilon={config.epsilon}
              compareToTruth={compareToTruth}
              isLight={isLight}
              hideLegend
            />
          </div>

          {/* One legend for both charts. They were each carrying their own, which
              repeated "Criteria set 1/2" four times between them and padded the
              shorter card with empty space to keep the two in line. */}
          <SharedResultsLegend
            isLight={isLight}
            compareToTruth={compareToTruth}
            measureKey={results.measures[0]?.measureKey}
            runs={
              results.measures[0]?.main?.measuredError
                ? Math.max(1, Math.floor(Number(config.iterations)) || 1)
                : 0
            }
          />
        </div>
      )}

      <div className="divider" />

      {/* Models / Aggregate queries tabs */}
      <div className="mt-6">
        <h3 className="text-3xl font-extrabold text-white">Verification of Estimations</h3>
        <p className="mt-1 text-2xl text-white/90 section-instruction">
          <span className="text-white/65">
            Choose a model or a query to verify unfairness with its bias.
          </span>
        </p>

        {/* The queries used to be a tab beside the models. They are a third way
            of checking the same estimate, so they are a third option in the same
            picker; the tab bar is gone and the chosen panel opens underneath. */}
        <div ref={tabBarRef}>
          <SelectorSegments
            evenly
            isLight={isLight}
            ariaLabel="Verification method"
            value={modelsTab === 'aggregate_queries' ? 'queries' : models.selected}
            onChange={(v) => {
              if (v === 'queries') {
                switchModelsTab('aggregate_queries');
              } else {
                switchModelsTab('ml_models');
                setModels({ ...models, selected: v as ModelKey });
              }
            }}
            options={VERIFY_OPTIONS}
            accent="emerald"
          />
        </div>

        {modelsTab === 'aggregate_queries' && (
          <div className="mt-4">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-stretch">
              <QueryWindow
                title="Query 1"
                query={aggregateQuery1}
                agg={aggFn1}
                onAggChange={setAggFn1}
                  attrs={queryAttrs1}
                description={queryDesc1}
                result={queryResults?.q1 ?? null}
                compareToTruth={compareToTruth}
                isLight={isLight}
              />
              <QueryWindow
                title="Query 2"
                query={aggregateQuery2}
                agg={aggFn2}
                onAggChange={setAggFn2}
                  attrs={queryAttrs2}
                description={queryDesc2}
                result={queryResults?.q2 ?? null}
                compareToTruth={compareToTruth}
                isLight={isLight}
              />
            </div>
          </div>
        )}
      </div>

      {/* Run Models button (placed after the stacked panels so it sits at the same level
          as the Run Queries button when switching tabs). */}
      {modelsTab === 'ml_models' && (
        <div className="mt-6">
          <button
            type="button"
            className="btn-run-models w-full"
            disabled={!canRunModels && !runningModels}
            onClick={runningModels ? onStopModels : onRunModels}
            title={!canRunModels && !runningModels ? 'Upload a dataset and add at least one criterion to each set' : undefined}
          >
            <PlayIcon spinning={runningModels} />
            {runningModels ? 'Stop Model' : 'Run Model'}
          </button>
          {!canRunModels && !runningModels && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV and add at least one criterion to each set.
            </p>
          )}
        </div>
      )}

      {/* Run Queries button (mirrors the Run Models placement/height). */}
      {modelsTab === 'aggregate_queries' && (
        <div className="mt-6">
          <button
            type="button"
            className="btn-run-models w-full"
            disabled={!canRunQueries && !runningQueries}
            onClick={runningQueries ? handleStopQueries : handleRunQueries}
            title={!canRunQueries && !runningQueries ? 'Upload dataset and add at least one criterion to each set' : undefined}
          >
            <PlayIcon spinning={runningQueries} />
            {runningQueries ? 'Stop Queries' : 'Run Queries'}
          </button>
          {!canRunQueries && !runningQueries && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV and add at least one criterion to each set.
            </p>
          )}
          {queryError && <p className="mt-2 text-base text-rose-300">{queryError}</p>}
        </div>
      )}

      {/* Models Results */}
      {modelsTab === 'ml_models' && results && results.models && results.models.length > 0 && (
        <div className="mt-6">
          {/* Model histograms, styled exactly like measure histograms */}
          <div className="mt-4 flex flex-nowrap items-stretch gap-2 overflow-x-auto justify-center">
            {/* One model at a time, so the card takes a fixed, readable width
                rather than stretching across the panel. */}
            {results.models.map((modelBlock) => (
              <div key={modelBlock.modelKey} className="w-full max-w-xl">
                <InteractiveGraph
                  title={modelBlock.title}
                  data={modelBlock.data}
                  showGroundTruth={compareToTruth}
                  colorScheme="models"
                  interactive={false}
                  suppressLegend={true}
                  criteriaPopovers={{
                    'Criteria set 1': (criteria1Text || '').replace(/\s*;\s*/g, '; '),
                    'Criteria set 2': (criteria2Text || '').replace(/\s*;\s*/g, '; '),
                  }}
                  footer={
                    compareToTruth ? (
                      <div className="mt-auto pt-4 flex justify-center">
                        <div className="grid grid-cols-2 gap-y-2 gap-x-6">
                          <LegendItem colorClass="bg-emerald-600/70" label="True (Criteria set 1)" />
                          <LegendItem colorClass="bg-emerald-400/70" label="Noisy (Criteria set 1)" hatched />
                          <LegendItem colorClass="bg-orange-600/70" label="True (Criteria set 2)" />
                          <LegendItem colorClass="bg-orange-400/70" label="Noisy (Criteria set 2)" hatched />
                        </div>
                      </div>
                    ) : undefined
                  }
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// SQL keywords / functions for lightweight highlighting inside a query window.
const SQL_FUNCS = new Set(['AVG', 'MEDIAN', 'SUM', 'COUNT', 'MIN', 'MAX']);

// Highlights the attributes taken from the criteria (a, b, c) in orange and aggregate
// functions in green; SQL keywords keep the default text color.
function SqlHighlight({ code, attrs = [] }: { code: string; attrs?: string[] }) {
  const attrSet = new Set(attrs.filter(Boolean));
  // Split while keeping whitespace and punctuation as their own tokens.
  const tokens = code.split(/(\s+|[(),;])/);
  return (
    <>
      {tokens.map((tok, i) => {
        if (attrSet.has(tok)) return <span key={i} className="text-orange-400 font-semibold">{tok}</span>;
        if (SQL_FUNCS.has(tok.toUpperCase())) return <span key={i} className="text-emerald-400 font-semibold">{tok}</span>;
        return <span key={i}>{tok}</span>;
      })}
    </>
  );
}

function QueryWindow({
  title,
  query,
  agg,
  onAggChange,
  attrs,
  description,
  result,
  compareToTruth,
  isLight,
}: {
  title: string;
  query: string;
  agg: 'average' | 'median';
  onAggChange: (v: 'average' | 'median') => void;
  attrs: string[];
  description: string;
  result?: AggQueryResult | null;
  compareToTruth: boolean;
  isLight: boolean;
}) {
  const fmt = (n: number | null | undefined) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(3) : '—');
  const colSpan = 1 + (result?.groupLabel ? 1 : 0) + (compareToTruth ? 1 : 0);

  // Floating description window shown while hovering over the SQL.
  const [descHover, setDescHover] = useState(false);
  const [cursor, setCursor] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const showDesc = descHover && !!query && !!description && typeof document !== 'undefined';
  const descNode = showDesc
    ? createPortal(
        <div
          className="fixed z-[9999] pointer-events-none left-0 top-0"
          style={{ transform: `translate(${cursor.x + 14}px, ${cursor.y + 14}px)` }}
          aria-hidden="true"
        >
          <div className="w-[min(30rem,calc(100vw-2rem))] rounded-xl border border-white/15 bg-ink-900/95 px-3 py-2 text-lg text-white/90 shadow-glowSm">
            <div className="block font-semibold text-white/95 mb-1">What this query does</div>
            <div className="block text-white/80 leading-relaxed whitespace-pre-wrap">{description}</div>
          </div>
        </div>,
        document.body,
      )
    : null;

  return (
    <div className="rounded-2xl border border-white/10 bg-slate-900/40 overflow-hidden flex flex-col h-full">
      <div className="flex items-center justify-between gap-3 px-4 py-2 border-b border-white/10 bg-white/5">
        <span className="text-2xl font-bold text-white">{title}</span>
        <div
          className={`inline-flex rounded-full border p-0.5 ${
            isLight ? 'border-slate-300 bg-slate-200' : 'border-white/15 bg-black/20'
          }`}
          role="group"
          aria-label="Aggregate function"
        >
          {(['average', 'median'] as const).map((opt) => (
            <button
              key={opt}
              type="button"
              aria-pressed={agg === opt}
              onClick={() => onAggChange(opt)}
              className={`px-3 py-1 text-xl font-semibold rounded-full transition-colors capitalize ${
                agg === opt
                  ? isLight
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'bg-white/15 text-white'
                  : isLight
                    ? 'text-slate-500 hover:text-slate-800'
                    : 'text-white/55 hover:text-white/85'
              }`}
            >
              {opt}
            </button>
          ))}
        </div>
      </div>
      {descNode}
      {/* Sized to its own query. */}
      {query ? (
        <pre
          className="min-h-[6rem] p-4 overflow-auto text-xl leading-snug font-mono text-white/90 whitespace-pre cursor-help"
          onMouseEnter={() => setDescHover(true)}
          onMouseLeave={() => setDescHover(false)}
          onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
        >
          <SqlHighlight code={query} attrs={attrs} />
        </pre>
      ) : (
        <p className="min-h-[6rem] p-4 text-xl text-white/65">Add a criterion to this set to generate a query.</p>
      )}
      {result && (
        <div className="border-t border-white/10 p-4 overflow-x-auto">
          <table className="text-xl text-white/90">
            <thead>
              <tr className="text-center text-white/55">
                {result.groupLabel && <th className="px-4 pb-1 font-semibold">{result.groupLabel}</th>}
                <th className="px-4 pb-1 font-semibold">{compareToTruth ? `${result.valueLabel} (noisy)` : result.valueLabel}</th>
                {compareToTruth && <th className="px-4 pb-1 font-semibold">{`${result.valueLabel} (true)`}</th>}
              </tr>
            </thead>
            <tbody>
              {result.rows.map((r, i) => (
                <tr key={i} className="border-t border-white/5">
                  {result.groupLabel && <td className="px-4 py-1 text-center">{r.group}</td>}
                  <td className="px-4 py-1 font-mono text-center">{fmt(r.value)}</td>
                  {compareToTruth && <td className="px-4 py-1 font-mono text-center text-white/70">{fmt(r.trueValue)}</td>}
                </tr>
              ))}
              {result.rows.length === 0 && (
                <tr>
                  <td className="py-1 text-white/55" colSpan={colSpan}>No rows.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function PlayIcon({ spinning }: { spinning: boolean }) {
  return (
    <span className={spinning ? 'animate-spin' : ''}>
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
        <path d="M8 5v14l11-7L8 5z" fill="currentColor" opacity="0.95" />
      </svg>
    </span>
  );
}

/**
 * The one legend for the measure histogram and the trade-off curve together.
 *
 * Both charts answer the same question about the same two criteria sets, so the
 * two legends they used to carry said "Criteria set 1" and "Criteria set 2"
 * twice over between them, and the shorter card had to be padded with blank
 * space to keep the pair level. One row under both says it once.
 */
function SharedResultsLegend({
  isLight,
  compareToTruth,
  measureKey,
  runs,
}: {
  isLight: boolean;
  compareToTruth: boolean;
  measureKey?: MeasureKey;
  runs: number;
}) {
  const line = measureKey ? measureColor(measureKey, isLight) : (isLight ? '#334155' : '#cbd5e1');
  const stroke = (dashed: boolean) => (
    <svg width="20" height="20" aria-hidden>
      <line
        x1="0"
        y1="10"
        x2="20"
        y2="10"
        stroke={line}
        strokeWidth={2.5}
        strokeDasharray={dashed ? '7 5' : undefined}
        strokeLinecap="round"
      />
    </svg>
  );
  const item = (swatch: React.ReactNode, label: string) => (
    <div className="flex items-center gap-2">
      <span className="w-5 h-5 flex items-center justify-center shrink-0">{swatch}</span>
      <span className="text-xl md:text-2xl text-white/85">{label}</span>
    </div>
  );
  // Two fixed rows rather than one wrapping grid. The admin-only entries used
  // to be mixed in with the rest, so turning admin mode off pulled three items
  // out from the middle and reflowed everything -- including leaving "Measured"
  // in a row whose other half had vanished. Row one is what is always on the
  // charts; row two is what admin mode adds, and it disappears whole.
  const always: React.ReactNode[] = [
    item(
      <span className="w-5 h-5 rounded bg-sky-400/70" style={{ backgroundImage: NOISY_HATCH }} />,
      'Noisy (set 1)',
    ),
    item(
      <span className="w-5 h-5 rounded bg-fuchsia-400/70" style={{ backgroundImage: NOISY_HATCH }} />,
      'Noisy (set 2)',
    ),
    item(stroke(false), 'Error curve, set 1'),
    item(stroke(true), 'Error curve, set 2'),
    item(
      <span className="block w-5 h-4 rounded" style={{ backgroundColor: line, opacity: 0.1 }} />,
      '80% of noisy values',
    ),
  ];
  const adminOnly: React.ReactNode[] = compareToTruth
    ? [
        item(<span className="w-5 h-5 rounded bg-sky-600/70" />, 'True (set 1)'),
        item(<span className="w-5 h-5 rounded bg-fuchsia-600/70" />, 'True (set 2)'),
        ...(runs > 0
          ? [
              item(
                <svg width="20" height="20" aria-hidden>
                  <line x1="10" y1="2" x2="10" y2="18" stroke={line} strokeWidth={2} opacity={0.75} />
                  <circle cx="10" cy="10" r="5" fill={isLight ? '#ffffff' : '#0B1020'} stroke={line} strokeWidth={2.5} />
                </svg>,
                `Measured over ${runs} runs`,
              ),
            ]
          : []),
      ]
    : [];

  const row = (items: React.ReactNode[]) => (
    <div className="flex flex-wrap items-center justify-center gap-x-8 gap-y-2">
      {items.map((el, i) => (
        <React.Fragment key={i}>{el}</React.Fragment>
      ))}
    </div>
  );

  return (
    <div className="mt-4 space-y-2">
      {row(always)}
      {adminOnly.length > 0 && row(adminOnly)}
    </div>
  );
}

function LegendItem({ colorClass, label, hatched = false }: { colorClass: string; label: string; hatched?: boolean }) {
  return (
    <div className="flex items-center gap-2">
      <div className={`w-5 h-5 rounded ${colorClass}`} style={hatched ? { backgroundImage: NOISY_HATCH } : undefined} />
      <span className="text-xl md:text-2xl text-white/85">{label}</span>
    </div>
  );
}
