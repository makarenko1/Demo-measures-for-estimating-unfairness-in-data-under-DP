import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Plus, Upload, HelpCircle, ChevronDown, ChevronRight } from 'lucide-react';
import Tooltip from './Tooltip';
import InteractiveGraph, { BarGraphData, NOISY_HATCH } from './InteractiveGraph';
import PrivacyAccuracyPanel from './PrivacyAccuracyPanel';
import { apiQuery } from '../api';

export type UploadedDataset = {
  file: File;
  columns: string[];
  rowCount: number; // excludes header
  previewRows: string[][]; // up to 5 rows
};

export type CriteriaTriple = { a: string; b: string; c?: string };

export type MeasureKey = 'mi_proxy_tvd' | 'repair_maxsat' | 'tuple_contribution' | 'mutual_information_baseline';

export type MeasureConfigState = {
  enabled: Record<MeasureKey, boolean>;
  epsilon: Record<MeasureKey, string>; // validated 0..10
  iterations: Record<MeasureKey, string>; // DP repetitions to average over (default 5)
  tupleK: number;
};

export type ModelKey = 'random_forest' | 'neural_network';

export type ModelConfigState = {
  enabled: Record<ModelKey, boolean>;
  epsilon: Record<ModelKey, string>; // validated 0..10
  iterations: Record<ModelKey, string>; // DP repetitions to average over (default 5)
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

function MeasureRow({
  label,
  description,
  enabled,
  onEnabledChange,
  isModel,
}: {
  label: string;
  description: string;
  enabled: boolean;
  onEnabledChange: (v: boolean) => void;
  isModel?: boolean;
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <label className="flex items-start gap-3">
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => onEnabledChange(e.target.checked)}
          className={`mt-1 ${isModel ? 'cool-check-models' : 'cool-check'}`}
        />
        <span className="text-2xl font-semibold text-white flex items-center gap-2">
          {label}
          <Tooltip label={description}>
            <HelpCircle className="w-6 h-6 text-white/45 hover:text-white/80" />
          </Tooltip>
        </span>
      </label>
    </div>
  );
}

function EpsilonControl({
  value,
  onChange,
  iterations,
  onIterationsChange,
  showIterations = false,
  perIteration = false,
  topRow,
}: {
  value: string;
  onChange: (v: string) => void;
  iterations?: string;
  onIterationsChange?: (v: string) => void;
  showIterations?: boolean;
  perIteration?: boolean;
  topRow?: React.ReactNode;
}) {
  const lblCls = 'text-xl';
  const inpCls = 'w-40 py-2 text-xl';
  const epsTooltip =
    'Privacy budget (ε) is a parameter in differential privacy that controls the trade-off between ' +
    'privacy and accuracy. Smaller ε means stronger privacy protection, larger ε allows more accurate ' +
    'computations.' +
    (perIteration ? ' It is applied per iteration: the computation is repeated and the results averaged.' : '');
  return (
    <div className="mt-3 pt-3 border-t border-white/10 space-y-1.5">
      {topRow}
      {showIterations && onIterationsChange && (
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <span className="text-xl font-semibold text-white/65">Iterations</span>
            <Tooltip label="Number of times the differentially-private computation is repeated. Results are averaged and their standard deviation across runs is reported.">
              <HelpCircle className="w-6 h-6 text-white/50 hover:text-white" />
            </Tooltip>
          </div>
          <input
            type="number"
            min={1}
            step={1}
            placeholder="e.g., 5"
            value={iterations ?? '5'}
            onChange={(e) => onIterationsChange(e.target.value)}
            className="w-40 px-3 py-2 rounded-xl bg-slate-900/40 border border-white/10 text-white placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-aurora-500/60 text-xl"
          />
        </div>
      )}
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <span className={`${lblCls} font-semibold text-white`}><span className="text-white/65">Privacy budget ε{perIteration ? ' (per iteration)' : ''}</span></span>
          <Tooltip label={epsTooltip}>
            <HelpCircle className="w-6 h-6 text-white/50 hover:text-white" />
          </Tooltip>
        </div>
        <input
          type="number"
          min={0}
          step={0.1}
          placeholder="e.g., 1.0"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className={`${inpCls} px-3 rounded-xl bg-slate-900/40 border border-white/10 text-white placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-aurora-500/60`}
        />
      </div>
    </div>
  );
}

const selectClass =
  'criteria-select px-2 py-1 rounded-lg bg-slate-900/70 text-white border border-white/20 text-base ' +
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
    `FROM ${table} GROUP BY ${prot};`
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
  onRequestExplanation: (graphData: BarGraphData, title: string, barIndex: number) => Promise<string>;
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

  const [collapseMeasures, setCollapseMeasures] = useState(false);
  const [collapseModels, setCollapseModels] = useState(false);
  const [collapseQueries, setCollapseQueries] = useState(false);
  const [modelsTab, setModelsTab] = useState<'ml_models' | 'aggregate_queries' | 'privacy_accuracy'>('ml_models');
  const tabBarRef = useRef<HTMLDivElement | null>(null);
  const pendingTabTopRef = useRef<number | null>(null);

  // Switch tabs while keeping the tab bar at the same viewport position, so the
  // screen doesn't jump when the (shorter/taller) other tab is rendered.
  const switchModelsTab = (tab: 'ml_models' | 'aggregate_queries' | 'privacy_accuracy') => {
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
  const [queryEps1, setQueryEps1] = useState('1');
  const [queryEps2, setQueryEps2] = useState('1');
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
  }, [aggFn1, aggFn2, queryEps1, queryEps2, criteria1, criteria2, dataset]);

  const handleRunQueries = async () => {
    if (!dataset || runningQueries) return;
    setRunningQueries(true);
    setQueryError(null);
    const controller = new AbortController();
    queryAbortRef.current = controller;
    try {
      const eps1 = Number(queryEps1);
      const eps2 = Number(queryEps2);
      if (!Number.isFinite(eps1) || eps1 <= 0) throw new Error('Query 1: ε must be a positive number.');
      if (!Number.isFinite(eps2) || eps2 <= 0) throw new Error('Query 2: ε must be a positive number.');

      const csv_text = await dataset.file.text();
      const payload = {
        csv_text,
        dataset_filename: dataset.file.name,
        compare_to_truth: compareToTruth,
        queries: [
          { criterion: criteria1[0], agg: aggFn1, epsilon: eps1 },
          { criterion: criteria2[0], agg: aggFn2, epsilon: eps2 },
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
                  setMeasures({
                    enabled: { mutual_information_baseline: true, mi_proxy_tvd: true, repair_maxsat: true, tuple_contribution: true },
                    epsilon: { mutual_information_baseline: "1", mi_proxy_tvd: "1", repair_maxsat: "1", tuple_contribution: "1" },
                    iterations: { mutual_information_baseline: "5", mi_proxy_tvd: "5", repair_maxsat: "5", tuple_contribution: "5" },
                    tupleK: 200,
                  });
                  setModels({
                    enabled: { random_forest: true, neural_network: true },
                    epsilon: { random_forest: "1", neural_network: "1" },
                    iterations: { random_forest: "5", neural_network: "5" },
                  });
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
              <div ref={previewRef} className="max-h-36 overflow-auto rounded-xl border border-white/10 bg-ink-900/40">
                <table className="min-w-full text-xs">
                  <thead className="sticky top-0 bg-ink-900/70 backdrop-blur">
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
                      <tr key={idx} className="odd:bg-slate-900/[0.03]">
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

      {/* Criteria builder */}
      <div className="mt-6 space-y-4">
        {/* Criteria set 1 */}
        <div>
          <div className="flex items-center justify-between">
            <label className="label text-3xl font-extrabold text-white flex items-center gap-2">
              Criteria Set 1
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
            <input type="text" readOnly value={criteria1Text} placeholder="Click + to add criteria" className="input" />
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
              Criteria Set 2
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
            <input type="text" readOnly value={criteria2Text} placeholder="Click + to add criteria" className="input" />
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
        <div className="flex items-start justify-between gap-4">
          <div>
            <h3 className="text-3xl font-extrabold text-white">Measure Estimation</h3>
            <p className="mt-1 text-2xl text-white/90 section-instruction">
              <span className="text-white/65">Choose one or more measures for estimating the unfairness.</span>
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setCollapseMeasures((v) => !v)}
            aria-label={collapseMeasures ? 'Expand measure parameters' : 'Collapse measure parameters'}
          >
            {collapseMeasures ? <ChevronRight className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
            <span className="text-2xl font-semibold">{collapseMeasures ? 'Expand' : 'Collapse'}</span>
          </button>
        </div>

        {!collapseMeasures && (
          <div className="mt-4 space-y-2">
          {/* Mutual Information Baseline */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="Mutual Information (baseline)"
              description="Mutual information between the criteria attributes, reported with Laplace noise for differential privacy (ε controls the noise). In admin mode, we also show the non-private value as a reference baseline."
              enabled={measures.enabled.mutual_information_baseline}
              onEnabledChange={(v) =>
                setMeasures({
                  ...measures,
                  enabled: { ...measures.enabled, mutual_information_baseline: v },
                })
              }
            />
            {measures.enabled.mutual_information_baseline && (
              <EpsilonControl
                value={measures.epsilon.mutual_information_baseline}
                onChange={(v) =>
                  setMeasures({
                    ...measures,
                    epsilon: { ...measures.epsilon, mutual_information_baseline: v },
                  })
                }
                iterations={measures.iterations.mutual_information_baseline}
                onIterationsChange={(v) =>
                  setMeasures({
                    ...measures,
                    iterations: { ...measures.iterations, mutual_information_baseline: v },
                  })
                }
                showIterations={compareToTruth}
                perIteration
              />
            )}
          </div>

          {/* MI Proxy */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="TVD-based Unfairness"
              description="Estimates dependence between protected attribute and outcome via a proxy mutual information measure, using TVD-based formulation."
              enabled={measures.enabled.mi_proxy_tvd}
              onEnabledChange={(v) => setMeasures({ ...measures, enabled: { ...measures.enabled, mi_proxy_tvd: v } })}
            />
            {measures.enabled.mi_proxy_tvd && (
              <EpsilonControl
                value={measures.epsilon.mi_proxy_tvd}
                onChange={(v) => setMeasures({ ...measures, epsilon: { ...measures.epsilon, mi_proxy_tvd: v } })}
                iterations={measures.iterations.mi_proxy_tvd}
                onIterationsChange={(v) => setMeasures({ ...measures, iterations: { ...measures.iterations, mi_proxy_tvd: v } })}
                showIterations={compareToTruth}
                perIteration
              />
            )}
          </div>

          {/* Repair MaxSAT */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="Repair-based Unfairness"
              description="Approximates unfairness via data repair formulated as a MaxSAT optimization problem (proxy repair)."
              enabled={measures.enabled.repair_maxsat}
              onEnabledChange={(v) => setMeasures({ ...measures, enabled: { ...measures.enabled, repair_maxsat: v } })}
            />
            {measures.enabled.repair_maxsat && (
              <EpsilonControl
                value={measures.epsilon.repair_maxsat}
                onChange={(v) => setMeasures({ ...measures, epsilon: { ...measures.epsilon, repair_maxsat: v } })}
                iterations={measures.iterations.repair_maxsat}
                onIterationsChange={(v) => setMeasures({ ...measures, iterations: { ...measures.iterations, repair_maxsat: v } })}
                showIterations={compareToTruth}
                perIteration
              />
            )}
          </div>

          {/* Tuple Contribution */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="Contribution-based Unfairness"
              description="Ranks tuples by their contribution to unfairness and estimates the measure from the top-k influential tuples."
              enabled={measures.enabled.tuple_contribution}
              onEnabledChange={(v) =>
                setMeasures({
                  ...measures,
                  enabled: { ...measures.enabled, tuple_contribution: v },
                })
              }
            />

            {measures.enabled.tuple_contribution && (
              <EpsilonControl
                value={measures.epsilon.tuple_contribution}
                onChange={(v) => setMeasures({ ...measures, epsilon: { ...measures.epsilon, tuple_contribution: v } })}
                iterations={measures.iterations.tuple_contribution}
                onIterationsChange={(v) => setMeasures({ ...measures, iterations: { ...measures.iterations, tuple_contribution: v } })}
                showIterations={compareToTruth}
                perIteration
                topRow={
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                      <span className="text-xl font-semibold text-white/65">k value</span>
                      <Tooltip label="k is the number of top-contributing tuples used to approximate the measure (higher k uses more tuples, typically reducing variance but increasing computation).">
                        <HelpCircle className="w-6 h-6 text-white/50 hover:text-white" />
                      </Tooltip>
                    </div>
                    <input
                      type="number"
                      value={measures.tupleK}
                      onChange={(e) => setMeasures({ ...measures, tupleK: parseInt(e.target.value) || 1 })}
                      min={1}
                      className="w-40 px-3 py-2 rounded-xl bg-slate-900/40 border border-white/10 text-white placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-aurora-500/60 text-xl"
                    />
                  </div>
                }
              />
            )}
          </div>
          </div>
        )}
      </div>

      {/* Run Measures button */}
      {!collapseMeasures && (
        <div className="mt-6">
          <button
            type="button"
            className="btn-run w-full"
            disabled={(!canRunMeasures && !runningMeasures) || false}
            onClick={runningMeasures ? onStopMeasures : onRunMeasures}
            title={!canRunMeasures && !runningMeasures ? 'Upload dataset, add criteria, and enable at least one measure' : undefined}
          >
            <PlayIcon spinning={runningMeasures} />
            {runningMeasures ? 'Stop Measures' : 'Run Measures'}
          </button>
          {!canRunMeasures && !runningMeasures && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV, add at least one criterion to each set, and enable at least one measure.
            </p>
          )}
        </div>
      )}

      {/* Measures Results */}
      {results && results.measures.length > 0 && (
        <div className="mt-6">
          {/* Keep all selected measure histograms on a single row. */}
          {/* Cards flex to fill available width; on narrow viewports, allow horizontal scroll. */}
          <div className="mt-4 flex flex-nowrap items-stretch gap-2 overflow-x-auto">
            {[...results.measures]
              .sort((a, b) => measureOrderIndex(a.measureKey) - measureOrderIndex(b.measureKey))
              .map((m) => (
              <div key={m.measureKey} className="flex-1 basis-0 min-w-[260px]">
                <InteractiveGraph
                  title={m.title}
                  data={m.main}
                  showGroundTruth={compareToTruth}
                  onRequestExplanation={onRequestExplanation}
                  interactive={m.measureKey === "repair_maxsat" && !dataset?.file.name.toLowerCase().includes("healthcare")}
                  suppressLegend={true}
                  compactLabels={m.measureKey === "repair_maxsat"}
                  criteriaPopovers={{
                    'Criteria set 1': (criteria1Text || '').replace(/\s*;\s*/g, '; '),
                    'Criteria set 2': (criteria2Text || '').replace(/\s*;\s*/g, '; '),
                  }}
                />
              </div>
            ))}
          </div>

          {/* Shared legend for measures (admin mode only) */}
          {compareToTruth && (
            <div className="mt-4 flex justify-center">
              <div className="grid grid-cols-2 gap-y-2 gap-x-6">
                <LegendItem colorClass="bg-sky-600/70" label="True (Criteria set 1)" />
                <LegendItem colorClass="bg-sky-400/70" label="Noisy (Criteria set 1)" hatched />
                <LegendItem colorClass="bg-fuchsia-600/70" label="True (Criteria set 2)" />
                <LegendItem colorClass="bg-fuchsia-400/70" label="Noisy (Criteria set 2)" hatched />
              </div>
            </div>
          )}
        </div>
      )}

      <div className="divider" />

      {/* Models / Aggregate queries tabs */}
      <div className="mt-6">
        {/* Tab bar */}
        <div ref={tabBarRef} className="flex w-full gap-2 border-b border-white/10" role="tablist" aria-label="Analysis method">
          <button
            type="button"
            role="tab"
            aria-selected={modelsTab === 'ml_models'}
            className={`flex-1 basis-0 text-center px-4 py-2 text-3xl font-extrabold rounded-t-xl transition-colors ${
              modelsTab === 'ml_models'
                ? 'text-white bg-white/10 border-b-2 border-white'
                : 'text-white/50 hover:text-white/80'
            }`}
            onClick={() => switchModelsTab('ml_models')}
          >
            Machine Learning Models
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={modelsTab === 'aggregate_queries'}
            className={`flex-1 basis-0 text-center px-4 py-2 text-3xl font-extrabold rounded-t-xl transition-colors ${
              modelsTab === 'aggregate_queries'
                ? 'text-white bg-white/10 border-b-2 border-white'
                : 'text-white/50 hover:text-white/80'
            }`}
            onClick={() => switchModelsTab('aggregate_queries')}
          >
            Aggregate Queries
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={modelsTab === 'privacy_accuracy'}
            className={`flex-1 basis-0 text-center px-4 py-2 text-3xl font-extrabold rounded-t-xl transition-colors ${
              modelsTab === 'privacy_accuracy'
                ? 'text-white bg-white/10 border-b-2 border-white'
                : 'text-white/50 hover:text-white/80'
            }`}
            onClick={() => switchModelsTab('privacy_accuracy')}
          >
            Privacy-Accuracy Trade-off
          </button>
        </div>

        {/* Both tab panels are stacked in one grid cell so the container is always as tall as
            the taller panel — keeping the Run button at the same level when switching tabs. */}
        <div className="grid grid-cols-1 mt-4">
        {/* Machine Learning Models tab */}
        <div
          className={`col-start-1 row-start-1 ${modelsTab === 'ml_models' ? '' : 'invisible pointer-events-none'}`}
          aria-hidden={modelsTab !== 'ml_models'}
        >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="mt-1 text-2xl text-white/90"><span className="light-black"><span className="text-white/65">Choose models for comparing the unfairness in their results with the measures scores.</span></span></p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setCollapseModels((v) => !v)}
            aria-label={collapseModels ? 'Expand model parameters' : 'Collapse model parameters'}
          >
            {collapseModels ? <ChevronRight className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
            <span className="text-2xl font-semibold">{collapseModels ? 'Expand' : 'Collapse'}</span>
          </button>
        </div>

        {!collapseModels && (
          <div className="mt-4 space-y-2">
          {/* Random Forest */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="Random Forest"
              description="A tree-based classifier that handles tabular features well. We train it and measure how much the predicted positive rate differs between protected groups, optionally within each admissible group. Larger gaps indicate stronger evidence of unfairness under the selected criteria."
              enabled={models.enabled.random_forest}
              onEnabledChange={(v) =>
                setModels({
                  ...models,
                  enabled: { ...models.enabled, random_forest: v },
                })
              }
              isModel={true}
            />
            {models.enabled.random_forest && (
              <EpsilonControl
                value={models.epsilon.random_forest}
                onChange={(v) => setModels({ ...models, epsilon: { ...models.epsilon, random_forest: v } })}
                iterations={models.iterations.random_forest}
                onIterationsChange={(v) => setModels({ ...models, iterations: { ...models.iterations, random_forest: v } })}
                showIterations={compareToTruth}
                perIteration
              />
            )}
          </div>

          {/* Neural Network */}
          <div className="rounded-2xl border border-white/10 bg-slate-900/5 px-4 py-3">
            <MeasureRow
              label="Neural Network"
              description="A small feed-forward model, trained with DP-SGD, which can capture non-linear relationships between attributes. If both Random Forest and Neural Network show large group gaps, the unfairness signal is more consistent across model families."
              enabled={models.enabled.neural_network}
              onEnabledChange={(v) =>
                setModels({
                  ...models,
                  enabled: { ...models.enabled, neural_network: v },
                })
              }
              isModel={true}
            />
            {models.enabled.neural_network && (
              <EpsilonControl
                value={models.epsilon.neural_network}
                onChange={(v) => setModels({ ...models, epsilon: { ...models.epsilon, neural_network: v } })}
                iterations={models.iterations.neural_network}
                onIterationsChange={(v) => setModels({ ...models, iterations: { ...models.iterations, neural_network: v } })}
                showIterations={compareToTruth}
                perIteration
              />
            )}
          </div>
          </div>
        )}
        </div>

        {/* Aggregate Queries tab */}
        <div
          className={`col-start-1 row-start-1 ${modelsTab === 'aggregate_queries' ? '' : 'invisible pointer-events-none'}`}
          aria-hidden={modelsTab !== 'aggregate_queries'}
        >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="mt-1 text-2xl text-white/90"><span className="text-white/65">Aggregate queries derived from the first criterion of each set. Execute the queries to see how the results differ.</span></p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setCollapseQueries((v) => !v)}
            aria-label={collapseQueries ? 'Expand query parameters' : 'Collapse query parameters'}
          >
            {collapseQueries ? <ChevronRight className="w-5 h-5" /> : <ChevronDown className="w-5 h-5" />}
            <span className="text-2xl font-semibold">{collapseQueries ? 'Expand' : 'Collapse'}</span>
          </button>
        </div>

        {!collapseQueries && (
        <div className="mt-4">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-stretch">
            <QueryWindow
              title="Query 1"
              query={aggregateQuery1}
              agg={aggFn1}
              onAggChange={setAggFn1}
              epsilon={queryEps1}
              onEpsilonChange={setQueryEps1}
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
              epsilon={queryEps2}
              onEpsilonChange={setQueryEps2}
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

        {/* Privacy-Accuracy Trade-off tab */}
        <div
          className={`col-start-1 row-start-1 ${modelsTab === 'privacy_accuracy' ? '' : 'invisible pointer-events-none'}`}
          aria-hidden={modelsTab !== 'privacy_accuracy'}
        >
          <PrivacyAccuracyPanel
            results={results}
            measures={measures}
            compareToTruth={compareToTruth}
            isLight={isLight}
          />
        </div>
        </div>
      </div>

      {/* Run Models button (placed after the stacked panels so it sits at the same level
          as the Run Queries button when switching tabs). */}
      {modelsTab === 'ml_models' && !collapseModels && (
        <div className="mt-6">
          <button
            type="button"
            className="btn-run-models w-full"
            disabled={!canRunModels && !runningModels}
            onClick={runningModels ? onStopModels : onRunModels}
            title={!canRunModels && !runningModels ? 'Upload dataset, add criteria, and enable at least one model' : undefined}
          >
            <PlayIcon spinning={runningModels} />
            {runningModels ? 'Stop Models' : 'Run Models'}
          </button>
          {!canRunModels && !runningModels && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV, add at least one criterion to each set, and enable at least one model.
            </p>
          )}
        </div>
      )}

      {/* Run Queries button (mirrors the Run Models placement/height). */}
      {modelsTab === 'aggregate_queries' && !collapseQueries && (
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
            {results.models.map((modelBlock) => (
              <div 
                key={modelBlock.modelKey} 
                className="flex-1 basis-0"
                style={{ flex: results.measures && results.measures.length > 0 ? '0 0 calc(25% - 0.5rem)' : '1 1 0' }}
              >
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
                />
              </div>
            ))}
          </div>

          {/* Shared legend for models (admin mode only) */}
          {compareToTruth && (
            <div className="mt-4 flex justify-center">
              <div className="grid grid-cols-2 gap-y-2 gap-x-6">
                <LegendItem colorClass="bg-emerald-600/70" label="True (Criteria set 1)" />
                <LegendItem colorClass="bg-emerald-400/70" label="Noisy (Criteria set 1)" hatched />
                <LegendItem colorClass="bg-orange-600/70" label="True (Criteria set 2)" />
                <LegendItem colorClass="bg-orange-400/70" label="Noisy (Criteria set 2)" hatched />
              </div>
            </div>
          )}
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
  epsilon,
  onEpsilonChange,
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
  epsilon: string;
  onEpsilonChange: (v: string) => void;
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
      {/* Fixed-height SQL box so the ε selector sits at the same level across query windows. */}
      {query ? (
        <pre
          className="h-44 p-4 overflow-auto text-xl leading-relaxed font-mono text-white/90 whitespace-pre cursor-help"
          onMouseEnter={() => setDescHover(true)}
          onMouseLeave={() => setDescHover(false)}
          onMouseMove={(e) => setCursor({ x: e.clientX, y: e.clientY })}
        >
          <SqlHighlight code={query} attrs={attrs} />
        </pre>
      ) : (
        <p className="h-44 p-4 text-xl text-white/65">Add a criterion to this set to generate a query.</p>
      )}
      <div className="px-4 pb-3">
        <EpsilonControl value={epsilon} onChange={onEpsilonChange} />
      </div>
      {result && (
        <div className="border-t border-white/10 p-4 overflow-x-auto">
          <table className="text-xl text-white/90">
            <thead>
              <tr className="text-left text-white/55">
                {result.groupLabel && <th className="pr-8 pb-1 font-semibold">{result.groupLabel}</th>}
                <th className="pr-8 pb-1 font-semibold">{compareToTruth ? `${result.valueLabel} (noisy)` : result.valueLabel}</th>
                {compareToTruth && <th className="pb-1 font-semibold">{`${result.valueLabel} (true)`}</th>}
              </tr>
            </thead>
            <tbody>
              {result.rows.map((r, i) => (
                <tr key={i} className="border-t border-white/5">
                  {result.groupLabel && <td className="pr-8 py-1">{r.group}</td>}
                  <td className="pr-8 py-1 font-mono">{fmt(r.value)}</td>
                  {compareToTruth && <td className="py-1 font-mono text-white/70">{fmt(r.trueValue)}</td>}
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
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
        <path d="M8 5v14l11-7L8 5z" fill="currentColor" opacity="0.95" />
      </svg>
    </span>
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
