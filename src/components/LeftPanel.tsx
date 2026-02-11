import { useEffect, useMemo, useRef, useState } from 'react';
import { Plus, Upload, HelpCircle, ChevronDown, ChevronRight } from 'lucide-react';
import Tooltip from './Tooltip';
import InteractiveGraph, { BarGraphData } from './InteractiveGraph';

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
  tupleK: number;
};

export type ModelKey = 'random_forest' | 'neural_network';

export type ModelConfigState = {
  enabled: Record<ModelKey, boolean>;
  epsilon: Record<ModelKey, string>; // validated 0..10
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
}: {
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className="mt-3 pt-3 border-t border-white/10 flex items-center justify-between gap-3">
      <div className="flex items-center gap-2">
        <span className="text-xl font-semibold text-white"><span className="text-white/65">Privacy budget ε</span></span>
        <Tooltip label="Privacy budget (ε) is a parameter in differential privacy that controls the trade-off between privacy and accuracy. Smaller ε means stronger privacy protection, larger ε allows more accurate computations.">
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
        className="w-40 px-3 py-2 rounded-xl bg-slate-900/40 border border-white/10 text-white placeholder:text-white/40 focus:outline-none focus:ring-2 focus:ring-aurora-500/60 text-xl"
      />
    </div>
  );
}

const selectClass =
  'criteria-select px-3 py-2 rounded-xl bg-slate-900/70 text-white border border-white/20 text-lg ' +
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

  const columns = dataset?.columns ?? [];
  const [c1Draft, setC1Draft] = useState<CriteriaTriple>({ a: '', b: '', c: '' });
  const [c2Draft, setC2Draft] = useState<CriteriaTriple>({ a: '', b: '', c: '' });

  const criteria1Text = useMemo(() => formatCriteriaList(criteria1), [criteria1]);
  const criteria2Text = useMemo(() => formatCriteriaList(criteria2), [criteria2]);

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
        <label className="label text-3xl font-extrabold text-white">Dataset</label>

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
                    epsilon: { mutual_information_baseline: "10", mi_proxy_tvd: "10", repair_maxsat: "10", tuple_contribution: "10" },
                    tupleK: 200,
                  });
                  setModels({
                    enabled: { random_forest: true, neural_network: true },
                    epsilon: { random_forest: "10", neural_network: "10" },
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

                <button
                  type="button"
                  className="ml-auto btn-secondary"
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

                <button
                  type="button"
                  className="ml-auto btn-secondary"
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
              <div className="mt-3 pt-3 border-t border-white/10 flex items-center justify-between gap-3">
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
            )}

            {measures.enabled.tuple_contribution && (
              <EpsilonControl
                value={measures.epsilon.tuple_contribution}
                onChange={(v) => setMeasures({ ...measures, epsilon: { ...measures.epsilon, tuple_contribution: v } })}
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
          <div className="mt-4 flex flex-nowrap gap-2 overflow-x-auto">
            {[...results.measures]
              .sort((a, b) => {
                // Mutual Information should be displayed leftmost.
                const ak = a.measureKey === 'mutual_information_baseline' ? -1 : 0;
                const bk = b.measureKey === 'mutual_information_baseline' ? -1 : 0;
                if (ak !== bk) return ak - bk;
                return a.title.localeCompare(b.title);
              })
              .map((m) => (
              <div key={m.measureKey} className="flex-1 basis-0 min-w-[260px]">
                <InteractiveGraph
                  title={m.title}
                  data={m.main}
                  showGroundTruth={compareToTruth}
                  onRequestExplanation={compareToTruth ? onRequestExplanation : undefined}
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
                <LegendItem colorClass="bg-sky-400/70" label="Noisy (Criteria set 1)" />
                <LegendItem colorClass="bg-fuchsia-600/70" label="True (Criteria set 2)" />
                <LegendItem colorClass="bg-fuchsia-400/70" label="Noisy (Criteria set 2)" />
              </div>
            </div>
          )}
        </div>
      )}

      <div className="divider" />

      {/* Models */}
      <div className="mt-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h3 className="text-3xl font-extrabold text-white">Machine Learning Models</h3>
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
              />
            )}
          </div>
          </div>
        )}
      </div>

      {/* Run Models button */}
      {!collapseModels && (
        <div className="mt-6">
          <button
            type="button"
            className="btn-run-models w-full"
            disabled={!canRunModels || runningModels}
            onClick={onRunModels}
            title={!canRunModels ? 'Upload dataset, add criteria, and enable at least one model' : undefined}
          >
            <PlayIcon spinning={runningModels} />
            {runningModels ? 'Running Models…' : 'Run Models'}
          </button>
          {!canRunModels && (
            <p className="mt-2 text-base text-white/55">
              Tip: upload a CSV, add at least one criterion to each set, and enable at least one model.
            </p>
          )}
        </div>
      )}

      {/* Models Results */}
      {results && results.models && results.models.length > 0 && (
        <div className="mt-6">
          {/* Model histograms, styled exactly like measure histograms */}
          <div className="mt-4 flex flex-nowrap gap-2 overflow-x-auto justify-center">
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
                <LegendItem colorClass="bg-emerald-400/70" label="Noisy (Criteria set 1)" />
                <LegendItem colorClass="bg-orange-600/70" label="True (Criteria set 2)" />
                <LegendItem colorClass="bg-orange-400/70" label="Noisy (Criteria set 2)" />
              </div>
            </div>
          )}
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

function LegendItem({ colorClass, label }: { colorClass: string; label: string }) {
  return (
    <div className="flex items-center gap-2">
      <div className={`w-5 h-5 rounded ${colorClass}`} />
      <span className="text-xl md:text-2xl text-white/85">{label}</span>
    </div>
  );
}
