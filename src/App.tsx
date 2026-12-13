/**
 * App.tsx - Main Application Component
 * 
 * This is the root component that orchestrates the entire application.
 * It manages global state for:
 * - Dataset upload and configuration
 * - Fairness criteria definition (two sets for comparison)
 * - Measure configuration (TVD-based, Repair-based, Contribution-based)
 * - Model verification configuration (Random Forest, Neural Network)
 * - Admin mode toggle (show ground truth values)
 * - Calculation results and running state
 * 
 * Responsibilities:
 * 1. Manage all application state
 * 2. Validate user inputs (epsilon values, criteria, etc.)
 * 3. Orchestrate API calls to backend
 * 4. Pass state and callbacks to child components
 * 5. Handle explanation requests from histograms
 */

import { useEffect, useMemo, useRef, useState } from "react";
import LeftPanel, {
  MeasureKey,
  MeasureConfigState,
  UploadedDataset,
  CriteriaTriple,
  ModelConfigState,
} from "./components/LeftPanel";
import { BarGraphData } from "./components/InteractiveGraph";
import ErrorModal from "./components/ErrorModal";
import { Results } from "./types";
import { apiRunStreaming, apiExplain } from "./api";

/**
 * Maps measure keys to user-friendly display titles
 * @param k - Measure key
 * @returns User-friendly title for the measure
 */
function makeMeasureTitle(k: MeasureKey): string {
  switch (k) {
    case "mutual_information_baseline":
      return "Mutual Information (baseline)";
    case "mi_proxy_tvd":
      return "TVD-based Unfairness";
    case "repair_maxsat":
      return "Repair-based Unfairness";
    case "tuple_contribution":
      return "Contribution-based Unfairness";
  }
}

/**
 * Validates epsilon (privacy budget) input
 * Ensures value is a positive number required for differential privacy
 * 
 * @param label - Field label for error messages
 * @param raw - Raw string input from user
 * @returns Parsed epsilon value as number
 * @throws Error if validation fails
 */
function validateEpsilon(label: string, raw: string): number {
  if (raw.trim().length === 0) {
    throw new Error(`${label}: ε is required (must be a positive number).`);
  }
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`${label}: ε must be a positive number.`);
  }
  return n;
}

/**
 * Main application component
 * 
 * State managed:
 * - dataset: Uploaded CSV file and its metadata
 * - criteria1, criteria2: Two sets of fairness criteria for comparison
 * - compareToTruth: Admin mode toggle (show ground truth values)
 * - measures: Configuration for unfairness measures
 * - models: Configuration for model verification
 * - results: Calculation results from backend
 * - isRunning: Current running operation ("measures", "models", or false)
 */
export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('dark');

  // Ensure portals (e.g., hint + explanation popovers rendered into document.body)
  // inherit the correct theme styling.
  useEffect(() => {
    if (typeof document === 'undefined') return;
    document.body.classList.remove('theme-dark', 'theme-light');
    document.body.classList.add(theme === 'dark' ? 'theme-dark' : 'theme-light');
  }, [theme]);

  // Dataset state
  const [dataset, setDataset] = useState<UploadedDataset | null>(null);
  
  // Fairness criteria (two sets for comparison)
  const [criteria1, setCriteria1] = useState<CriteriaTriple[]>([]);
  const [criteria2, setCriteria2] = useState<CriteriaTriple[]>([]);

  // Admin mode: when enabled, shows both noisy (with DP) and true (without DP) values
  const [compareToTruth, setCompareToTruth] = useState(true);

  // Model configuration: which models to verify and their privacy budgets
  const [models, setModels] = useState<ModelConfigState>({
    enabled: { random_forest: true, neural_network: true },
    // Default privacy budget (epsilon)
    epsilon: { random_forest: "1", neural_network: "1" },
    // Default number of DP repetitions to average over (std reported at the end)
    iterations: { random_forest: "5", neural_network: "5" },
  });

  // Measure configuration: which measures to calculate and their parameters
  const [measures, setMeasures] = useState<MeasureConfigState>({
    enabled: {
      mutual_information_baseline: true, // Optional MI baseline (reference)
      mi_proxy_tvd: true,              // TVD-based unfairness measure
      repair_maxsat: true,             // Repair-based unfairness measure (interactive)
      tuple_contribution: true,        // Contribution-based unfairness measure
    },
    epsilon: {
      // Default privacy budget (epsilon)
      mutual_information_baseline: "1",
      mi_proxy_tvd: "1",
      repair_maxsat: "1",
      tuple_contribution: "1",
    },
    iterations: {
      // Default number of DP repetitions to average over (std reported at the end)
      mutual_information_baseline: "5",
      mi_proxy_tvd: "5",
      repair_maxsat: "5",
      tuple_contribution: "5",
    },
    tupleK: 200,                       // Number of top tuples for contribution measure
  });

  // Results from backend calculations
  const [results, setResults] = useState<Results | null>(null);
  
  // Track which operations are currently running (measures and models can run concurrently)
  const [isRunning, setIsRunning] = useState<{ measures: boolean; models: boolean }>({
    measures: false,
    models: false,
  });

  // Error modal state
  const [error, setError] = useState<string | null>(null);

  // Abort controllers for cancelling runs (separate so measures and models can run concurrently)
  const abortControllerRef = useRef<AbortController | null>(null);
  const modelsAbortRef = useRef<AbortController | null>(null);

  // Memoized derived state: which measures are enabled
  const enabledMeasureKeys = useMemo(() => {
    return (Object.keys(measures.enabled) as MeasureKey[]).filter((k) => measures.enabled[k]);
  }, [measures.enabled]);

  // Memoized derived state: which models are enabled
  const enabledModels = useMemo(() => {
    return Object.entries(models.enabled)
      .filter(([, v]) => v)
      .map(([k]) => k as "random_forest" | "neural_network");
  }, [models.enabled]);

  // Check if we can run measures calculation
  const canRunMeasures =
    !!dataset && criteria1.length > 0 && criteria2.length > 0 && enabledMeasureKeys.length > 0;

  // Check if we can run model verification
  const canRunModels =
    !!dataset && criteria1.length > 0 && criteria2.length > 0 && enabledModels.length > 0;

  /**
   * Handles "Run Measures" button click
   * - Validates all inputs
   * - Calls /api/run endpoint with measure configuration (streaming)
   * - Updates results on success as they arrive
   */
  const handleRunMeasures = async () => {
    if (isRunning.measures) return;

    if (!dataset) throw new Error("Please upload a CSV dataset first.");
    if (criteria1.length === 0 || criteria2.length === 0)
      throw new Error("Please add at least one criterion to each set.");
    if (enabledMeasureKeys.length === 0) throw new Error("Please enable at least one measure.");

    // Validate eps per enabled measure
    const eps: Record<MeasureKey, number> = {
      mutual_information_baseline: 1,
      mi_proxy_tvd: 1,
      repair_maxsat: 1,
      tuple_contribution: 1,
    };
    for (const k of enabledMeasureKeys) {
      eps[k] = validateEpsilon(makeMeasureTitle(k), measures.epsilon[k]);
    }

    if (
      measures.enabled.tuple_contribution &&
      (!Number.isFinite(measures.tupleK) || measures.tupleK < 1)
    ) {
      throw new Error("k value must be at least 1.");
    }

    setIsRunning((prev) => ({ ...prev, measures: true }));
    
    // Create abort controller for this run
    abortControllerRef.current = new AbortController();
    
    try {
      const csv_text = await dataset.file.text();

      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: [], // no models for measures-only run
        measures: enabledMeasureKeys.map((k) => {
          const iters = Math.floor(Number(measures.iterations?.[k] ?? "5"));
          return {
            key: k,
            epsilon: eps[k],
            tuple_k: k === "tuple_contribution" ? measures.tupleK : undefined,
            iterations: Number.isFinite(iters) && iters >= 1 ? iters : 5,
          };
        }),
        dataset_filename: dataset.file.name,
      };

      // Use streaming API to get updates as measures complete
      await apiRunStreaming(
        payload,
        (partialResults: any) => {
          if (!partialResults.error) {
            // Preserve existing model results when running measures-only.
            setResults((prev) => {
              const next = partialResults as Results;
              return {
                measures: next.measures ?? prev?.measures ?? [],
                models: prev?.models ?? next.models ?? [],
                notes: next.notes ?? prev?.notes ?? [],
              } as Results;
            });
          }
        },
        abortControllerRef.current.signal
      );
    } finally {
      setIsRunning((prev) => ({ ...prev, measures: false }));
      abortControllerRef.current = null;
    }
  };

  /**
   * Handles stopping a running computation
   * Aborts the fetch and freezes current results
   */
  const handleStopMeasures = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      setIsRunning((prev) => ({ ...prev, measures: false }));
      abortControllerRef.current = null;
    }
  };

  const handleRunModels = async () => {
    // Allow running models while measures are running; only block if models are already running.
    if (isRunning.models) return;

    if (!dataset) throw new Error("Please upload a CSV dataset first.");
    if (criteria1.length === 0 || criteria2.length === 0)
      throw new Error("Please add at least one criterion to each set.");
    if (enabledModels.length === 0) throw new Error("Please enable at least one model.");

    // Validate epsilon and iterations for each enabled model
    const modelEps: Record<string, number> = {};
    const modelIterations: Record<string, number> = {};
    for (const modelKey of enabledModels) {
      const label = modelKey === "random_forest" ? "Random Forest" : "Neural Network";
      modelEps[modelKey] = validateEpsilon(label, models.epsilon[modelKey]);
      const iters = Math.floor(Number(models.iterations?.[modelKey] ?? "5"));
      modelIterations[modelKey] = Number.isFinite(iters) && iters >= 1 ? iters : 5;
    }

    setIsRunning((prev) => ({ ...prev, models: true }));

    // Create abort controller for this run (independent of the measures run).
    modelsAbortRef.current = new AbortController();

    try {
      const csv_text = await dataset.file.text();

      // Build API request with model configuration only
      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: enabledModels,
        model_eps: modelEps,
        model_iterations: modelIterations,
        measures: [], // no measures for models-only run
        dataset_filename: dataset.file.name,
      };

      // Stream intermediate averages (like repair); preserve existing measure results.
      await apiRunStreaming(
        payload,
        (partial: any) => {
          if (partial?.error) return;
          const next = partial as Results;
          setResults((prev) => ({
            measures: prev?.measures ?? next.measures ?? [],
            models: next.models ?? prev?.models ?? [],
            notes: next.notes ?? prev?.notes ?? [],
          } as Results));
        },
        modelsAbortRef.current.signal
      );
    } finally {
      setIsRunning((prev) => ({ ...prev, models: false }));
      modelsAbortRef.current = null;
    }
  };

  /**
   * Handles stopping a running model verification
   * Aborts the fetch and freezes current results
   */
  const handleStopModels = () => {
    if (modelsAbortRef.current) {
      modelsAbortRef.current.abort();
      setIsRunning((prev) => ({ ...prev, models: false }));
      modelsAbortRef.current = null;
    }
  };

  /**
   * Handles explanation requests when user clicks on a histogram bar
   * - Calls /api/explain endpoint with bar data
   * - Returns explanation text for the modal
   */
  const handleRequestExplanation = async (
    graphData: BarGraphData,
    title: string,
    barIndex: number
  ) => {
    const label = graphData.categories?.[barIndex] ?? `bar ${barIndex + 1}`;
    const value = graphData.values?.[barIndex] ?? 0;
    const truthValue =
      compareToTruth && graphData.trueValues ? graphData.trueValues[barIndex] : undefined;

    // Prepare explanation request payload
    const payload: any = {
      title: `${title} — ${label}`,
      labels: [label],
      values: [value],
      truth_values: typeof truthValue === 'number' ? [truthValue] : undefined,
    };

    // Include the exact criteria set used for this bar so the backend can populate the LLM prompt.
    payload.criteria_set = (barIndex === 0 ? criteria1 : criteria2).map((t: any) => (t.c ? [t.a, t.b, t.c] : [t.a, t.b]));


    // Do NOT require an API key on the frontend.
    // The backend reads GEMINI_API_KEY from backend/.env or the process environment.

    // Differentially private release context: every bar of this chart with the exact std of
    // its DP noise, the budget it was spent at, and the dataset's dimensions. All of it is
    // already on screen, so it discloses nothing beyond running the measure -- which is what
    // makes it safe to send with admin mode off, where it is the whole payload.
    payload.all_bars = (graphData.categories ?? []).map((cat, i) => ({
      label: cat,
      value: graphData.values?.[i] ?? 0,
      std: graphData.stdValues?.[i] ?? null,
    }));
    const epsKey = (
      title.includes('Repair') ? 'repair_maxsat'
      : title.includes('Contribution') ? 'tuple_contribution'
      : title.includes('TVD') ? 'mi_proxy_tvd'
      : title.includes('Mutual Information') ? 'mutual_information_baseline'
      : null
    ) as keyof MeasureConfigState['epsilon'] | null;
    const eps = epsKey ? Number(measures.epsilon[epsKey]) : NaN;
    if (Number.isFinite(eps)) payload.epsilon = eps;
    if (dataset) {
      payload.row_count = dataset.rowCount;
      payload.column_count = dataset.columns.length;
    }

    // Example tuples are exact records, not a DP release: sending them is only defensible in
    // admin mode, which already puts non-private ground truth on screen. With admin mode off
    // the backend falls back to explaining from payload.all_bars above, so the histogram stays
    // explainable without any record leaving the browser.
    if (compareToTruth && dataset?.previewRows && dataset.previewRows.length > 0) {
      const unfairTuples: Record<string, any>[] = [];
      for (let i = 0; i < Math.min(dataset.previewRows.length, 500); i++) {
        const row: Record<string, any> = {};
        dataset.columns.forEach((col, idx) => {
          row[col] = dataset.previewRows[i]?.[idx] ?? '';
        });
        unfairTuples.push(row);
      }
      if (unfairTuples.length > 0) payload.unfair_tuples = unfairTuples;
    }

    // Provide measure key & criterion description based on the measure title
    if (title.includes('Repair')) payload.measure_key = 'repair_maxsat';
    else if (title.includes('Contribution')) payload.measure_key = 'tuple_contribution';
    else if (title.includes('TVD') || title.includes('Mutual Information')) payload.measure_key = 'mi_proxy_tvd';

    // Provide criterion description based on the measure title
    if (title.includes('TVD') || title.includes('Mutual Information')) {
      payload.criterion_description = 'Protected attributes should not depend on response outcomes';
    } else if (title.includes('Repair')) {
      payload.criterion_description = 'Response outcome should not depend on protected attributes';
    } else if (title.includes('Contribution')) {
      payload.criterion_description = 'Individual tuples should not disproportionately influence fairness outcomes';
    }

    // Call explain endpoint with the selected bar data.
    // If the backend call fails (network/CORS/500), fall back to a local explanation
    // so the UI never shows a generic "could not generate" message.
    try {
      const res = await apiExplain(payload);
      return (res as any).explanation as string;
    } catch (e: any) {
      const which = barIndex === 0 ? 'Criteria set 1 (left half)' : 'Criteria set 2 (right half)';
      const parts: string[] = [];
      parts.push(`You clicked ${which}.`);
      parts.push('');
      parts.push(
        `This histogram is showing the unfairness score for that criteria set (≈ ${value.toFixed(3)}).`
      );
      if (typeof truthValue === 'number') {
        parts.push(`Ground-truth (non-private) value for this bar is ≈ ${truthValue.toFixed(3)}.`);
      }
      parts.push('');
      parts.push(
        'If you provided an OpenAI API key, the app will normally use Gemini to explain *why* this bar is high based on the tuples that contribute to unfairness.'
      );
      const msg = typeof e?.message === 'string' ? e.message : String(e);
      parts.push(`\n(Explanation service error: ${msg})`);
      return parts.join('\n');
    }
  };

  return (
    <div className={theme === 'dark' ? 'theme-dark' : 'theme-light'}>
      <div className={theme === 'dark' ? 'min-h-screen bg-aurora' : 'min-h-screen bg-slate-100'}>
        <div className={theme === 'dark' ? 'min-h-screen bg-ink-950/70' : 'min-h-screen bg-white'}>
        {/* Header section */}
        <header className="px-6 py-6">
          <div className="mx-auto max-w-7xl">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h1 className="mt-2 text-2xl md:text-3xl font-extrabold tracking-tight">
                  <span className="brand-gradient">EquiPriv</span>
                  <span className={theme === 'dark' ? 'text-white' : 'text-slate-900'}>
                    : Measures for estimating unfairness under Differential Privacy
                  </span>
                </h1>
                <p
                  className={
                    'mt-2 text-2xl w-full text-justify ' +
                    (theme === 'dark' ? 'text-white/90' : 'text-slate-700')
                  }
                >
                  <span className="text-white/65 text-justify block w-full">Estimate and verify unfairness in your dataset. Upload a dataset, define criteria, select measures and models, then run to see the results.</span>
                </p>
              </div>

              {/* Theme toggle switch */}
              <div className="flex items-start justify-end">
                <button
                  type="button"
                  aria-label="Toggle light or dark theme"
                  onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
                  className={
                    'inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xl font-semibold whitespace-nowrap transition ' +
                    (theme === 'dark'
                      ? 'border-white/20 bg-white/5 text-white hover:bg-white/10'
                      : 'border-slate-300 bg-white text-slate-900 shadow-sm hover:bg-slate-50')
                  }
                >
                  <div className="relative inline-flex h-5 w-11 items-center rounded-full bg-black/20">
                    <span
                      className={
                        'inline-block h-4 w-4 rounded-full bg-white shadow transform transition-transform duration-200 ' +
                        (theme === 'light' ? 'translate-x-6' : 'translate-x-1')
                      }
                    />
                  </div>
                  <span className="hidden md:inline text-2xl font-semibold whitespace-nowrap">
                    {theme === 'dark' ? 'Dark mode' : 'Light mode'}
                  </span>
                </button>
              </div>
            </div>
          </div>
        </header>

        {/* Main content */}
        <main className="px-6 pb-10">
          <div className="mx-auto max-w-7xl">
            <div>
              {/* Left panel contains all configuration UI and results display */}
              <LeftPanel
                dataset={dataset}
                setDataset={setDataset}
                criteria1={criteria1}
                setCriteria1={setCriteria1}
                criteria2={criteria2}
                setCriteria2={setCriteria2}
                measures={measures}
                setMeasures={setMeasures}
                compareToTruth={compareToTruth}
                setCompareToTruth={setCompareToTruth}
                models={models}
                setModels={setModels}
                canRunMeasures={canRunMeasures}
                canRunModels={canRunModels}
                runningMeasures={isRunning.measures}
                runningModels={isRunning.models}
                results={results}
                onRunMeasures={async () => {
                  try {
                    await handleRunMeasures();
                  } catch (e: any) {
                    setError(e?.message ?? "Run failed");
                    setIsRunning((prev) => ({ ...prev, measures: false }));
                  }
                }}
                onStopMeasures={handleStopMeasures}
                onRunModels={async () => {
                  try {
                    await handleRunModels();
                  } catch (e: any) {
                    setError(e?.message ?? "Run failed");
                    setIsRunning((prev) => ({ ...prev, models: false }));
                  }
                }}
                onStopModels={handleStopModels}
                onRequestExplanation={handleRequestExplanation}
                onClearResults={() => setResults(null)}
              />
            </div>
          </div>
        </main>

        <footer className="px-6 pb-8" />

        {/* Error Modal */}
        <ErrorModal
          isOpen={error !== null}
          message={error ?? undefined}
          onClose={() => setError(null)}
        />
        </div>
      </div>
    </div>
  );
}
