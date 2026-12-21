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

import { useEffect, useRef, useState } from "react";
import LeftPanel, {
  MeasureKey,
  MeasureConfigState,
  AppConfigState,
  UploadedDataset,
  CriteriaTriple,
  ModelConfigState,
} from "./components/LeftPanel";
import { BarGraphData } from "./components/InteractiveGraph";
import ErrorModal from "./components/ErrorModal";
import Logo from "./components/Logo";
import { Results } from "./types";
import { apiRunStreaming, apiExplainStreaming } from "./api";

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

  // The one privacy budget and repetition count. Every private step draws on
  // these: the selected measure, the selected model, the aggregate queries, and
  // the DPXPlain explanations.
  const [config, setConfig] = useState<AppConfigState>({
    epsilon: "1",
    iterations: "5",
  });

  // Exactly one model is verified at a time.
  const [models, setModels] = useState<ModelConfigState>({
    selected: "random_forest",
  });

  // Exactly one measure is estimated at a time.
  const [measures, setMeasures] = useState<MeasureConfigState>({
    selected: "mi_proxy_tvd",
    tupleK: 200, // Number of top tuples for the contribution measure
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

  // Check if we can run the measure calculation
  const canRunMeasures = !!dataset && criteria1.length > 0 && criteria2.length > 0;

  // Check if we can run model verification
  const canRunModels = !!dataset && criteria1.length > 0 && criteria2.length > 0;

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

    const key = measures.selected;
    const eps = validateEpsilon(makeMeasureTitle(key), config.epsilon);
    const iters = Math.floor(Number(config.iterations));
    const iterations = Number.isFinite(iters) && iters >= 1 ? iters : 5;

    if (key === "tuple_contribution" && (!Number.isFinite(measures.tupleK) || measures.tupleK < 1)) {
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
        measures: [
          {
            key,
            epsilon: eps,
            tuple_k: key === "tuple_contribution" ? measures.tupleK : undefined,
            iterations,
          },
        ],
        dataset_filename: dataset.file.name,
      };

      // Use streaming API to get updates as the measure progresses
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

    const modelKey = models.selected;
    const label = modelKey === "random_forest" ? "Random Forest" : "Neural Network";
    const eps = validateEpsilon(label, config.epsilon);
    const iters = Math.floor(Number(config.iterations));
    const iterations = Number.isFinite(iters) && iters >= 1 ? iters : 5;

    setIsRunning((prev) => ({ ...prev, models: true }));

    // Create abort controller for this run (independent of the measures run).
    modelsAbortRef.current = new AbortController();

    try {
      const csv_text = await dataset.file.text();

      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: [modelKey],
        model_eps: { [modelKey]: eps },
        model_iterations: { [modelKey]: iterations },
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
   * Handles explanation requests when the user clicks a histogram.
   *
   * Runs adapted DPXPlain on the backend: Phase 2 reuses the released scores to
   * say whether the gap on screen survives the DP noise, then Phase 3 spends the
   * central budget to name the attribute values that drive it. Nothing about an
   * individual record leaves the machine -- the only things released are the
   * noisy influences, the rank bounds, and intervals around them.
   *
   * The bar that was clicked does not change the question: DPXPlain explains the
   * *comparison* between the two criteria sets, so either half asks the same
   * thing.
   */
  const handleRequestExplanation = async (
    graphData: BarGraphData,
    title: string,
    _barIndex: number,
    onProgress?: (done: number, total: number) => void,
    signal?: AbortSignal
  ) => {
    const values = graphData.values ?? [];
    if (values.length < 2) {
      throw new Error("Run the measure first \u2014 an explanation needs both released scores.");
    }

    // Explain the result that is on screen, not whatever the selector happens to
    // say now. The two drift apart the moment the user picks a different measure
    // or edits \u03b5 without re-running: the histogram still shows the old run, and
    // reading the live controls here would explain a measure the user is not
    // looking at -- at worst switching a finished TVD result for a Repair run
    // that takes hours.
    const row =
      results?.measures?.find((m: any) => m.title === title) ?? results?.measures?.[0];
    const key: MeasureKey = row?.measureKey ?? measures.selected;

    // The explanation spends the budget set in Configuration. The released
    // scores it explains (and their noise, for Phase 2) still come from the run
    // on screen; only the new Phase-3 releases use this budget. Falls back to the
    // run's budget if the field is empty or invalid.
    const cfgEps = Number(config.epsilon);
    const runEps = Number(row?.epsilon);
    const eps = Number.isFinite(cfgEps) && cfgEps > 0 ? cfgEps : runEps;
    if (!Number.isFinite(eps) || eps <= 0) {
      throw new Error("Set a positive privacy budget \u03b5 in Configuration before asking for an explanation.");
    }

    const payload: any = {
      measure_key: key,
      criteria1,
      criteria2,
      values: [values[0] ?? 0, values[1] ?? 0],
      stds: graphData.stdValues ?? null,
      epsilon: eps,
      k: 1,
      gamma: 0.95,
      tuple_k: key === "tuple_contribution" ? measures.tupleK : undefined,
      // Admin mode, same flag the measure run and the queries use. It adds the
      // true group means and influences beside the released ones.
      compare_to_truth: compareToTruth,
      // The values on screen are means of this many releases (Phase 2 needs it).
      runs: Math.max(1, Number(graphData.runs ?? row?.main?.runs ?? 1) || 1),
    };

    return (await apiExplainStreaming(payload, onProgress, signal)) as any;
  };

  return (
    <div className={theme === 'dark' ? 'theme-dark' : 'theme-light'}>
      <div className={theme === 'dark' ? 'min-h-screen bg-aurora' : 'min-h-screen bg-slate-100'}>
        <div className={theme === 'dark' ? 'min-h-screen bg-ink-950/70' : 'min-h-screen page-light'}>
        {/* Header section */}
        <header className="px-6 py-6">
          <div className="mx-auto max-w-7xl">
            <div className="flex items-start justify-between gap-4">
              <div className="flex items-center gap-4">
                <Logo
                  size={64}
                  isLight={theme === 'light'}
                  className="shrink-0 drop-shadow-[0_6px_16px_rgba(139,92,246,0.30)]"
                />
                <h1 className="text-3xl md:text-5xl font-extrabold tracking-tight">
                  <span className="brand-gradient">EquiPriv</span>
                  <span className={theme === 'dark' ? 'text-white' : 'text-slate-900'}>
                    : Measures for estimating unfairness under Differential Privacy
                  </span>
                </h1>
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
                config={config}
                setConfig={setConfig}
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
