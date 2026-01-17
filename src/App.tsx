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

import { useMemo, useState } from "react";
import LeftPanel, {
  MeasureKey,
  MeasureConfigState,
  UploadedDataset,
  CriteriaTriple,
  ModelConfigState,
} from "./components/LeftPanel";
import { BarGraphData } from "./components/InteractiveGraph";
import { Results } from "./types";
import { apiRun, apiExplain } from "./api";

/**
 * Maps measure keys to user-friendly display titles
 * @param k - Measure key
 * @returns User-friendly title for the measure
 */
function makeMeasureTitle(k: MeasureKey): string {
  switch (k) {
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
  // Dataset state
  const [dataset, setDataset] = useState<UploadedDataset | null>(null);
  
  // Fairness criteria (two sets for comparison)
  const [criteria1, setCriteria1] = useState<CriteriaTriple[]>([]);
  const [criteria2, setCriteria2] = useState<CriteriaTriple[]>([]);

  // Admin mode: when enabled, shows both noisy (with DP) and true (without DP) values
  const [compareToTruth, setCompareToTruth] = useState(false);

  // Model configuration: which models to verify and their privacy budgets
  const [models, setModels] = useState<ModelConfigState>({
    enabled: { random_forest: true, neural_network: true },
    epsilon: { random_forest: "1.0", neural_network: "1.0" },
  });

  // Measure configuration: which measures to calculate and their parameters
  const [measures, setMeasures] = useState<MeasureConfigState>({
    enabled: {
      mi_proxy_tvd: true,              // TVD-based unfairness measure
      repair_maxsat: true,             // Repair-based unfairness measure (interactive)
      tuple_contribution: true,        // Contribution-based unfairness measure
    },
    epsilon: {
      mi_proxy_tvd: "1.0",
      repair_maxsat: "1.0",
      tuple_contribution: "1.0",
    },
    tupleK: 200,                       // Number of top tuples for contribution measure
  });

  // Results from backend calculations
  const [results, setResults] = useState<Results | null>(null);
  
  // Track which operation is currently running
  const [isRunning, setIsRunning] = useState<"measures" | "models" | false>(false);

  // OpenAI API key for ChatGPT-powered explanations
  const [openaiApiKey, setOpenaiApiKey] = useState<string>("");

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
   * - Calls /api/run endpoint with measure configuration
   * - Updates results on success
   */
  const handleRunMeasures = async () => {
    if (isRunning) return;

    if (!dataset) throw new Error("Please upload a CSV dataset first.");
    if (criteria1.length === 0 || criteria2.length === 0)
      throw new Error("Please add at least one criterion to each set.");
    if (enabledMeasureKeys.length === 0) throw new Error("Please enable at least one measure.");

    // Validate eps per enabled measure
    const eps: Record<MeasureKey, number> = {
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

    setIsRunning("measures");
    try {
      const csv_text = await dataset.file.text();

      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: [], // no models for measures-only run
        measures: enabledMeasureKeys.map((k) => ({
          key: k,
          epsilon: eps[k],
          tuple_k: k === "tuple_contribution" ? measures.tupleK : undefined,
        })),
      };

      const data = (await apiRun(payload)) as Results;
      setResults(data);
    } finally {
      setIsRunning(false);
    }
  };

  const handleRunModels = async () => {
    if (isRunning) return;

    if (!dataset) throw new Error("Please upload a CSV dataset first.");
    if (criteria1.length === 0 || criteria2.length === 0)
      throw new Error("Please add at least one criterion to each set.");
    if (enabledModels.length === 0) throw new Error("Please enable at least one model.");

    // Validate epsilon for each enabled model
    const modelEps: Record<string, number> = {};
    for (const modelKey of enabledModels) {
      modelEps[modelKey] = validateEpsilon(
        modelKey === "random_forest" ? "Random Forest" : "Neural Network",
        models.epsilon[modelKey]
      );
    }

    setIsRunning("models");
    try {
      const csv_text = await dataset.file.text();

      // Build API request with model configuration only
      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: enabledModels,
        measures: [], // no measures for models-only run
      };

      const data = (await apiRun(payload)) as Results;
      setResults(data);
    } finally {
      setIsRunning(false);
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

    // If OpenAI API key is available, include it for ChatGPT-powered explanations
    if (openaiApiKey.trim() && dataset) {
      payload.openai_api_key = openaiApiKey;
      
      // Extract sample data rows from the dataset to pass as example tuples
      // In a full implementation, this would be actual problematic tuples from the measure calculation
      // For now, we extract the first 100 rows to represent problematic cases
      const unfairTuples: Record<string, any>[] = [];
      if (dataset.previewRows && dataset.previewRows.length > 0) {
        // Convert preview rows to objects with column names
        for (let i = 0; i < Math.min(dataset.previewRows.length, 5); i++) {
          const row: Record<string, any> = {};
          dataset.columns.forEach((col, idx) => {
            row[col] = dataset.previewRows[i]?.[idx] ?? '';
          });
          unfairTuples.push(row);
        }
      }
      
      if (unfairTuples.length > 0) {
        payload.unfair_tuples = unfairTuples;
      }
      
      // Provide criterion description based on the title
      if (title.includes("TVD") || title.includes("Mutual Information")) {
        payload.criterion_description = "Protected attributes should not depend on response outcomes";
      } else if (title.includes("Repair")) {
        payload.criterion_description = "Response outcome should not depend on protected attributes";
      } else if (title.includes("Contribution")) {
        payload.criterion_description = "Individual tuples should not disproportionately influence fairness outcomes";
      }
    }

    // Call explain endpoint with the selected bar data
    const res = await apiExplain(payload);

    return (res as any).explanation as string;
  };

  return (
    <div className="min-h-screen bg-aurora">
      <div className="min-h-screen bg-ink-950/70">
        {/* Header section */}
        <header className="px-6 py-6">
          <div className="mx-auto max-w-7xl">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h1 className="mt-2 text-3xl md:text-4xl font-extrabold tracking-tight text-white">
                  Measures for estimating unfairness under Differential Privacy
                </h1>
                <p className="mt-2 text-lg text-white/90 max-w-3xl">
                  Estimate and verify unfairness in your dataset.
                </p>
              </div>
              
              {/* OpenAI API Key Input */}
              <div className="flex flex-col gap-2 min-w-[320px]">
                <label className="text-sm font-semibold text-white/75">
                  OpenAI API Key (Optional)
                </label>
                <input
                  type="password"
                  placeholder="sk-..."
                  value={openaiApiKey}
                  onChange={(e) => setOpenaiApiKey(e.target.value)}
                  className="px-3 py-2 rounded-lg bg-white/10 border border-white/20 text-white placeholder:text-white/40 focus:outline-none focus:border-white/50 focus:bg-white/15 transition"
                />
                <p className="text-xs text-white/50">
                  Leave empty to use standard explanations. With key: AI-powered analysis.
                </p>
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
                isRunning={isRunning}
                results={results}
                onRunMeasures={async () => {
                  try {
                    await handleRunMeasures();
                  } catch (e: any) {
                    alert(e?.message ?? "Run failed");
                    setIsRunning(false);
                  }
                }}
                onRunModels={async () => {
                  try {
                    await handleRunModels();
                  } catch (e: any) {
                    alert(e?.message ?? "Run failed");
                    setIsRunning(false);
                  }
                }}
                onRequestExplanation={handleRequestExplanation}
              />
            </div>
          </div>
        </main>

        <footer className="px-6 pb-8" />
      </div>
    </div>
  );
}
