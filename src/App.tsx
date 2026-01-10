import { useMemo, useState } from "react";
import LeftPanel, {
  MeasureKey,
  MeasureConfigState,
  UploadedDataset,
  CriteriaTriple,
  ModelConfigState,
} from "./components/LeftPanel";
import InteractiveGraph, { BarGraphData } from "./components/InteractiveGraph";
import { Results } from "./types";
import { apiRun, apiExplain } from "./api";

function makeMeasureTitle(k: MeasureKey): string {
  switch (k) {
    case "mi_proxy_tvd":
      return "Mutual Information Proxy (TVD)";
    case "repair_maxsat":
      return "Repair MaxSAT Proxy";
    case "tuple_contribution":
      return "Tuple Contribution";
  }
}

function validateEpsilon(label: string, raw: string): number {
  if (raw.trim().length === 0) {
    throw new Error(`${label}: ε is required (0..10).`);
  }
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 0 || n > 10) {
    throw new Error(`${label}: ε must be a number between 0 and 10.`);
  }
  return n;
}

export default function App() {
  const [dataset, setDataset] = useState<UploadedDataset | null>(null);
  const [criteria1, setCriteria1] = useState<CriteriaTriple[]>([]);
  const [criteria2, setCriteria2] = useState<CriteriaTriple[]>([]);

  const [compareToTruth, setCompareToTruth] = useState(false);

  const [models, setModels] = useState<ModelConfigState>({
    enabled: { random_forest: true, neural_network: true },
  });

  const [measures, setMeasures] = useState<MeasureConfigState>({
    enabled: {
      mi_proxy_tvd: true,
      repair_maxsat: true,
      tuple_contribution: true,
    },
    epsilon: {
      mi_proxy_tvd: "1.0",
      repair_maxsat: "1.0",
      tuple_contribution: "1.0",
    },
    tupleK: 200,
  });

  const [results, setResults] = useState<Results | null>(null);
  const [isRunning, setIsRunning] = useState(false);

  const enabledMeasureKeys = useMemo(() => {
    return (Object.keys(measures.enabled) as MeasureKey[]).filter((k) => measures.enabled[k]);
  }, [measures.enabled]);

  const enabledModels = useMemo(() => {
    return Object.entries(models.enabled)
      .filter(([, v]) => v)
      .map(([k]) => k as "random_forest" | "neural_network");
  }, [models.enabled]);

  const anyModelSelected = useMemo(() => enabledModels.length > 0, [enabledModels]);

  const selectedModelNames = useMemo(() => {
    return Object.entries(models.enabled)
      .filter(([, v]) => v)
      .map(([k]) => (k === "random_forest" ? "Random Forest" : "Neural Network"))
      .join(", ");
  }, [models.enabled]);

  const canRun =
    !!dataset && criteria1.length > 0 && criteria2.length > 0 && enabledMeasureKeys.length > 0;

  const handleRun = async () => {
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

    setIsRunning(true);
    try {
      const csv_text = await dataset.file.text();

      const payload = {
        csv_text,
        criteria1,
        criteria2,
        compare_to_truth: compareToTruth,
        models: enabledModels, // optional: can be []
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

  const handleRequestExplanation = async (graphData: BarGraphData, title: string) => {
    const res = await apiExplain({
      title,
      labels: graphData.categories,
      values: graphData.values,
      truth_values: graphData.trueValues ?? null,
    });
    return String((res as any)?.explanation ?? "No explanation available.");
  };

  return (
    <div className="min-h-screen bg-aurora">
      <div className="min-h-screen bg-ink-950/70">
        <header className="px-6 py-6">
          <div className="mx-auto max-w-7xl flex items-center justify-between gap-4">
            <div>
              <h1 className="mt-2 text-3xl md:text-4xl font-extrabold tracking-tight text-white">
                Measures for estimating unfairness under Differential Privacy
              </h1>
              <p className="mt-2 text-sm text-white max-w-3xl">
                Estimate and verify unfairness in your dataset.
              </p>
            </div>
          </div>
        </header>

        <main className="px-6 pb-10">
          <div className="mx-auto max-w-7xl grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-5">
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
                canRun={canRun}
                isRunning={isRunning}
                onRun={async () => {
                  try {
                    await handleRun();
                  } catch (e: any) {
                    alert(e?.message ?? "Run failed");
                    setIsRunning(false);
                  }
                }}
              />
            </div>

            <div className="lg:col-span-7 space-y-6">
              {!results ? (
                <div className="glass-card p-8">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <h2 className="text-2xl font-extrabold text-white">Results</h2>
                      <p className="mt-1 text-sm text-white">
                        Histograms of the added measures and models of the chosen criteria sets.
                      </p>
                    </div>
                    <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-semibold text-white whitespace-nowrap">
                      Hold any graph for 5s for an explanation
                    </div>
                  </div>

                  <div className="mt-4 h-px bg-white/10" />

                  <div className="mt-6 rounded-2xl border border-white/10 bg-white/5 p-6">
                    <div className="text-sm text-white/70">Getting started</div>
                    <ol className="mt-3 space-y-2 text-sm text-white/60 list-decimal list-inside">
                      <li>Upload a CSV dataset (drag & drop works).</li>
                      <li>Add criteria to both sets.</li>
                      <li>Enable measures and set ε values.</li>
                      <li>Click Run to generate histograms.</li>
                    </ol>
                    <div className="mt-4 text-sm text-white/60">
                      Your results will appear here after you click{" "}
                      <span className="text-white font-bold">Run</span>.
                    </div>
                  </div>
                </div>
              ) : (
                <div className="space-y-6">
                  <div className="glass-card p-6">
                    <div className="flex items-start justify-between gap-4">
                      <div>
                        <h2 className="text-2xl font-extrabold text-white">Results</h2>
                        <p className="mt-1 text-sm text-white">
                          Histograms of the added measures and models of the chosen criteria sets.
                        </p>
                      </div>
                      <div className="flex flex-col items-end gap-2">
                        <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-semibold text-white whitespace-nowrap">
                          Hold any graph for 5s for an explanation
                        </div>
                        <div className="pill">
                          Models: {selectedModelNames.length ? selectedModelNames : "None selected"}
                        </div>
                      </div>
                    </div>

                    <div className="mt-4 grid gap-3">
                      {results.notes.map((n, i) => (
                        <div
                          key={i}
                          className="rounded-xl border border-white/10 bg-white/5 px-4 py-2 text-sm text-white"
                        >
                          {n}
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-5">
                    {results.measures.map((m) => (
                      <InteractiveGraph
                        key={m.measureKey}
                        title={m.title}
                        data={m.main}
                        showGroundTruth={compareToTruth}
                        onRequestExplanation={handleRequestExplanation}
                      />
                    ))}
                  </div>

                  {/* Models section: show only if user selected >= 1 model AND backend returned per-model graphs */}
                  {anyModelSelected && results.models && results.models.length > 0 && (
                    <div className="glass-card p-6">
                      <h3 className="text-xl font-extrabold text-white">Models</h3>
                      <p className="mt-1 text-sm text-white/60">
                        Verification histograms per selected model.
                      </p>

                      <div className="mt-5 space-y-6">
                        {results.models.map((modelBlock) => (
                          <div
                            key={modelBlock.modelKey}
                            className="rounded-2xl border border-white/10 bg-white/5 p-5"
                          >
                            <div className="text-lg font-extrabold text-white">
                              {modelBlock.title}
                            </div>

                            <div className="mt-4 space-y-5">
                              {modelBlock.measures.map((mm) => (
                                <InteractiveGraph
                                  key={`${modelBlock.modelKey}-${mm.measureKey}`}
                                  title={mm.title}
                                  data={mm.data}
                                  showGroundTruth={compareToTruth}
                                  onRequestExplanation={handleRequestExplanation}
                                />
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </main>

        <footer className="px-6 pb-8" />
      </div>
    </div>
  );
}
