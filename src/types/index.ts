import type { BarGraphData } from "../components/InteractiveGraph";
import type { MeasureKey } from "../components/LeftPanel";

export type MeasureResult = {
  measureKey: MeasureKey;
  title: string;
  main: BarGraphData;
  verification: BarGraphData; // keep for backward compatibility (can still be used)
};

export type ModelResult = {
  modelKey: "random_forest" | "neural_network";
  title: string; // e.g. "Random Forest", "Neural Network"
  // One graph per enabled measure under this model:
  measures: Array<{
    measureKey: MeasureKey;
    title: string; // e.g. "Mutual Information Proxy (TVD)"
    data: BarGraphData;
  }>;
};

export type Results = {
  measures: MeasureResult[];
  notes: string[];
  models?: ModelResult[]; // present only if user selected ≥1 model
};
