/**
 * lib/types.ts - Shared types
 *
 * These used to be spread across LeftPanel.tsx and InteractiveGraph.tsx, which were the two
 * components everything else imported from. The sheet layout has no single "left panel" and no
 * histogram, so the types live on their own and the components import them.
 */

export type UploadedDataset = {
  file: File;
  columns: string[];
  rowCount: number; // excludes header
  previewRows: string[][]; // up to 5 rows
};

export type CriteriaTriple = { a: string; b: string; c?: string };

export type MeasureKey =
  | 'mi_proxy_tvd'
  | 'repair_maxsat'
  | 'tuple_contribution'
  | 'mutual_information_baseline';

export type ModelKey = 'random_forest' | 'neural_network';

/** Everything the estimates can be checked against: the two models, and the aggregate queries. */
export type VerifyKey = ModelKey | 'queries';

/**
 * The one place the privacy budget and the repetition count are set.
 *
 * Every differentially private step in the app draws from these: the measures, the models, the
 * aggregate queries, and the DPXPlain explanations. Keeping a single epsilon on screen is what
 * makes the privacy-accuracy trade-off legible -- with a budget per component, the curve shown
 * beside a measure would be anchored to a number the user had to go hunting for. In the sheet
 * the configuration box and the slider under the chart are two views of that same number.
 */
export type AppConfigState = {
  epsilon: string; // validated positive
  iterations: string; // DP repetitions to average over (default 5)
};

export type MeasureConfigState = {
  selected: MeasureKey; // exactly one measure runs at a time
  tupleK: number;
};

export type ModelConfigState = {
  selected: ModelKey; // exactly one model runs at a time
};

/**
 * Bar graph data structure containing categories and their values.
 * When admin mode is enabled, includes both noisy (with DP) and true (without DP) values.
 *
 * The sheet draws `values` as the two weights of the scale, `stdValues` as the quiet grey
 * std beside each value, and `trueValues` in the "true" columns in admin mode.
 */
export interface BarGraphData {
  categories: string[];      // Category labels (e.g., "Criteria set 1", "Criteria set 2")
  values: number[];          // Noisy values (with differential privacy)
  trueValues?: number[];     // Ground truth values (only in admin mode)
  stdValues?: (number | null)[]; // Std of the DP noise per bar
  runs?: number;             // How many releases each value averages (for the explanation's Phase 2)
  // Mean |release - truth| over the DP repetitions, with the observed range. Needs the
  // non-private value, so admin mode only.
  measuredError?: { mean: number[]; min: number[]; max: number[]; runs: number } | null;
}

export type WeighingKey = MeasureKey | VerifyKey;

/**
 * One finished (or streaming) run, as the scale and the table beside it show it. It carries the
 * budget and the criteria it was computed with, because both can be edited afterwards and the
 * error curve and the explanation have to stay anchored to the run they describe.
 */
export type Weighing = {
  key: WeighingKey;
  kind: 'measure' | 'task';
  data: BarGraphData;
  eps: number;
  runs: number;
  criteria: [CriteriaTriple[], CriteriaTriple[]];
  /** Dataset and criteria. Only runs that share them can stand in the same table. */
  sig: string;
};

/**
 * One row of the DPXPlain explanation table: a predicate and a confidence interval for its
 * relative influence on the gap. Definition 4.11 of the paper is a 5-tuple -- it also carries a
 * CI for the predicate's rank among all candidates -- but that one is not released here; see
 * backend/dpxplain.py.
 */
export interface DpExplanationRow {
  predicate: string;
  attribute: string;
  value: string;
  influenceCI: [number, number];
  relInfluenceCI: [number, number] | null;
  /** Admin mode only: the influence before noise, for comparison. */
  trueRelInfluence?: number | null;
  /** Predicates selecting exactly the same rows, merged before scoring so they cannot take a
   *  second slot in the top-k for the same group. */
  aliases?: string[];
  /** `attr = value` with the value decoded through the dataset's codebook, so the table reads
   *  `race = African-American` rather than `race = 0`. */
  label?: string;
  /** The share of the gap this group accounts for, as a gamma-confidence interval. 1 is all of
   *  it. This is what the explanation table shows; for a normalised measure it also undoes the
   *  |D_-p|/(|D|+1) scaling, so the share is stated literally. */
  shareCI?: [number, number] | null;
  /** Admin mode: the same share before noise. */
  trueShare?: number | null;
  /** The released count of rows the predicate holds, as a fraction of the dataset. */
  rowShare?: number | null;
}

/** The full result of an adapted-DPXPlain run, as returned by /api/explain. */
export interface DpExplanation {
  measureKey: string;
  higherLabel: string;
  lowerLabel: string;
  higherValue: number;
  lowerValue: number;
  observedGap: number;
  gapCI: [number, number];
  gamma: number;
  epsilon: number;
  questionHolds: boolean;
  rows: DpExplanationRow[];
  predicateSpaceSize: number;
  /** Admin mode: true values accompany the released ones. */
  compareToTruth?: boolean;
  /** How many candidates were dropped as duplicates of another. */
  duplicatesMerged?: number;
  k: number;
  budgetSplit: { topk: number; influenceCI: number };
  /** The two conclusions in plain words, computed on the backend so the dialog, the plain-text
   *  report and the readability pass can never disagree. */
  verdict?: {
    gapHolds: boolean;
    establishedCount: number;
    dampingCount: number;
    candidateCount: number;
    gapLine: string;
    causeLine: string;
  };
  influenceSensitivity?: number;
  noiseScales?: { topkGumbel: number | null; influenceLaplace: number | null; influenceMargin: number | null };
  aborted?: boolean;
  note?: string;
  report: string;
  summary?: string;
  /** What this explanation cost in privacy budget (none when it was skipped). */
  costLine?: string;
  status?: string;
  cached?: boolean;
}

/**
 * Result of one aggregate query (computed by the Python backend, /api/query).
 * value = running mean of the private (Laplace-noised) results across iterations;
 * trueValue = non-private result (admin mode only).
 */
export type AggQueryResult = {
  groupLabel: string; // the "given" column name, or '' when there is none
  valueLabel: string; // aggregated column alias
  rows: Array<{ group: string; value: number; trueValue: number | null }>;
};
