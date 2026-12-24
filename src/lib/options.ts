/**
 * lib/options.ts - The measures and the downstream tasks, as the pickers show them
 *
 * `short` names a run in the result table. `label` is what the segment reads; the picker hides a trailing "Unfairness", "(baseline)" or
 * "Model" on a narrow screen so every label still fits on one line. `title` is the sentence-case
 * heading over the result, and `desc` is the text in that option's own help mark.
 *
 * Labels, titles and descriptions are the design's, verbatim. The backend sends a title of its
 * own with each result; the sheet ignores it so the heading cannot change register between a
 * measure that has run and one that has not.
 */

import type { MeasureKey, ModelKey, VerifyKey } from './types';

export type Option<K extends string> = { key: K; label: string; short: string; title: string; desc: string };

export const MEASURE_OPTIONS: Array<Option<MeasureKey>> = [
  {
    key: 'mutual_information_baseline',
    label: 'Mutual Information (baseline)',
    short: 'Mutual information',
    title: 'Mutual information (baseline)',
    desc: 'Mutual information between the criteria attributes, with Laplace noise.',
  },
  {
    key: 'mi_proxy_tvd',
    label: 'TVD-based Unfairness',
    short: 'TVD-based',
    title: 'TVD-based unfairness',
    desc: 'Dependence between the protected attribute and the outcome, measured through a TVD-based proxy.',
  },
  {
    key: 'repair_maxsat',
    label: 'Repair-based Unfairness',
    short: 'Repair-based',
    title: 'Repair-based unfairness',
    desc: 'The cost of repairing the data, solved as MaxSAT. Much slower than the others.',
  },
  {
    key: 'tuple_contribution',
    label: 'Contribution-based Unfairness',
    short: 'Contribution-based',
    title: 'Contribution-based unfairness',
    desc: 'Estimated from the top-k tuples that contribute most to the unfairness.',
  },
];

export const TASK_OPTIONS: Array<Option<VerifyKey>> = [
  {
    key: 'random_forest',
    label: 'Random Forest Model',
    short: 'Random Forest',
    title: 'Random forest model',
    desc: 'A tree-based classifier. Shows how much its positive rate differs between groups.',
  },
  {
    key: 'neural_network',
    label: 'Neural Network Model',
    short: 'Neural Network',
    title: 'Neural network model',
    desc: 'A small neural network trained with DP-SGD. Shows whether the signal holds across model types.',
  },
  {
    key: 'queries',
    label: 'Aggregate Queries',
    short: 'Aggregate queries',
    title: 'Aggregate queries',
    desc: 'Aggregate queries from the first criterion of each set, under the same privacy budget.',
  },
];

export function measureOption(key: MeasureKey): Option<MeasureKey> {
  return MEASURE_OPTIONS.find((o) => o.key === key) ?? MEASURE_OPTIONS[0];
}

export function taskOption(key: VerifyKey): Option<VerifyKey> {
  return TASK_OPTIONS.find((o) => o.key === key) ?? TASK_OPTIONS[0];
}

/** The title the backend is asked to label a measure run with. */
export function makeMeasureTitle(k: MeasureKey): string {
  return measureOption(k).label;
}

export function isModelKey(k: VerifyKey): k is ModelKey {
  return k === 'random_forest' || k === 'neural_network';
}
