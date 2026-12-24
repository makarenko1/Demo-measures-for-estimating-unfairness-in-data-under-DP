/**
 * types/index.ts - TypeScript Type Definitions
 * 
 * Defines all the shared types used throughout the application.
 * These types represent the structure of data flowing between frontend and backend.
 */

import type { BarGraphData, MeasureKey } from "../lib/types";

/**
 * Result from a single unfairness measure calculation
 * Contains histogram data showing fairness metrics for two criteria sets
 */
export type MeasureResult = {
  measureKey: MeasureKey;                    // Which measure was calculated
  title: string;                             // Display name (e.g., "TVD-based Unfairness")
  // The budget this result was actually computed at, as reported by the backend.
  // Not the epsilon currently in the Configuration panel: the user can edit that
  // after a run, and both the trade-off curve and the explanation have to stay
  // anchored to the run they describe. Optional for responses that predate it.
  epsilon?: number;
  /** Untruncated mean of the DP draws, and how many were averaged. The plotted
   *  `values` are clipped at zero; these are not, and the explanation needs the
   *  unclipped mean plus the count to size its confidence interval. */
  rawValues?: number[];
  runs?: number;
  /** How far a measure is that works through the data in blocks, until its first score. */
  progress?: { done: number; total: number };
  main: BarGraphData;                        // Histogram data for the measure
  verification: BarGraphData;                // Kept for backward compatibility
};

/**
 * Result from model-based fairness verification
 * Contains histograms of model predictions for each measure under this model
 */
export type ModelResult = {
  modelKey: "random_forest" | "neural_network";  // Which model was used
  title: string;                                  // Display name (e.g., "Random Forest")
  // One histogram per enabled measure under this model:
  measures: Array<{
    measureKey: MeasureKey;                       // Which measure is being shown
    title: string;                                // Display name for the measure
    data: BarGraphData;                           // Histogram data
  }>;
};

/**
 * Complete results from a run
 * Returned by /api/run endpoint
 * Contains results for all enabled measures and optionally all enabled models
 */
export type Results = {
  measures: MeasureResult[];                      // Results from fairness measures
  notes: string[];                                // Metadata (e.g., "Rows: 1000")
  models?: ModelResult[];                         // Optional: results from model verification (if models were enabled)
};
