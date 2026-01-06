export interface Dataset {
  name: string;
  file?: File;
}

export interface MeasureConfig {
  mutualInformation: boolean;
  repairMaxSAT: boolean;
  repairChunkSize: number;
  tupleContribution: boolean;
  tupleK: number;
}

export interface Criterion {
  attributes: string[];
}

export interface GraphData {
  labels: string[];
  values: number[];
  trueValues?: number[];
}

export interface ResultsData {
  criterion1Graph: GraphData;
  criterion2Graph: GraphData;
  modelVerificationCriterion1: GraphData;
  modelVerificationCriterion2: GraphData;
}
