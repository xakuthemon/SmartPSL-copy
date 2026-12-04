import type {
  BootstrapSettings,
  CbsemSettings,
  CellGrid,
  CompositeScore,
  GscaSettings,
  LogisticSettings,
  PcaSettings,
  ProcessSettings,
  RegressionSettings,
  ScoreMetric,
  CtaSettings,
  FimixSettings,
  NcaSettings,
  PosSettings,
  HocApproach,
  ImportSettings,
  IndicatorTreatment,
  InteractionMethod,
  IpmaScope,
  MissingTreatment,
  PermutationSettings,
  PlsAlgorithmSettings,
  ProcedureId,
  ReportData,
  PredictSettings,
  SampleSizeSettings,
  TermMetric,
} from '@latentis/engine';

export type IndicatorSide = 'left' | 'right' | 'top' | 'bottom';

/** Model type: decides which calculations the Calculate menu offers. */
export type ModelType = 'pls' | 'cbsem' | 'regression' | 'process';
export const MODEL_TYPE_LABEL: Record<ModelType, string> = { pls: 'PLS-SEM', cbsem: 'CB-SEM', regression: 'Regression', process: 'PROCESS' };
export const MODEL_TYPE_HINT: Record<ModelType, string> = {
  pls: 'Partial least squares path model with composites (PLS-SEM, PLSc, GSCA).',
  cbsem: 'Covariance-based SEM and confirmatory factor analysis with latent variables.',
  regression: 'Linear and logistic regression on construct scores (equal weights).',
  process: 'Path analysis, mediation and moderation in the style of PROCESS, on construct scores.',
};
export const modelTypeOf = (m: { type?: ModelType } | undefined): ModelType => m?.type ?? 'pls';

export type UIConstructKind = 'standard' | 'interaction' | 'quadratic' | 'hoc';

export interface UIConstruct {
  id: string;
  name: string;
  mode: 'A' | 'B';
  indicators: string[];
  x: number;
  y: number;
  side: IndicatorSide;
  notes: string;
  /** Absent = standard construct. */
  kind?: UIConstructKind;
  /** Interaction / quadratic term: constituent construct ids (independent variable first); HOC: lower-order construct ids. */
  factors?: string[];
  method?: InteractionMethod;
  termMetric?: TermMetric;
  indicatorTreatment?: IndicatorTreatment;
  hocApproach?: HocApproach;
}

export const kindOfUI = (c: UIConstruct): UIConstructKind => c.kind ?? 'standard';
export const isTermUI = (c: UIConstruct) => c.kind === 'interaction' || c.kind === 'quadratic';

export interface UIPath {
  id: string;
  from: string;
  to: string;
}

export interface UINote {
  id: string;
  x: number;
  y: number;
  text: string;
}

export interface ModelContent {
  constructs: UIConstruct[];
  paths: UIPath[];
  notes: UINote[];
}

export interface CalcSettings {
  pls: PlsAlgorithmSettings;
  missing: MissingTreatment;
  bootstrap: BootstrapSettings;
  initialWeightsMode: 'all' | 'individual';
  openReport: boolean;
  /** IPMA: target construct name ('' = last endogenous construct) and scope. */
  ipma: { target: string; scope: IpmaScope };
  /** Gaussian copula: dependent variables (construct names; empty = all endogenous). */
  copula: { targets: string[] };
  sampleSize: SampleSizeSettings;
  /** PLSpredict and CVPAT: folds, repetitions, random seed, prediction approach, repetition aggregation. */
  predict: PredictSettings & { seedMode: 'fixed' | 'random' };
  /** CVPAT: competing model on the same dataset ('' = benchmarks only) and significance level. */
  cvpat: { compareWith: string; alpha: number };
  /** Model comparison: the other models (ids) and the target construct. */
  modelComparison: { others: string[]; target: string };
  /** Multigroup procedures: selected data groups (ids) of the model's dataset, compared pairwise. */
  groups: { selected: string[] };
  /** Permutation multigroup analysis and MICOM. */
  permutation: PermutationSettings;
  /** Weighted PLS (WPLS): case-weight column of the dataset ('' = unweighted). */
  weighting: { variable: string };
  /** NCA: outcome ('' = last endogenous construct), conditions, scores, bottleneck tables, permutation test. */
  nca: Omit<NcaSettings, 'ranges'> & { seedMode: 'fixed' | 'random' };
  /** CTA-PLS: bootstrap subsamples, seed, significance level and interval type. */
  cta: CtaSettings & { seedMode: 'fixed' | 'random' };
  /** FIMIX-PLS. */
  fimix: FimixSettings & { seedMode: 'fixed' | 'random' };
  /** PLS-POS (target '' = last endogenous construct; variable = pre-segmentation column). */
  pos: PosSettings & { seedMode: 'fixed' | 'random'; target: string; variable: string };
  /** Regression models: score metric, composite scores, standard errors, confidence level. */
  regression: RegressionSettings;
  /** Logistic regression: classification cut value, confidence level, IRLS iterations. */
  logistic: LogisticSettings;
  /** PROCESS: data metric, composite scores, moderator values, standard errors, bootstrap. */
  process: ProcessSettings & { seedMode: 'fixed' | 'random'; metric: ScoreMetric; composite: CompositeScore };
  /** GSCA: ALS iterations and stop criterion. */
  gsca: GscaSettings;
  /** PCA: extraction rule, number of components, rotation. */
  pca: PcaSettings;
  /** CB-SEM / CFA: estimator and optimizer settings. */
  cbsem: CbsemSettings;
  /** CB-SEM measurement invariance: selected group variable groups (ids) and the levels to test. */
  invariance: { selected: string[]; levels: ('configural' | 'metric' | 'scalar' | 'strict')[] };
  /** CB-SEM χ² difference test: the nested competing model (id). */
  cbsemCompare: { other: string };
}

export interface ModelItem extends ModelContent {
  id: string;
  name: string;
  /** Absent = PLS-SEM (models created before model types existed). */
  type?: ModelType;
  datasetId: string | null;
  version: number;
  createdAt: string;
  lastSettings?: Partial<CalcSettings>;
  /** Report of the most recent calculation, shown on the diagram while the model is unchanged. */
  lastReportId?: string;
}

export interface DataGroup {
  id: string;
  name: string;
  kind: 'variable' | 'rule';
  /** For kind = variable: the column and its value. For kind = rule: a rule expression. */
  column?: string;
  value?: number;
  rule?: string;
}

export interface DatasetItem {
  id: string;
  name: string;
  fileName: string;
  source: { kind: 'text'; text: string } | { kind: 'grid'; grid: CellGrid };
  settings: ImportSettings;
  scale: Record<string, { min?: number; max?: number }>;
  groups: DataGroup[];
  createdAt: string;
}

export interface Project {
  id: string;
  name: string;
  createdAt: string;
  datasets: DatasetItem[];
  models: ModelItem[];
  reportIds: string[];
}

export interface ReportItem {
  id: string;
  projectId: string;
  modelId: string;
  name: string;
  procedure: ProcedureId;
  createdAt: string;
  modelVersion: number;
  modelSnapshot: ModelContent & { name: string; type?: ModelType };
  datasetName: string;
  data: ReportData;
}

export type TabKind = 'model' | 'data' | 'report';

export interface Tab {
  id: string;
  kind: TabKind;
  refId: string;
  projectId: string;
}

export interface DisplayOptions {
  constructs: 'r2' | 'r2adj' | 'ave' | 'alpha' | 'rhoA' | 'rhoC' | 'none';
  paths: 'coef' | 't' | 'p' | 'coef_p' | 'coef_t' | 'none';
  outer: 'auto' | 'loading' | 'weight' | 't' | 'p' | 'none';
}

export const DEFAULT_DISPLAY: DisplayOptions = { constructs: 'r2', paths: 'coef', outer: 'auto' };
