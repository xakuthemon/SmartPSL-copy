import type { BootstrapSettings, CellGrid, ImportSettings, MissingTreatment, PlsAlgorithmSettings, ReportData } from '@latentis/engine';

export type IndicatorSide = 'left' | 'right' | 'top' | 'bottom';

export interface UIConstruct {
  id: string;
  name: string;
  mode: 'A' | 'B';
  indicators: string[];
  x: number;
  y: number;
  side: IndicatorSide;
  notes: string;
}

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
}

export interface ModelItem extends ModelContent {
  id: string;
  name: string;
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
  procedure: 'pls' | 'bootstrap';
  createdAt: string;
  modelVersion: number;
  modelSnapshot: ModelContent & { name: string };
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
