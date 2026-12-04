/**
 * Report data structures shared by the engine, the UI and the exporters.
 */

export type Cell = number | string | null;

/** Colour-threshold rules (Hair et al.). */
export type ThresholdRule =
  | 'loading' // >= 0.70
  | 'reliability' // >= 0.70 (alpha, rho_A, rho_C)
  | 'ave' // >= 0.50
  | 'htmt' // < 0.90
  | 'vif' // < 5
  | 'f2' // 0.02 / 0.15 / 0.35
  | 'pvalue' // < alpha
  | 'srmr' // < 0.08
  | 'q2' // Q²predict > 0
  | 'pmga' // PLS-MGA one-tailed p: significant if p < α or p > 1 − α
  | 'none';

export interface MatrixSpec {
  /** Separator for the list label, e.g. " -> ", " <- ", " <-> ". */
  sep: string;
  /** Column title of the list form. */
  valueTitle: string;
  /** Only lower-triangle cells are meaningful (HTMT, Fornell–Larcker off-diagonal). */
  lowerOnly?: boolean;
}

export interface ResultTable {
  id: string;
  title: string;
  rows: string[];
  cols: string[];
  data: Cell[][];
  /** Present when the table is a matrix that can be toggled to a list. */
  matrix?: MatrixSpec;
  /** One rule for the whole table or one per column. */
  threshold?: ThresholdRule | ThresholdRule[];
  /** Columns whose whole-number values are shown without decimals. */
  integerCols?: number[];
  /** Row header label (top-left cell). */
  corner?: string;
  note?: string;
}

export interface NavNode {
  label: string;
  /** Table shown when the node is selected. */
  tableId?: string;
  /** Special views. */
  view?: 'diagram' | 'histograms' | 'simpleSlopes' | 'ipmaMap' | 'ncaPlots';
  children?: NavNode[];
}

export interface Histogram {
  label: string;
  group: string;
  original: number;
  min: number;
  max: number;
  counts: number[];
  /** Legend of the bars and of the reference line (default: bootstrap distribution / original estimate). */
  barsLabel?: string;
  lineLabel?: string;
}

export interface DiagramOverlay {
  /** Construct name -> values (r2, r2adj, ave, alpha, rhoA, rhoC). */
  constructs: Record<string, Record<string, number>>;
  /** "A -> B" -> values (coef, t, p, f2). */
  paths: Record<string, Record<string, number>>;
  /** "construct|indicator" -> values (loading, weight, tLoading, pLoading, tWeight, pWeight). */
  outer: Record<string, Record<string, number>>;
}

export type ProcedureId =
  | 'pls'
  | 'plsc'
  | 'bootstrap'
  | 'cbootstrap'
  | 'copula'
  | 'ipma'
  | 'sampleSize'
  | 'predict'
  | 'cvpat'
  | 'modelComparison'
  | 'mga'
  | 'cmga'
  | 'permutation'
  | 'cpermutation'
  | 'nca'
  | 'cta'
  | 'fimix'
  | 'pos'
  | 'regression'
  | 'regressionBoot'
  | 'logistic'
  | 'logisticBoot'
  | 'process'
  | 'gsca'
  | 'gscaBoot'
  | 'pca'
  | 'cbsem'
  | 'cbsemBoot'
  | 'cbsemInvariance'
  | 'cbsemCompare';

/** Simple slope analysis of a two-way interaction (Y on X at moderator M = -1 SD, mean, +1 SD). */
export interface SimpleSlope {
  term: string;
  target: string;
  predictor: string;
  moderator: string;
  /** Coefficients of X, M and X·M (product of standardized scores) and the intercept. */
  bX: number;
  bM: number;
  bXM: number;
  intercept: number;
}

/** IPMA map points (importance = total effect, performance = mean 0–100 score). */
export interface IpmaPoint {
  label: string;
  importance: number;
  performance: number;
}

export interface IpmaMap {
  target: string;
  constructs: IpmaPoint[];
  indicators: IpmaPoint[];
}

/** NCA scatter plot of one condition: cases, scope, CE-FDH peers (step function) and CR-FDH line. */
export interface NcaPlot {
  condition: string;
  x: number[];
  y: number[];
  scope: { xLow: number; xHigh: number; yLow: number; yHigh: number };
  peers: { x: number[]; y: number[] };
  /** CR-FDH line (null when undefined). */
  cr: { slope: number; intercept: number } | null;
  dCe: number;
  dCr: number;
}

export interface NcaPlots {
  target: string;
  /** Score metric of the axes. */
  metric: string;
  plots: NcaPlot[];
}

export interface ReportData {
  procedure: ProcedureId;
  title: string;
  createdAt: string;
  nav: NavNode[];
  tables: Record<string, ResultTable>;
  overlay: DiagramOverlay;
  histograms?: Histogram[];
  log: string[];
  warnings: string[];
  /** Significance level used for colouring p-values. */
  alpha?: number;
  slopes?: SimpleSlope[];
  ipma?: IpmaMap;
  nca?: NcaPlots;
}

/** Convert a matrix table to its list form. */
export function matrixToList(t: ResultTable): ResultTable {
  if (!t.matrix) return t;
  const rows: string[] = [];
  const data: Cell[][] = [];
  for (let i = 0; i < t.rows.length; i++)
    for (let j = 0; j < t.cols.length; j++) {
      if (t.matrix.lowerOnly && j >= i) continue;
      const v = t.data[i][j];
      if (v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v))) continue;
      rows.push(`${t.rows[i]}${t.matrix.sep}${t.cols[j]}`);
      data.push([v]);
    }
  return {
    id: `${t.id}:list`,
    title: t.title,
    rows,
    cols: [t.matrix.valueTitle],
    data,
    threshold: Array.isArray(t.threshold) ? undefined : t.threshold,
  };
}
