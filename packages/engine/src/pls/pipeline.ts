/**
 * Runs an estimation plan (see model/compile.ts) on data: every stage computes its correlation
 * matrix from raw and derived columns, estimates the PLS-SEM model and, when later stages need
 * them, standardized construct scores. Used for the original sample and for every resample.
 */
import { completeMoments, pairwiseMoments, prepareData, standardize, weightedMeanSd, type DataSource, type MissingTreatment, type Moments, type PreparedData } from '../data/prepare';
import { solve, type Mat } from '../linalg';
import { compilePlan, type DerivedColumn, type EstimationPlan, type StagePlan } from '../model/compile';
import { modelIndicators, type ModelSpec } from '../model/model';
import { buildCoreModel, type CoreModel, type PlsAlgorithmSettings } from './core';
import { estimateFromCorrelation, type EstimateOptions, type PlsEstimates } from './estimate';
import { specificIndirectEffects, totalEffects, type StructuralResult } from './structural';

export interface RawData {
  names: string[];
  /** Estimation columns (NaN kept under pairwise deletion). */
  columns: Float64Array[];
  /** Mean-imputed columns (identical to `columns` unless pairwise deletion). */
  scoreColumns: Float64Array[];
  treatment: MissingTreatment;
  /** Case weights (WPLS), normalized to sum to the number of rows; absent when unweighted. */
  weights?: Float64Array | null;
}

export interface StageResult {
  index: number;
  stage: StagePlan;
  names: string[];
  columns: Float64Array[];
  scoreColumns: Float64Array[];
  moments: Moments;
  core: CoreModel;
  estimates: PlsEstimates;
  zData?: Float64Array[];
  scores?: Float64Array[];
}

export interface PipelineOptions {
  settings: PlsAlgorithmSettings;
  consistent: boolean;
  /** Estimation options of the final stage. */
  finalOptions?: EstimateOptions;
  /** Estimation options of earlier stages. */
  stageOptions?: EstimateOptions;
  /** Compute standardized scores of the final stage. */
  finalScores?: boolean;
}

export interface PipelineResult {
  stages: StageResult[];
  final: StageResult;
  /** Effect term -> factor applied to its standardized path coefficients. */
  termScale: Record<string, number>;
}

function treat(col: Float64Array, treatment: DerivedColumn['treatment'], w?: Float64Array | null): Float64Array {
  if (treatment === 'unstandardized') return col;
  const { mean: m, sd } = weightedMeanSd(col, w);
  if (treatment === 'meanCentered') return Float64Array.from(col, (v) => v - m);
  return Float64Array.from(col, (v) => (v - m) / sd);
}

/** Residuals of an OLS regression (with intercept) of y on the columns X; weighted least squares with case weights. */
export function residualize(y: Float64Array, X: Float64Array[], w?: Float64Array | null): Float64Array {
  const n = y.length;
  const q = X.length;
  const mean = (c: Float64Array) => weightedMeanSd(c, w).mean;
  const my = mean(y);
  const mx = X.map(mean);
  const XtX: Mat = Array.from({ length: q }, () => new Array(q).fill(0));
  const Xty = new Array(q).fill(0);
  for (let i = 0; i < n; i++) {
    const wi = w ? w[i] : 1;
    const yi = (y[i] - my) * wi;
    for (let a = 0; a < q; a++) {
      const xa = X[a][i] - mx[a];
      Xty[a] += xa * yi;
      for (let b = 0; b <= a; b++) XtX[a][b] += xa * (X[b][i] - mx[b]) * wi;
    }
  }
  for (let a = 0; a < q; a++) for (let b = 0; b < a; b++) XtX[b][a] = XtX[a][b];
  const beta = solve(XtX, Xty);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let fit = 0;
    for (let a = 0; a < q; a++) fit += beta[a] * (X[a][i] - mx[a]);
    out[i] = y[i] - my - fit;
  }
  return out;
}

export function compositeScores(core: CoreModel, weights: number[][], zData: Float64Array[], n: number): Float64Array[] {
  return core.blocks.map((b, j) => {
    const y = new Float64Array(n);
    const w = weights[j];
    for (let t = 0; t < b.length; t++) {
      const z = zData[b[t]];
      const wt = w[t];
      for (let i = 0; i < n; i++) y[i] += wt * z[i];
    }
    return y;
  });
}

/** Rescale the outgoing paths of effect terms and recompute the effects. */
export function rescaleTerms(st: StructuralResult, core: CoreModel, scale: Record<string, number>): StructuralResult {
  const factors = core.names.map((n) => scale[n] ?? 1);
  if (factors.every((f) => f === 1)) return st;
  const B = st.B.map((row, i) => row.map((v) => v * factors[i]));
  const { total, totalIndirect } = totalEffects(B);
  return { ...st, B, total, totalIndirect, specific: specificIndirectEffects(B, core) };
}

export function runPipeline(plan: EstimationPlan, raw: RawData, rows: ArrayLike<number> | undefined, o: PipelineOptions): PipelineResult {
  const n = rows ? rows.length : (raw.columns[0]?.length ?? 0);
  const rawIndex = new Map(raw.names.map((nm, k) => [nm, k]));
  const rawCache = new Map<string, { col: Float64Array; score: Float64Array }>();
  const getRaw = (name: string) => {
    let c = rawCache.get(name);
    if (!c) {
      const k = rawIndex.get(name);
      if (k === undefined) throw new Error(`Indicator "${name}" is not in the data.`);
      const gather = (a: Float64Array) => (rows ? Float64Array.from({ length: n }, (_, i) => a[rows[i]]) : a);
      const col = gather(raw.columns[k]);
      const score = raw.scoreColumns[k] === raw.columns[k] ? col : gather(raw.scoreColumns[k]);
      c = { col, score };
      rawCache.set(name, c);
    }
    return c;
  };
  const derivedCache = new Map<string, Float64Array>();
  const results: StageResult[] = [];
  const weights = raw.weights ? (rows ? Float64Array.from({ length: n }, (_, i) => raw.weights![rows[i]]) : raw.weights) : null;

  const computeDerived = (d: DerivedColumn): Float64Array => {
    const parts = d.factors.map((f) => {
      if (f.source === 'score') {
        const st = results[f.stage ?? -1];
        const j = st ? st.core.names.indexOf(f.name) : -1;
        if (!st?.scores || j < 0) throw new Error(`Scores of "${f.name}" are not available.`);
        return st.scores[j];
      }
      return treat(getRaw(f.name).score, d.treatment, weights);
    });
    let prod: Float64Array;
    if (parts.length === 1) prod = parts[0];
    else {
      prod = new Float64Array(n).fill(1);
      for (const c of parts) for (let i = 0; i < n; i++) prod[i] *= c[i];
    }
    if (d.orthogonalizeOn?.length) prod = residualize(prod, d.orthogonalizeOn.map((nm) => treat(getRaw(nm).score, d.treatment, weights)), weights);
    return prod;
  };

  plan.stages.forEach((stage, s) => {
    const isFinal = s === plan.stages.length - 1;
    for (const d of stage.derived) if (!derivedCache.has(d.name)) derivedCache.set(d.name, computeDerived(d));
    const names = modelIndicators(stage.model);
    const columns: Float64Array[] = [];
    const scoreColumns: Float64Array[] = [];
    for (const nm of names) {
      const dcol = derivedCache.get(nm);
      if (dcol) {
        columns.push(dcol);
        scoreColumns.push(dcol);
      } else {
        const r = getRaw(nm);
        columns.push(r.col);
        scoreColumns.push(r.score);
      }
    }
    const moments = raw.treatment === 'pairwise' ? pairwiseMoments(columns) : completeMoments(columns, undefined, weights);
    for (let k = 0; k < names.length; k++)
      if (!(moments.sds[k] > 0)) throw new Error(`Indicator "${names[k]}" has zero variance${isFinal ? '' : ` (${stage.label.toLowerCase()})`}.`);
    const core = buildCoreModel(stage.model, names);
    const opts = { ...(isFinal ? o.finalOptions : o.stageOptions), consistent: o.consistent };
    const estimates = estimateFromCorrelation(moments.S, n, core, o.settings, opts);
    const res: StageResult = { index: s, stage, names, columns, scoreColumns, moments, core, estimates };
    if (stage.exportScores || (isFinal && o.finalScores)) {
      res.zData = standardize(scoreColumns, moments.means, moments.sds);
      res.scores = compositeScores(core, estimates.pls.weights, res.zData, n);
    }
    results.push(res);
  });

  const final = results[results.length - 1];
  const termScale: Record<string, number> = {};
  for (const t of plan.terms)
    if (t.unstandardized) {
      const k = final.names.indexOf(t.columns[0]);
      if (k >= 0) termScale[t.name] = 1 / final.moments.sds[k];
    }
  if (Object.keys(termScale).length) {
    const est = final.estimates;
    est.standardizedB = est.structural.B;
    est.structural = rescaleTerms(est.structural, final.core, termScale);
  }
  return { stages: results, final, termScale };
}

// ---------------------------------------------------------------- full run on data

export interface RunInput {
  data: DataSource;
  model: ModelSpec;
  settings: PlsAlgorithmSettings;
  missing: MissingTreatment;
  /** Consistent PLS (PLSc). */
  consistent?: boolean;
  /** Weighting variable of the dataset (WPLS); undefined or '' = unweighted. */
  weightName?: string;
}

export interface UnstandardizedResults {
  metric: 'unstandardized' | 'meanCentered';
  /** Rescaled outer weights (sum to 1 per construct, applied to raw indicators). */
  weights: number[][];
  /** B[i][j] unstandardized path coefficients. */
  B: Mat;
  intercepts: number[];
  scores: Float64Array[];
  means: number[];
  sds: number[];
}

export interface PlsRun {
  /** Final-stage model (plain constructs). */
  model: ModelSpec;
  /** Model as specified by the user (may contain effect terms and HOCs). */
  userModel: ModelSpec;
  plan: EstimationPlan;
  settings: PlsAlgorithmSettings;
  consistent: boolean;
  /** Raw indicators of all stages after missing-value treatment. */
  prepared: PreparedData;
  /** Final-stage indicator columns (order of core.indicatorNames). */
  columns: Float64Array[];
  scoreColumns: Float64Array[];
  moments: Moments;
  estimates: PlsEstimates;
  /** Standardized final-stage indicator data. */
  zData: Float64Array[];
  /** Standardized construct scores of the final stage. */
  scores: Float64Array[];
  /** Earlier stages (two-stage approaches). */
  stages: StageResult[];
  termScale: Record<string, number>;
  unstandardized?: UnstandardizedResults;
}

export function rawDataOf(prepared: PreparedData): RawData {
  return { names: prepared.names, columns: prepared.columns, scoreColumns: prepared.scoreColumns, treatment: prepared.treatment, weights: prepared.weights };
}

export function runPlsAlgorithm(input: RunInput): PlsRun {
  const plan = compilePlan(input.model);
  const prepared = prepareData(input.data, plan.rawIndicators, input.missing, input.weightName || undefined);
  if (prepared.n < 3) throw new Error('Not enough observations after missing value treatment.');
  const consistent = input.consistent ?? false;
  const res = runPipeline(plan, rawDataOf(prepared), undefined, {
    settings: input.settings,
    consistent,
    finalOptions: { fit: true, history: true, htmt2: true, selection: true },
    stageOptions: { htmt2: true },
    finalScores: true,
  });
  const f = res.final;
  const run: PlsRun = {
    model: f.stage.model,
    userModel: input.model,
    plan,
    settings: input.settings,
    consistent,
    prepared,
    columns: f.columns,
    scoreColumns: f.scoreColumns,
    moments: f.moments,
    estimates: f.estimates,
    zData: f.zData!,
    scores: f.scores!,
    stages: res.stages.slice(0, -1),
    termScale: res.termScale,
  };
  if (input.settings.resultsMetric !== 'standardized') run.unstandardized = unstandardize(run, input.settings.resultsMetric);
  return run;
}

export function unstandardize(run: PlsRun, metric: 'unstandardized' | 'meanCentered'): UnstandardizedResults {
  const { core, pls } = run.estimates;
  const Bstd = run.estimates.standardizedB ?? run.estimates.structural.B;
  const { sds } = run.moments;
  const c = core.blocks.map((b, j) => b.reduce((s, k, t) => s + pls.weights[j][t] / sds[k], 0));
  const weights = core.blocks.map((b, j) => b.map((k, t) => pls.weights[j][t] / sds[k] / c[j]));
  const scores = core.blocks.map((b, j) => {
    const y = new Float64Array(run.prepared.n);
    b.forEach((k, t) => {
      const x = run.scoreColumns[k];
      for (let i = 0; i < y.length; i++) y[i] += weights[j][t] * x[i];
    });
    return y;
  });
  const smeans = scores.map((y) => weightedMeanSd(y, run.prepared.weights).mean);
  if (metric === 'meanCentered') scores.forEach((y, j) => y.forEach((_, i) => (y[i] -= smeans[j])));
  const sdsY = c.map((cj) => 1 / Math.abs(cj));
  const B = Bstd.map((row, i) => row.map((beta, j) => (beta === 0 ? 0 : (beta * sdsY[j]) / sdsY[i])));
  const intercepts = core.names.map((_, j) => {
    if (core.pred[j].length === 0) return NaN;
    if (metric === 'meanCentered') return 0;
    return smeans[j] - core.pred[j].reduce((s, i) => s + B[i][j] * smeans[i], 0);
  });
  return {
    metric,
    weights,
    B,
    intercepts,
    scores,
    means: metric === 'meanCentered' ? smeans.map(() => 0) : smeans,
    sds: sdsY,
  };
}
