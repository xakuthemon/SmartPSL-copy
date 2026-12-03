/**
 * Full PLS-SEM estimation from a correlation matrix (data-free, used by resampling)
 * and from data (adds construct scores, residuals, unstandardized results).
 */
import type { Mat } from '../linalg';
import { computeMoments, prepareData, standardize, type DataSource, type MissingTreatment, type Moments, type PreparedData } from '../data/prepare';
import { modelIndicators, type ModelSpec } from '../model/model';
import { buildCoreModel, plsCore, type CoreModel, type CoreResult, type PlsAlgorithmSettings } from './core';
import { impliedConstructCorrelations, structuralModel, type StructuralResult } from './structural';
import {
  fitIndices,
  htmtMatrix,
  impliedIndicatorCorrelation,
  minimumSampleSize,
  outerVif,
  reliability,
  rmsTheta,
  selectionCriteria,
  type FitIndices,
  type Reliability,
  type SelectionCriteria,
} from './quality';

export interface EstimateOptions {
  fit?: boolean;
  history?: boolean;
  htmt2?: boolean;
  selection?: boolean;
}

export interface PlsEstimates {
  core: CoreModel;
  n: number;
  S: Mat;
  pls: CoreResult;
  structural: StructuralResult;
  reliability: Reliability[];
  htmt: Mat;
  htmt2?: Mat;
  outerVif: number[][];
  fit?: {
    saturated: FitIndices;
    estimated: FitIndices;
    rmsTheta: number;
    impliedSaturated: Mat;
    impliedEstimated: Mat;
    impliedConstructs: Mat;
  };
  selection?: (SelectionCriteria | null)[];
  minSample: { betaMin: number; zSum: number; nMin: number };
}

export function estimateFromCorrelation(S: Mat, n: number, core: CoreModel, settings: PlsAlgorithmSettings, opts: EstimateOptions = {}): PlsEstimates {
  const pls = plsCore(S, core, settings, opts.history ?? false);
  const structural = structuralModel(pls.C, core, n);
  const rel = reliability(S, pls.weights, pls.SW, core);
  const htmt = htmtMatrix(S, core, 'htmt');
  const out: PlsEstimates = {
    core,
    n,
    S,
    pls,
    structural,
    reliability: rel,
    htmt,
    outerVif: outerVif(S, core),
    minSample: minimumSampleSize(structural.B),
  };
  if (opts.htmt2) out.htmt2 = htmtMatrix(S, core, 'htmt2');
  if (opts.selection) out.selection = selectionCriteria(pls.C, core, n);
  if (opts.fit) {
    const impliedConstructs = impliedConstructCorrelations(pls.C, structural.B, structural.r2, core);
    const impliedSaturated = impliedIndicatorCorrelation(S, pls.SW, pls.C, core);
    const impliedEstimated = impliedIndicatorCorrelation(S, pls.SW, impliedConstructs, core);
    out.fit = {
      saturated: fitIndices(S, impliedSaturated, n),
      estimated: fitIndices(S, impliedEstimated, n),
      rmsTheta: rmsTheta(S, pls.SW, pls.C, core),
      impliedSaturated,
      impliedEstimated,
      impliedConstructs,
    };
  }
  return out;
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
  model: ModelSpec;
  settings: PlsAlgorithmSettings;
  prepared: PreparedData;
  moments: Moments;
  estimates: PlsEstimates;
  /** Standardized indicator data (n x p, columns). */
  zData: Float64Array[];
  /** Construct scores (columns, standardized). */
  scores: Float64Array[];
  unstandardized?: UnstandardizedResults;
}

export interface RunInput {
  data: DataSource;
  model: ModelSpec;
  settings: PlsAlgorithmSettings;
  missing: MissingTreatment;
}

export function runPlsAlgorithm(input: RunInput): PlsRun {
  const indicators = modelIndicators(input.model);
  const prepared = prepareData(input.data, indicators, input.missing);
  if (prepared.n < 3) throw new Error('Not enough observations after missing value treatment.');
  const moments = computeMoments(prepared);
  for (let k = 0; k < indicators.length; k++)
    if (!(moments.sds[k] > 0)) throw new Error(`Indicator "${indicators[k]}" has zero variance.`);
  const core = buildCoreModel(input.model, indicators);
  const estimates = estimateFromCorrelation(moments.S, prepared.n, core, input.settings, { fit: true, history: true, htmt2: true, selection: true });
  const zData = standardize(prepared.scoreColumns, moments.means, moments.sds);
  const scores = core.blocks.map((b, j) => {
    const y = new Float64Array(prepared.n);
    const w = estimates.pls.weights[j];
    for (let t = 0; t < b.length; t++) {
      const z = zData[b[t]];
      const wt = w[t];
      for (let i = 0; i < y.length; i++) y[i] += wt * z[i];
    }
    return y;
  });
  const run: PlsRun = { model: input.model, settings: input.settings, prepared, moments, estimates, zData, scores };
  if (input.settings.resultsMetric !== 'standardized') run.unstandardized = unstandardize(run, input.settings.resultsMetric);
  return run;
}

function unstandardize(run: PlsRun, metric: 'unstandardized' | 'meanCentered'): UnstandardizedResults {
  const { core, pls, structural } = run.estimates;
  const { sds } = run.moments;
  const c = core.blocks.map((b, j) => b.reduce((s, k, t) => s + pls.weights[j][t] / sds[k], 0));
  const weights = core.blocks.map((b, j) => b.map((k, t) => pls.weights[j][t] / sds[k] / c[j]));
  const scores = core.blocks.map((b, j) => {
    const y = new Float64Array(run.prepared.n);
    b.forEach((k, t) => {
      const x = run.prepared.scoreColumns[k];
      for (let i = 0; i < y.length; i++) y[i] += weights[j][t] * x[i];
    });
    return y;
  });
  const smeans = scores.map((y) => y.reduce((s, v) => s + v, 0) / y.length);
  if (metric === 'meanCentered') scores.forEach((y, j) => y.forEach((_, i) => (y[i] -= smeans[j])));
  const sdsY = c.map((cj) => 1 / Math.abs(cj));
  const B = structural.B.map((row, i) => row.map((beta, j) => (beta === 0 ? 0 : (beta * sdsY[j]) / sdsY[i])));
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
