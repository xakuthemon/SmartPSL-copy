/**
 * PLS-SEM algorithm (Lohmöller 1989; Hair et al., PLS-SEM Primer) operating on the
 * indicator correlation matrix S. With standardized indicators every quantity of the
 * iterative algorithm (scores' covariances, inner proxies, Mode A/B weights) is a
 * function of S, which makes the routine fast enough for resampling.
 */
import { eigSym, inverseSPD, solve, sub, type Mat } from '../linalg';
import type { MeasurementMode, ModelSpec } from '../model/model';
import { modelIndicators } from '../model/model';

export type WeightingScheme = 'path' | 'factor' | 'centroid' | 'pca';
export type ResultsMetric = 'standardized' | 'unstandardized' | 'meanCentered';

export interface PlsAlgorithmSettings {
  weightingScheme: WeightingScheme;
  /** 0 = sum scores (equal weights). */
  maxIterations: number;
  /** Stop criterion 10^-x. */
  stopCriterionExponent: number;
  /** Initial outer weights, key `${construct}|${indicator}`; missing keys = +1. */
  initialWeights?: Record<string, number>;
  resultsMetric: ResultsMetric;
  /**
   * Inner weighting with all constructs connected ("connect all constructs" initial calculation
   * of PLSc). Pairs without a path get correlation (centroid: sign) inner weights.
   */
  connectAll?: boolean;
}

export const DEFAULT_PLS_SETTINGS: PlsAlgorithmSettings = {
  weightingScheme: 'path',
  maxIterations: 3000,
  stopCriterionExponent: 7,
  resultsMetric: 'standardized',
};

export interface CoreModel {
  J: number;
  p: number;
  names: string[];
  indicatorNames: string[];
  blocks: number[][];
  modes: MeasurementMode[];
  pred: number[][];
  succ: number[][];
}

export function buildCoreModel(model: ModelSpec, indicatorNames: string[] = modelIndicators(model)): CoreModel {
  const names = model.constructs.map((c) => c.name);
  const J = names.length;
  const blocks = model.constructs.map((c) =>
    c.indicators.map((i) => {
      const k = indicatorNames.indexOf(i);
      if (k < 0) throw new Error(`Indicator ${i} missing from data`);
      return k;
    }),
  );
  const pred: number[][] = Array.from({ length: J }, () => []);
  const succ: number[][] = Array.from({ length: J }, () => []);
  for (const p of model.paths) {
    const a = names.indexOf(p.from);
    const b = names.indexOf(p.to);
    if (a < 0 || b < 0 || a === b) continue;
    if (!pred[b].includes(a)) pred[b].push(a);
    if (!succ[a].includes(b)) succ[a].push(b);
  }
  return { J, p: indicatorNames.length, names, indicatorNames, blocks, modes: model.constructs.map((c) => c.mode), pred, succ };
}

export interface IterationRecord {
  /** Outer weights after this iteration, flattened in block order. */
  weights: number[];
  /** Sum of absolute weight changes vs. previous iteration (NaN for iteration 0). */
  change: number;
}

export interface CoreResult {
  /** Final outer weights per block (scores have unit variance). */
  weights: number[][];
  /** p x J covariances of indicators with construct scores (= cross loadings). */
  SW: Mat;
  /** J x J construct correlations. */
  C: Mat;
  iterations: number;
  converged: boolean;
  history?: IterationRecord[];
}

export class PlsError extends Error {}

function blockVariance(S: Mat, block: number[], w: number[]): number {
  let v = 0;
  for (let a = 0; a < block.length; a++) {
    const Sa = S[block[a]];
    let s = 0;
    for (let b = 0; b < block.length; b++) s += Sa[block[b]] * w[b];
    v += w[a] * s;
  }
  return v;
}

function scaleToUnitVariance(S: Mat, block: number[], w: number[]): number[] {
  const v = blockVariance(S, block, w);
  if (!(v > 0)) throw new PlsError('A construct score has zero variance (check indicator variance / weights).');
  const f = 1 / Math.sqrt(v);
  return w.map((x) => x * f);
}

/** p x J: SW[k][j] = cov(x_k, Y_j) = sum_{l in block j} S[k][l] w_l */
export function computeSW(S: Mat, blocks: number[][], weights: number[][]): Mat {
  const p = S.length;
  const J = blocks.length;
  const out: Mat = Array.from({ length: p }, () => new Array(J).fill(0));
  for (let k = 0; k < p; k++) {
    const Sk = S[k];
    const ok = out[k];
    for (let j = 0; j < J; j++) {
      const b = blocks[j];
      const w = weights[j];
      let s = 0;
      for (let t = 0; t < b.length; t++) s += Sk[b[t]] * w[t];
      ok[j] = s;
    }
  }
  return out;
}

/** J x J construct correlation matrix from SW. */
export function computeC(SW: Mat, blocks: number[][], weights: number[][]): Mat {
  const J = blocks.length;
  const C: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
  for (let i = 0; i < J; i++) {
    const b = blocks[i];
    const w = weights[i];
    for (let j = 0; j < J; j++) {
      let s = 0;
      for (let t = 0; t < b.length; t++) s += w[t] * SW[b[t]][j];
      C[i][j] = s;
    }
  }
  for (let i = 0; i < J; i++) {
    C[i][i] = 1;
    for (let j = 0; j < i; j++) {
      const v = 0.5 * (C[i][j] + C[j][i]);
      C[i][j] = v;
      C[j][i] = v;
    }
  }
  return C;
}

/** Inner weights E[i][j]: weight of construct i in the inner proxy of construct j. */
export function innerWeights(C: Mat, core: CoreModel, scheme: WeightingScheme, connectAll = false): Mat {
  const J = core.J;
  const E: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
  for (let j = 0; j < J; j++) {
    const P = core.pred[j];
    const Su = core.succ[j];
    if (connectAll)
      for (let i = 0; i < J; i++) if (i !== j && !P.includes(i) && !Su.includes(i)) E[i][j] = scheme === 'centroid' ? Math.sign(C[i][j]) : C[i][j];
    if (P.length === 0 && Su.length === 0) {
      if (!connectAll || J === 1) E[j][j] = 1;
      continue;
    }
    if (scheme === 'path') {
      if (P.length > 0) {
        const b = solve(sub(C, P), P.map((i) => C[i][j]));
        P.forEach((i, t) => (E[i][j] = b[t]));
      }
      for (const s of Su) E[s][j] = C[s][j];
    } else {
      for (const i of [...P, ...Su]) E[i][j] = scheme === 'centroid' ? Math.sign(C[i][j]) : C[i][j];
    }
  }
  return E;
}

function initialBlockWeights(core: CoreModel, initial?: Record<string, number>): number[][] {
  return core.blocks.map((b, j) =>
    b.map((k) => {
      const v = initial?.[`${core.names[j]}|${core.indicatorNames[k]}`];
      return v === undefined || !Number.isFinite(v) ? 1 : v;
    }),
  );
}

/** Run the iterative PLS-SEM algorithm on correlation matrix S. */
export function plsCore(S: Mat, core: CoreModel, settings: PlsAlgorithmSettings, recordHistory = false): CoreResult {
  const tol = Math.pow(10, -settings.stopCriterionExponent);
  const init = initialBlockWeights(core, settings.initialWeights);
  const history: IterationRecord[] | undefined = recordHistory ? [{ weights: init.flat(), change: NaN }] : undefined;
  let w = init.map((wj, j) => scaleToUnitVariance(S, core.blocks[j], wj));
  let iterations = 0;
  let converged = true;

  if (settings.weightingScheme === 'pca') {
    w = core.blocks.map((b, j) => {
      if (b.length === 1) return [1];
      const { vectors } = eigSym(sub(S, b));
      let v = vectors.map((row) => row[0]);
      const ref = init[j];
      const sgn = v.reduce((s, x, t) => s + x * ref[t], 0);
      if (sgn < 0) v = v.map((x) => -x);
      return scaleToUnitVariance(S, b, v);
    });
    if (history) history.push({ weights: w.flat(), change: NaN });
  } else if (settings.maxIterations > 0) {
    converged = false;
    const invB = core.blocks.map((b, j) => (core.modes[j] === 'B' && b.length > 1 ? inverseSPD(sub(S, b)) : null));
    for (let it = 1; it <= settings.maxIterations; it++) {
      const SW = computeSW(S, core.blocks, w);
      const C = computeC(SW, core.blocks, w);
      const E = innerWeights(C, core, settings.weightingScheme, settings.connectAll ?? false);
      const next = core.blocks.map((b, j) => {
        // cov(x_k, Z_j) for k in block j (Z_j = sum_i E[i][j] Y_i; scaling irrelevant)
        const v = b.map((k) => {
          let s = 0;
          for (let i = 0; i < core.J; i++) if (E[i][j] !== 0) s += E[i][j] * SW[k][i];
          return s;
        });
        let wj: number[];
        const inv = invB[j];
        if (inv) wj = inv.map((row) => row.reduce((s, x, t) => s + x * v[t], 0));
        else wj = v;
        if (b.length === 1) wj = [Math.sign(wj[0]) || 1];
        return scaleToUnitVariance(S, b, wj);
      });
      let change = 0;
      for (let j = 0; j < next.length; j++) for (let t = 0; t < next[j].length; t++) change += Math.abs(next[j][t] - w[j][t]);
      w = next;
      iterations = it;
      if (history) history.push({ weights: w.flat(), change });
      if (change < tol) {
        converged = true;
        break;
      }
    }
  }
  const SW = computeSW(S, core.blocks, w);
  const C = computeC(SW, core.blocks, w);
  return { weights: w, SW, C, iterations, converged, history };
}
