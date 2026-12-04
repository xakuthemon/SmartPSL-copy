/**
 * Binary logistic regression by maximum likelihood (iteratively reweighted least squares):
 * coefficients, standard errors from the inverse Fisher information, Wald tests, odds ratios,
 * −2LL, likelihood-ratio test, McFadden / Cox–Snell / Nagelkerke R², information criteria and the
 * classification table.
 */
import { inverseSPD, solve, type Mat } from '../linalg';
import { chiSquareSf, normalQuantile } from '../stats/distributions';

export interface LogisticResult {
  n: number;
  k: number;
  /** [intercept, b1, …, bk] */
  coef: number[];
  se: number[];
  z: number[];
  /** Wald χ² = z² (df 1). */
  wald: number[];
  p: number[];
  oddsRatio: number[];
  orLow: number[];
  orHigh: number[];
  /** Log-likelihood of the model and of the intercept-only model. */
  ll: number;
  ll0: number;
  /** Likelihood-ratio χ² = 2·(LL − LL0), df = k. */
  lrChi2: number;
  lrDf: number;
  lrP: number;
  mcFadden: number;
  coxSnell: number;
  nagelkerke: number;
  aic: number;
  bic: number;
  iterations: number;
  converged: boolean;
  /** Classification at the cut value: [[TN, FP], [FN, TP]] (rows = observed 0/1, columns = predicted 0/1). */
  table: [[number, number], [number, number]];
  cut: number;
  /** Number of cases with outcome 1. */
  n1: number;
  /** Fitted probabilities (only when requested). */
  fitted?: Float64Array;
  warnings: string[];
}

export interface LogisticOptions {
  alpha?: number;
  rows?: ArrayLike<number>;
  maxIterations?: number;
  /** Convergence: max |Δb| below this value. */
  tolerance?: number;
  cut?: number;
  coefOnly?: boolean;
  fitted?: boolean;
}

/** Map a two-valued column to 0/1 (lower value = 0). Throws when the column is not dichotomous. */
export function binaryCoding(col: ArrayLike<number>, name: string): { y: Float64Array; zero: number; one: number } {
  const vals = [...new Set(Array.from(col).filter(Number.isFinite))].sort((a, b) => a - b);
  if (vals.length !== 2) throw new Error(`The dependent variable "${name}" of a logistic regression must have exactly two distinct values (found ${vals.length}).`);
  return { y: Float64Array.from(col, (v) => (v === vals[1] ? 1 : 0)), zero: vals[0], one: vals[1] };
}

export function logisticFit(yAll: ArrayLike<number>, Xall: ArrayLike<number>[], o: LogisticOptions = {}): LogisticResult {
  const n = o.rows ? o.rows.length : yAll.length;
  const k = Xall.length;
  const p = k + 1;
  const y = new Float64Array(n);
  const X: Float64Array[] = Xall.map(() => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    const r = o.rows ? o.rows[i] : i;
    y[i] = yAll[r];
    for (let a = 0; a < k; a++) X[a][i] = Xall[a][r];
  }
  let n1 = 0;
  for (let i = 0; i < n; i++) n1 += y[i];
  if (n1 === 0 || n1 === n) throw new Error('The dependent variable of the logistic regression has only one value in the data used.');
  const pbar = n1 / n;
  const ll0 = n1 * Math.log(pbar) + (n - n1) * Math.log(1 - pbar);
  const D = (i: number, a: number) => (a === 0 ? 1 : X[a - 1][i]);
  let b = new Array(p).fill(0);
  b[0] = Math.log(pbar / (1 - pbar));
  const maxIt = o.maxIterations ?? 100;
  const tol = o.tolerance ?? 1e-10;
  let it = 0;
  let converged = false;
  let info: Mat = [];
  const mu = new Float64Array(n);
  const eta = new Float64Array(n);
  const computeMu = () => {
    for (let i = 0; i < n; i++) {
      let e = 0;
      for (let a = 0; a < p; a++) e += b[a] * D(i, a);
      eta[i] = e;
      mu[i] = 1 / (1 + Math.exp(-e));
    }
  };
  computeMu();
  while (it < maxIt) {
    it++;
    info = Array.from({ length: p }, () => new Array(p).fill(0));
    const grad = new Array(p).fill(0);
    for (let i = 0; i < n; i++) {
      const w = mu[i] * (1 - mu[i]);
      const r = y[i] - mu[i];
      for (let a = 0; a < p; a++) {
        const da = D(i, a);
        grad[a] += da * r;
        for (let c = 0; c <= a; c++) info[a][c] += w * da * D(i, c);
      }
    }
    for (let a = 0; a < p; a++) for (let c = 0; c < a; c++) info[c][a] = info[a][c];
    const step = solve(info, grad);
    let maxStep = 0;
    for (let a = 0; a < p; a++) {
      b[a] += step[a];
      maxStep = Math.max(maxStep, Math.abs(step[a]));
    }
    computeMu();
    if (!b.every(Number.isFinite)) break;
    if (maxStep < tol) {
      converged = true;
      break;
    }
  }
  // information at the final estimates
  info = Array.from({ length: p }, () => new Array(p).fill(0));
  let ll = 0;
  for (let i = 0; i < n; i++) {
    const w = mu[i] * (1 - mu[i]);
    for (let a = 0; a < p; a++) for (let c = 0; c <= a; c++) info[a][c] += w * D(i, a) * D(i, c);
    // stable log-likelihood: y·η − log(1 + e^η)
    const e = eta[i];
    ll += y[i] * e - (e > 0 ? e + Math.log1p(Math.exp(-e)) : Math.log1p(Math.exp(e)));
  }
  for (let a = 0; a < p; a++) for (let c = 0; c < a; c++) info[c][a] = info[a][c];
  const warnings: string[] = [];
  if (!converged) warnings.push(`The maximum likelihood estimation did not converge within ${maxIt} iterations (possible complete or quasi-complete separation).`);
  const cut = o.cut ?? 0.5;
  const empty = new Array(p).fill(NaN);
  const lrChi2 = 2 * (ll - ll0);
  const base = {
    n,
    k,
    coef: [...b],
    ll,
    ll0,
    lrChi2,
    lrDf: k,
    lrP: k ? chiSquareSf(lrChi2, k) : NaN,
    mcFadden: 1 - ll / ll0,
    coxSnell: 1 - Math.exp((2 / n) * (ll0 - ll)),
    nagelkerke: (1 - Math.exp((2 / n) * (ll0 - ll))) / (1 - Math.exp((2 / n) * ll0)),
    aic: -2 * ll + 2 * p,
    bic: -2 * ll + Math.log(n) * p,
    iterations: it,
    converged,
    cut,
    n1,
    warnings,
  };
  const table: [[number, number], [number, number]] = [
    [0, 0],
    [0, 0],
  ];
  for (let i = 0; i < n; i++) table[y[i] === 1 ? 1 : 0][mu[i] >= cut ? 1 : 0]++;
  if (o.coefOnly)
    return { ...base, se: empty, z: empty, wald: empty, p: empty, oddsRatio: b.map(Math.exp), orLow: empty, orHigh: empty, table };
  const V = inverseSPD(info);
  const se = V.map((row, a) => Math.sqrt(row[a]));
  const z = b.map((v, a) => v / se[a]);
  const zq = normalQuantile(1 - (o.alpha ?? 0.05) / 2);
  return {
    ...base,
    se,
    z,
    wald: z.map((v) => v * v),
    p: z.map((v) => chiSquareSf(v * v, 1)),
    oddsRatio: b.map(Math.exp),
    orLow: b.map((v, a) => Math.exp(v - zq * se[a])),
    orHigh: b.map((v, a) => Math.exp(v + zq * se[a])),
    table,
    fitted: o.fitted ? Float64Array.from(mu) : undefined,
  };
}
