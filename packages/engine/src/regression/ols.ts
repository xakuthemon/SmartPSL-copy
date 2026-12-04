/**
 * Ordinary least squares with an intercept: unstandardized and standardized coefficients, classical
 * or heteroskedasticity-consistent (HC0–HC4) standard errors, t tests, confidence intervals,
 * R², adjusted R², the overall F test and VIF.
 */
import { inverseSPD, type Mat } from '../linalg';
import { fSf, studentTQuantile, studentTTwoTailedP } from '../stats/distributions';

export type HcType = 'none' | 'HC0' | 'HC1' | 'HC2' | 'HC3' | 'HC4';

export interface OlsResult {
  n: number;
  /** Number of predictors (without the intercept). */
  k: number;
  /** [intercept, b1, …, bk] */
  coef: number[];
  /** Covariance matrix of `coef`. */
  cov: Mat;
  se: number[];
  t: number[];
  p: number[];
  ciLow: number[];
  ciHigh: number[];
  /** Standardized coefficients b·SD(x)/SD(y) of the predictors (length k). */
  beta: number[];
  r2: number;
  r2adj: number;
  F: number;
  df1: number;
  df2: number;
  pF: number;
  /** Residual variance SSE / (n − k − 1). */
  mse: number;
  sse: number;
  sst: number;
  vif: number[];
  meanY: number;
  sdY: number;
  meansX: number[];
  sdsX: number[];
}

export interface OlsOptions {
  alpha?: number;
  hc?: HcType;
  /** Row subset (with repetitions) to use; all rows when omitted. */
  rows?: ArrayLike<number>;
  /** Skip the inference part (bootstrap fast path). */
  coefOnly?: boolean;
}

function gather(c: ArrayLike<number>, rows: ArrayLike<number> | undefined, n: number): Float64Array {
  if (!rows) return Float64Array.from(c);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = c[rows[i]];
  return out;
}

/** Correlation-matrix based VIFs of the columns. */
export function vifOf(cols: ArrayLike<number>[]): number[] {
  const k = cols.length;
  if (k === 0) return [];
  if (k === 1) return [1];
  const n = cols[0].length;
  const m = cols.map((c) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += c[i];
    return s / n;
  });
  const C: Mat = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let a = 0; a < k; a++)
    for (let b = 0; b <= a; b++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += (cols[a][i] - m[a]) * (cols[b][i] - m[b]);
      C[a][b] = C[b][a] = s;
    }
  const R = C.map((row, a) => row.map((v, b) => v / Math.sqrt(C[a][a] * C[b][b])));
  const inv = inverseSPD(R);
  return inv.map((row, a) => row[a]);
}

export function olsFit(yAll: ArrayLike<number>, Xall: ArrayLike<number>[], o: OlsOptions = {}): OlsResult {
  const n = o.rows ? o.rows.length : yAll.length;
  const k = Xall.length;
  const y = gather(yAll, o.rows, n);
  const X = Xall.map((c) => gather(c, o.rows, n));
  const p = k + 1;
  if (n <= p) throw new Error(`Too few observations (${n}) for a regression with ${k} predictor(s).`);
  const meanY = y.reduce((a, b) => a + b, 0) / n;
  const meansX = X.map((c) => c.reduce((a, b) => a + b, 0) / n);
  // centered cross products
  const XtX: Mat = Array.from({ length: k }, () => new Array(k).fill(0));
  const Xty = new Array(k).fill(0);
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const yi = y[i] - meanY;
    sst += yi * yi;
    for (let a = 0; a < k; a++) {
      const xa = X[a][i] - meansX[a];
      Xty[a] += xa * yi;
      const row = XtX[a];
      for (let b = 0; b <= a; b++) row[b] += xa * (X[b][i] - meansX[b]);
    }
  }
  for (let a = 0; a < k; a++) for (let b = 0; b < a; b++) XtX[b][a] = XtX[a][b];
  const XtXinv = k ? inverseSPD(XtX) : [];
  const b = XtXinv.map((row) => row.reduce((s, v, j) => s + v * Xty[j], 0));
  const intercept = meanY - b.reduce((s, v, j) => s + v * meansX[j], 0);
  const coef = [intercept, ...b];
  let sse = 0;
  const resid = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let f = intercept;
    for (let a = 0; a < k; a++) f += b[a] * X[a][i];
    const e = y[i] - f;
    resid[i] = e;
    sse += e * e;
  }
  const df2 = n - k - 1;
  const r2 = sst > 0 ? 1 - sse / sst : NaN;
  const r2adj = 1 - ((1 - r2) * (n - 1)) / df2;
  const sdY = Math.sqrt(sst / (n - 1));
  const sdsX = X.map((c, a) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += (c[i] - meansX[a]) ** 2;
    return Math.sqrt(s / (n - 1));
  });
  const beta = b.map((v, a) => (v * sdsX[a]) / sdY);
  const mse = sse / df2;
  const empty = new Array(p).fill(NaN);
  if (o.coefOnly)
    return { n, k, coef, cov: [], se: empty, t: empty, p: empty, ciLow: empty, ciHigh: empty, beta, r2, r2adj, F: NaN, df1: k, df2, pF: NaN, mse, sse, sst, vif: [], meanY, sdY, meansX, sdsX };

  // full design inverse (with intercept) for the covariance matrix
  const D = (i: number, a: number) => (a === 0 ? 1 : X[a - 1][i]);
  const XtXf: Mat = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < n; i++) for (let a = 0; a < p; a++) for (let c = 0; c <= a; c++) XtXf[a][c] += D(i, a) * D(i, c);
  for (let a = 0; a < p; a++) for (let c = 0; c < a; c++) XtXf[c][a] = XtXf[a][c];
  const Ainv = inverseSPD(XtXf);
  let cov: Mat;
  const hc = o.hc ?? 'none';
  if (hc === 'none') cov = Ainv.map((row) => row.map((v) => v * mse));
  else {
    const meat: Mat = Array.from({ length: p }, () => new Array(p).fill(0));
    for (let i = 0; i < n; i++) {
      // leverage h_i = x_i' (X'X)^-1 x_i
      let h = 0;
      for (let a = 0; a < p; a++) {
        let s = 0;
        for (let c = 0; c < p; c++) s += Ainv[a][c] * D(i, c);
        h += D(i, a) * s;
      }
      const e2 = resid[i] * resid[i];
      let w: number;
      if (hc === 'HC0') w = e2;
      else if (hc === 'HC1') w = (e2 * n) / df2;
      else if (hc === 'HC2') w = e2 / (1 - h);
      else if (hc === 'HC3') w = e2 / (1 - h) ** 2;
      else w = e2 / Math.pow(1 - h, Math.min(4, (n * h) / p));
      for (let a = 0; a < p; a++) for (let c = 0; c <= a; c++) meat[a][c] += w * D(i, a) * D(i, c);
    }
    for (let a = 0; a < p; a++) for (let c = 0; c < a; c++) meat[c][a] = meat[a][c];
    const AM = Ainv.map((row) => meat[0].map((_, c) => row.reduce((s, v, t) => s + v * meat[t][c], 0)));
    cov = AM.map((row) => Ainv[0].map((_, c) => row.reduce((s, v, t) => s + v * Ainv[t][c], 0)));
  }
  const se = cov.map((row, a) => Math.sqrt(row[a]));
  const t = coef.map((v, a) => v / se[a]);
  const pv = t.map((v) => studentTTwoTailedP(Math.abs(v), df2));
  const tq = studentTQuantile(1 - (o.alpha ?? 0.05) / 2, df2);
  let F: number;
  if (k === 0) F = NaN;
  else if (hc === 'none') F = (sst - sse) / k / mse;
  else {
    // Wald F test of all slopes with the robust covariance matrix
    const V = cov.slice(1).map((row) => row.slice(1));
    const Vi = inverseSPD(V);
    let q = 0;
    for (let a = 0; a < k; a++) for (let c = 0; c < k; c++) q += b[a] * Vi[a][c] * b[c];
    F = q / k;
  }
  return {
    n,
    k,
    coef,
    cov,
    se,
    t,
    p: pv,
    ciLow: coef.map((v, a) => v - tq * se[a]),
    ciHigh: coef.map((v, a) => v + tq * se[a]),
    beta,
    r2,
    r2adj,
    F,
    df1: k,
    df2,
    pF: k ? fSf(F, k, df2) : NaN,
    mse,
    sse,
    sst,
    vif: vifOf(X),
    meanY,
    sdY,
    meansX,
    sdsX,
  };
}
