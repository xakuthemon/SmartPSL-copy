import { normalCdf } from './distributions';

export type NumArray = ArrayLike<number>;

export function finiteValues(x: NumArray): number[] {
  const out: number[] = [];
  for (let i = 0; i < x.length; i++) if (Number.isFinite(x[i])) out.push(x[i]);
  return out;
}

export function mean(x: NumArray): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return x.length ? s / x.length : NaN;
}

/** Sample variance (divisor n - 1). */
export function variance(x: NumArray, m = mean(x)): number {
  const n = x.length;
  if (n < 2) return NaN;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - m;
    s += d * d;
  }
  return s / (n - 1);
}

export function sd(x: NumArray, m = mean(x)): number {
  return Math.sqrt(variance(x, m));
}

export function sum(x: NumArray): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i];
  return s;
}

export function median(x: NumArray): number {
  return quantile(x, 0.5);
}

/**
 * Sample quantile, Hyndman & Fan type 7 (linear interpolation, R/NumPy default).
 * `sorted` may be passed when the data are already sorted ascending.
 */
export function quantile(x: NumArray, p: number, sorted = false): number {
  const n = x.length;
  if (n === 0) return NaN;
  const s = sorted ? x : Float64Array.from(x).sort();
  if (p <= 0) return s[0];
  if (p >= 1) return s[n - 1];
  const h = (n - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, n - 1);
  return s[lo] + (h - lo) * (s[hi] - s[lo]);
}

export type MomentEstimator = 'adjusted' | 'population';

/**
 * Skewness. 'adjusted' = adjusted Fisher–Pearson G1 (Excel SKEW, SPSS);
 * 'population' = g1 = m3 / m2^1.5.
 */
export function skewness(x: NumArray, estimator: MomentEstimator = 'adjusted'): number {
  const n = x.length;
  if (n < 3) return NaN;
  const m = mean(x);
  let m2 = 0;
  let m3 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n;
  m3 /= n;
  if (m2 === 0) return NaN;
  const g1 = m3 / Math.pow(m2, 1.5);
  if (estimator === 'population') return g1;
  return (Math.sqrt(n * (n - 1)) / (n - 2)) * g1;
}

/**
 * Excess kurtosis. 'adjusted' = G2 (Excel KURT, SPSS);
 * 'population' = g2 = m4 / m2^2 - 3.
 */
export function excessKurtosis(x: NumArray, estimator: MomentEstimator = 'adjusted'): number {
  const n = x.length;
  if (n < 4) return NaN;
  const m = mean(x);
  let m2 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - m;
    const d2 = d * d;
    m2 += d2;
    m4 += d2 * d2;
  }
  m2 /= n;
  m4 /= n;
  if (m2 === 0) return NaN;
  const g2 = m4 / (m2 * m2) - 3;
  if (estimator === 'population') return g2;
  return ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6);
}

/**
 * Cramér–von Mises test of normality with estimated mean and SD
 * (composite hypothesis). p-value: Stephens (1974) / D'Agostino & Stephens (1986)
 * approximation on the modified statistic W*(1 + 0.5/n), identical to R nortest::cvm.test.
 */
export function cramerVonMises(x: NumArray): { statistic: number; pValue: number } {
  const n = x.length;
  if (n < 8) return { statistic: NaN, pValue: NaN };
  const s = Float64Array.from(x).sort();
  const m = mean(s);
  const sdev = sd(s, m);
  if (!(sdev > 0)) return { statistic: NaN, pValue: NaN };
  let w = 1 / (12 * n);
  for (let i = 0; i < n; i++) {
    const p = normalCdf((s[i] - m) / sdev);
    const d = p - (2 * (i + 1) - 1) / (2 * n);
    w += d * d;
  }
  const ww = (1 + 0.5 / n) * w;
  let pval: number;
  if (ww < 0.0275) pval = 1 - Math.exp(-13.953 + 775.5 * ww - 12542.61 * ww * ww);
  else if (ww < 0.051) pval = 1 - Math.exp(-5.903 + 179.546 * ww - 1515.29 * ww * ww);
  else if (ww < 0.092) pval = Math.exp(0.886 - 31.62 * ww + 10.897 * ww * ww);
  else if (ww < 1.1) pval = Math.exp(1.111 - 34.242 * ww + 12.832 * ww * ww);
  else pval = 7.37e-10;
  return { statistic: w, pValue: pval };
}

/** Pearson correlation of two equally long arrays (complete cases assumed). */
export function correlation(x: NumArray, y: NumArray): number {
  const n = x.length;
  const mx = mean(x);
  const my = mean(y);
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx;
    const dy = y[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  return sxy / Math.sqrt(sxx * syy);
}

export interface IndicatorDescriptives {
  index: number;
  name: string;
  missing: number;
  n: number;
  mean: number;
  median: number;
  observedMin: number;
  observedMax: number;
  sd: number;
  excessKurtosis: number;
  skewness: number;
  cvmStatistic: number;
  cvmPValue: number;
}

export function describe(name: string, index: number, column: NumArray, estimator: MomentEstimator = 'adjusted'): IndicatorDescriptives {
  const v = finiteValues(column);
  const sorted = Float64Array.from(v).sort();
  const m = mean(sorted);
  const cvm = cramerVonMises(sorted);
  return {
    index,
    name,
    missing: column.length - v.length,
    n: v.length,
    mean: m,
    median: quantile(sorted, 0.5, true),
    observedMin: sorted.length ? sorted[0] : NaN,
    observedMax: sorted.length ? sorted[sorted.length - 1] : NaN,
    sd: sd(sorted, m),
    excessKurtosis: excessKurtosis(sorted, estimator),
    skewness: skewness(sorted, estimator),
    cvmStatistic: cvm.statistic,
    cvmPValue: cvm.pValue,
  };
}
