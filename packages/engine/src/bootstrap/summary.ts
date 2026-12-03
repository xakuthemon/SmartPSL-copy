/**
 * Bootstrap summary statistics: O, M, SD (B - 1), t = |O/SD|, p (Student t, df = B - 1),
 * percentile / studentized / BCa confidence intervals, bias-corrected intervals, histograms.
 */
import { normalCdf, normalQuantile, studentTOneTailedP, studentTTwoTailedP } from '../stats/distributions';
import { quantile } from '../stats/descriptive';
import type { BootstrapRaw, CiMethod, TestType } from './bootstrap';

export interface ParamSummary {
  original: number;
  mean: number;
  sd: number;
  t: number;
  p: number;
  ciLow: number;
  ciHigh: number;
  bias: number;
  bcLow: number;
  bcHigh: number;
  valid: number;
}

export interface SummaryOptions {
  alpha: number;
  testType: TestType;
  ciMethod: CiMethod;
}

/** Probability levels for the interval bounds. */
export function ciLevels(alpha: number, testType: TestType): [number, number] {
  return testType === 'twoTailed' ? [alpha / 2, 1 - alpha / 2] : [alpha, 1 - alpha];
}

export function formatLevel(p: number): string {
  const v = p * 100;
  return `${Number.isInteger(Math.round(v * 10) / 10) ? v.toFixed(1) : String(Math.round(v * 100) / 100)}%`;
}

function column(values: Float64Array, B: number, P: number, q: number): number[] {
  const out: number[] = [];
  for (let b = 0; b < B; b++) {
    const v = values[b * P + q];
    if (Number.isFinite(v)) out.push(v);
  }
  return out;
}

export function summarizeParameter(samples: number[], original: number, opts: SummaryOptions, extra: { jack?: number[]; tStar?: number[] } = {}): ParamSummary {
  const B = samples.length;
  const sorted = Float64Array.from(samples).sort();
  let s = 0;
  for (const v of samples) s += v;
  const mean = s / B;
  let ss = 0;
  for (const v of samples) ss += (v - mean) ** 2;
  const sd = Math.sqrt(ss / (B - 1));
  const t = Math.abs(original / sd);
  const df = B - 1;
  const p = opts.testType === 'twoTailed' ? studentTTwoTailedP(t, df) : studentTOneTailedP(t, df);
  const [lo, hi] = ciLevels(opts.alpha, opts.testType);
  const zLo = normalQuantile(lo);
  const zHi = normalQuantile(hi);
  // bias-corrected (always reported)
  let below = 0;
  for (const v of samples) if (v < original) below++;
  const z0 = normalQuantile(below / B);
  const bcLow = Number.isFinite(z0) ? quantile(sorted, normalCdf(2 * z0 + zLo), true) : NaN;
  const bcHigh = Number.isFinite(z0) ? quantile(sorted, normalCdf(2 * z0 + zHi), true) : NaN;
  let ciLow: number;
  let ciHigh: number;
  if (opts.ciMethod === 'bca' && extra.jack && extra.jack.length > 2 && Number.isFinite(z0)) {
    const jm = extra.jack.reduce((a, b) => a + b, 0) / extra.jack.length;
    let num = 0;
    let den = 0;
    for (const v of extra.jack) {
      const d = jm - v;
      num += d * d * d;
      den += d * d;
    }
    const a = den > 0 ? num / (6 * Math.pow(den, 1.5)) : 0;
    const adj = (z: number) => normalCdf(z0 + (z0 + z) / (1 - a * (z0 + z)));
    ciLow = quantile(sorted, adj(zLo), true);
    ciHigh = quantile(sorted, adj(zHi), true);
  } else if (opts.ciMethod === 'studentized' && extra.tStar && extra.tStar.length > 2) {
    const ts = Float64Array.from(extra.tStar.filter(Number.isFinite)).sort();
    ciLow = original - quantile(ts, hi, true) * sd;
    ciHigh = original - quantile(ts, lo, true) * sd;
  } else {
    ciLow = quantile(sorted, lo, true);
    ciHigh = quantile(sorted, hi, true);
  }
  return { original, mean, sd, t, p, ciLow, ciHigh, bias: mean - original, bcLow, bcHigh, valid: B };
}

export interface BootstrapSummary {
  params: ParamSummary[];
  fit: { original: number; mean: number; q95: number; q99: number }[] | null;
  histograms: { min: number; max: number; counts: number[] }[];
}

export function summarizeBootstrap(raw: BootstrapRaw, opts: SummaryOptions, bins = 40): BootstrapSummary {
  const { B, P } = raw;
  const params: ParamSummary[] = [];
  const histograms: BootstrapSummary['histograms'] = [];
  const nJack = raw.jackknife ? raw.jackknife.length / P : 0;
  for (let q = 0; q < P; q++) {
    const samples = column(raw.values, B, P, q);
    const extra: { jack?: number[]; tStar?: number[] } = {};
    if (raw.jackknife) extra.jack = column(raw.jackknife, nJack, P, q);
    if (raw.tStar) extra.tStar = column(raw.tStar, B, P, q);
    params.push(samples.length > 1 ? summarizeParameter(samples, raw.original[q], opts, extra) : emptySummary(raw.original[q]));
    histograms.push(histogram(samples, bins));
  }
  let fit: BootstrapSummary['fit'] = null;
  if (raw.fit && raw.originalFit) {
    fit = raw.originalFit.map((o, k) => {
      const v = Float64Array.from(column(raw.fit!, B, 6, k)).sort();
      const m = v.reduce((a, b) => a + b, 0) / v.length;
      return { original: o, mean: m, q95: quantile(v, 0.95, true), q99: quantile(v, 0.99, true) };
    });
  }
  return { params, fit, histograms };
}

function emptySummary(o: number): ParamSummary {
  return { original: o, mean: NaN, sd: NaN, t: NaN, p: NaN, ciLow: NaN, ciHigh: NaN, bias: NaN, bcLow: NaN, bcHigh: NaN, valid: 0 };
}

export function histogram(values: number[], bins: number): { min: number; max: number; counts: number[] } {
  if (values.length === 0) return { min: 0, max: 0, counts: [] };
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const counts = new Array(bins).fill(0);
  const w = (max - min) / bins || 1;
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v - min) / w))]++;
  return { min, max, counts };
}
