/**
 * Necessary condition analysis (NCA; Dul 2016, Dul et al. 2020) on construct scores, as combined with
 * PLS-SEM by Richter et al. (2020): each predecessor of a target construct is a condition X for the
 * outcome Y (target scores). Ceilings: CE-FDH (step function through the upper-left peers) and CR-FDH
 * (OLS line through those peers). Effect size d = ceiling zone / scope (empirical scope). Bottleneck
 * tables give the condition level each outcome level requires. The permutation test re-pairs X and Y
 * (Y permuted with the stream (seed, r)) and counts permuted effect sizes ≥ the observed one.
 */
import { permuteCases } from '../groups/permutation';
import { computeIpma, type IpmaScope } from '../ipma/ipma';
import { unstandardize, type PlsRun } from '../pls/pipeline';
import { reachability } from '../report/plsReport';

export type NcaScoreType = 'unstandardized' | 'rescaled';
/** Bottleneck value display: percentage of the range, actual values or percentiles. */
export type NcaDisplay = 'percentRange' | 'actual' | 'percentile';

export interface NcaSettings {
  /** Outcome (target) construct. */
  target: string;
  /** Conditions: all predecessors (direct and indirect) or the direct predecessors of the target. */
  conditions: IpmaScope;
  /** Unstandardized construct scores or rescaled (0–100, IPMA) scores. */
  scores: NcaScoreType;
  /** Number of outcome steps of the bottleneck tables (rows 0, 100/steps, …, 100 %). */
  steps: number;
  bottleneckX: NcaDisplay;
  bottleneckY: NcaDisplay;
  /** Permutations of the significance test (0 = no test). */
  permutations: number;
  seed: number;
  /** Significance level (colouring of p values). */
  alpha: number;
  /** Indicator scale ranges for rescaled scores (as IPMA). */
  ranges?: Record<string, { min?: number | null; max?: number | null }>;
}

export const DEFAULT_NCA_SETTINGS: Omit<NcaSettings, 'target'> = {
  conditions: 'all',
  scores: 'unstandardized',
  steps: 10,
  bottleneckX: 'percentRange',
  bottleneckY: 'percentRange',
  permutations: 10000,
  seed: 1,
  alpha: 0.05,
};

export interface NcaScope {
  xLow: number;
  xHigh: number;
  yLow: number;
  yHigh: number;
  area: number;
}

export interface NcaCeiling {
  /** Ceiling zone: area of the scope above the ceiling. */
  zone: number;
  /** Effect size d = zone / scope. */
  effect: number;
  /** Cases above the ceiling. */
  above: number;
  /** Ceiling accuracy: percentage of cases on or below the ceiling. */
  accuracy: number;
  /** Ceiling fit: 100 − |d − d(CE-FDH)| / d(CE-FDH) · 100. */
  fit: number;
  /** CR-FDH line (NaN for CE-FDH or when the line is undefined). */
  slope: number;
  intercept: number;
  /** Permutation p value (NaN without a test). */
  p: number;
}

/** A bottleneck cell: required condition level (display units), 'NN' (not necessary) or 'NA' (outcome level not reachable). */
export type BottleneckCell = number | 'NN' | 'NA';

export interface NcaCondition {
  name: string;
  x: Float64Array;
  scope: NcaScope;
  peers: { x: number[]; y: number[] };
  ce: NcaCeiling;
  cr: NcaCeiling;
  bottleneckCe: BottleneckCell[];
  bottleneckCr: BottleneckCell[];
}

export interface NcaResult {
  target: string;
  settings: NcaSettings;
  y: Float64Array;
  conditions: NcaCondition[];
  /** Outcome levels of the bottleneck tables: label (display units) and outcome value. */
  levels: { label: number; value: number }[];
  /** Permutations run (0 = no test). */
  permutations: number;
  warnings: string[];
}

// ---------------------------------------------------------------- ceilings

export function ncaScope(x: ArrayLike<number>, y: ArrayLike<number>): NcaScope {
  let xLow = Infinity, xHigh = -Infinity, yLow = Infinity, yHigh = -Infinity;
  for (let i = 0; i < x.length; i++) {
    if (x[i] < xLow) xLow = x[i];
    if (x[i] > xHigh) xHigh = x[i];
    if (y[i] < yLow) yLow = y[i];
    if (y[i] > yHigh) yHigh = y[i];
  }
  return { xLow, xHigh, yLow, yHigh, area: (xHigh - xLow) * (yHigh - yLow) };
}

/** Order of the cases by X ascending, ties by Y descending. */
function upperLeftOrder(x: ArrayLike<number>, y: ArrayLike<number>): number[] {
  return Array.from({ length: x.length }, (_, i) => i).sort((a, b) => x[a] - x[b] || y[b] - y[a] || a - b);
}

/** CE-FDH peers: the upper-left corners of the free-disposal-hull step function (X and Y strictly increasing). */
export function cePeers(x: ArrayLike<number>, y: ArrayLike<number>): { x: number[]; y: number[] } {
  const px: number[] = [];
  const py: number[] = [];
  let top = -Infinity;
  for (const i of upperLeftOrder(x, y)) {
    if (y[i] > top) {
      top = y[i];
      px.push(x[i]);
      py.push(y[i]);
    }
  }
  return { x: px, y: py };
}

/** Area of the scope above the CE-FDH step function. */
export function ceZone(px: ArrayLike<number>, py: ArrayLike<number>, s: NcaScope): number {
  let z = 0;
  for (let k = 0; k < px.length; k++) {
    const next = k + 1 < px.length ? px[k + 1] : s.xHigh;
    z += (next - px[k]) * (s.yHigh - py[k]);
  }
  return z;
}

/** OLS line through the CE-FDH peers (CR-FDH); null with fewer than two peers. */
export function crLine(px: ArrayLike<number>, py: ArrayLike<number>): { slope: number; intercept: number } | null {
  const K = px.length;
  if (K < 2) return null;
  let mx = 0, my = 0;
  for (let k = 0; k < K; k++) {
    mx += px[k];
    my += py[k];
  }
  mx /= K;
  my /= K;
  let sxy = 0, sxx = 0;
  for (let k = 0; k < K; k++) {
    sxy += (px[k] - mx) * (py[k] - my);
    sxx += (px[k] - mx) ** 2;
  }
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx };
}

/** Area of the scope above the line y = intercept + slope·x (the line clipped to [yLow, yHigh]). */
export function lineZone(intercept: number, slope: number, s: NcaScope): number {
  const cuts = [s.xLow, s.xHigh];
  if (slope !== 0) for (const yv of [s.yLow, s.yHigh]) {
    const xc = (yv - intercept) / slope;
    if (xc > s.xLow && xc < s.xHigh) cuts.push(xc);
  }
  cuts.sort((a, b) => a - b);
  let z = 0;
  for (let k = 0; k + 1 < cuts.length; k++) {
    const u = cuts[k], v = cuts[k + 1];
    if (!(v > u)) continue;
    const c = intercept + slope * ((u + v) / 2);
    if (c <= s.yLow) z += (s.yHigh - s.yLow) * (v - u);
    else if (c < s.yHigh) z += (s.yHigh - intercept) * (v - u) - (slope * (v * v - u * u)) / 2;
  }
  return z;
}

/** Cases above the line (tolerance 1e-10 of the outcome range). */
export function casesAbove(x: ArrayLike<number>, y: ArrayLike<number>, intercept: number, slope: number, s: NcaScope): number {
  const tol = 1e-10 * (s.yHigh - s.yLow);
  let k = 0;
  for (let i = 0; i < x.length; i++) if (y[i] - (intercept + slope * x[i]) > tol) k++;
  return k;
}

function ceilings(x: ArrayLike<number>, y: ArrayLike<number>, s: NcaScope) {
  const peers = cePeers(x, y);
  const zCe = ceZone(peers.x, peers.y, s);
  const dCe = zCe / s.area;
  const n = x.length;
  const ce: NcaCeiling = { zone: zCe, effect: dCe, above: 0, accuracy: 100, fit: 100, slope: NaN, intercept: NaN, p: NaN };
  const line = crLine(peers.x, peers.y);
  let cr: NcaCeiling = { zone: NaN, effect: NaN, above: NaN, accuracy: NaN, fit: NaN, slope: NaN, intercept: NaN, p: NaN };
  if (line) {
    const zone = lineZone(line.intercept, line.slope, s);
    const effect = zone / s.area;
    const above = casesAbove(x, y, line.intercept, line.slope, s);
    cr = { zone, effect, above, accuracy: (100 * (n - above)) / n, fit: dCe > 0 ? 100 - (Math.abs(effect - dCe) / dCe) * 100 : NaN, slope: line.slope, intercept: line.intercept, p: NaN };
  }
  return { peers, ce, cr };
}

// ---------------------------------------------------------------- bottlenecks

/** Quantile of sorted data, linear interpolation between order statistics (type 7). */
function quantile7(sorted: ArrayLike<number>, p: number): number {
  const h = (sorted.length - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/** Outcome levels: k/steps of the range (k = 0..steps; the last level is the maximum) or the k/steps percentiles of Y. */
export function bottleneckLevels(y: ArrayLike<number>, s: NcaScope, steps: number, display: NcaDisplay): { label: number; value: number }[] {
  const sorted = Float64Array.from(y).sort();
  return Array.from({ length: steps + 1 }, (_, k) => {
    const p = k / steps;
    if (display === 'percentile') return { label: 100 * p, value: k === steps ? s.yHigh : quantile7(sorted, p) };
    const value = k === steps ? s.yHigh : s.yLow + p * (s.yHigh - s.yLow);
    return { label: display === 'actual' ? value : 100 * p, value };
  });
}

function displayX(xReq: number, x: ArrayLike<number>, s: NcaScope, display: NcaDisplay): number {
  if (display === 'actual') return xReq;
  if (display === 'percentRange') return (100 * (xReq - s.xLow)) / (s.xHigh - s.xLow);
  let k = 0;
  for (let i = 0; i < x.length; i++) if (x[i] < xReq) k++;
  return (100 * k) / x.length;
}

/** CE-FDH: smallest X whose ceiling reaches the level (X of the first peer with Y ≥ level). */
export function bottleneckCe(peers: { x: number[]; y: number[] }, x: ArrayLike<number>, s: NcaScope, levels: { value: number }[], display: NcaDisplay): BottleneckCell[] {
  return levels.map(({ value }) => {
    const k = peers.y.findIndex((v) => v >= value);
    if (k < 0) return 'NA';
    if (peers.x[k] <= s.xLow) return 'NN';
    return displayX(peers.x[k], x, s, display);
  });
}

/** CR-FDH: X where the ceiling line reaches the level; NN at or below the lowest X, NA beyond the highest X. */
export function bottleneckCr(line: { slope: number; intercept: number } | null, x: ArrayLike<number>, s: NcaScope, levels: { value: number }[], display: NcaDisplay): BottleneckCell[] {
  return levels.map(({ value }) => {
    if (!line || !(line.slope > 0)) return 'NA';
    const xReq = (value - line.intercept) / line.slope;
    if (xReq <= s.xLow) return 'NN';
    if (xReq > s.xHigh) return 'NA';
    return displayX(xReq, x, s, display);
  });
}

// ---------------------------------------------------------------- permutation test

/** Effect sizes (CE-FDH, CR-FDH) of X against a permuted Y, with X pre-sorted (tie groups of equal X). */
function makePermutedEffects(x: ArrayLike<number>, s: NcaScope) {
  const order = Array.from({ length: x.length }, (_, i) => i).sort((a, b) => x[a] - x[b] || a - b);
  const starts: number[] = [];
  for (let t = 0; t < order.length; t++) if (t === 0 || x[order[t]] !== x[order[t - 1]]) starts.push(t);
  starts.push(order.length);
  const px = new Float64Array(starts.length);
  const py = new Float64Array(starts.length);
  return (y: ArrayLike<number>): [number, number] => {
    let K = 0;
    let top = -Infinity;
    for (let g = 0; g + 1 < starts.length; g++) {
      let m = -Infinity;
      for (let t = starts[g]; t < starts[g + 1]; t++) if (y[order[t]] > m) m = y[order[t]];
      if (m > top) {
        top = m;
        px[K] = x[order[starts[g]]];
        py[K] = m;
        K++;
      }
    }
    const xs = px.subarray(0, K);
    const ys = py.subarray(0, K);
    const dCe = ceZone(xs, ys, s) / s.area;
    const line = crLine(xs, ys);
    const dCr = line ? lineZone(line.intercept, line.slope, s) / s.area : NaN;
    return [dCe, dCr];
  };
}

export interface NcaTestContext {
  y: Float64Array;
  effects: ((y: ArrayLike<number>) => [number, number])[];
  observed: [number, number][];
  /** Counts of permuted effect sizes ≥ the observed ones, per condition (CE-FDH, CR-FDH). */
  counts: [number, number][];
  done: number;
}

export function createNcaTest(res: NcaResult): NcaTestContext {
  return {
    y: res.y,
    effects: res.conditions.map((c) => makePermutedEffects(c.x, c.scope)),
    observed: res.conditions.map((c) => [c.ce.effect, c.cr.effect]),
    counts: res.conditions.map(() => [0, 0]),
    done: 0,
  };
}

/** Runs permutations [from, to): Y is shuffled with the stream (seed, r); every condition is paired with the same shuffled Y. */
export function runNcaPermutations(ctx: NcaTestContext, seed: number, from: number, to: number): void {
  const n = ctx.y.length;
  const perm = new Int32Array(n);
  const yp = new Float64Array(n);
  for (let r = from; r < to; r++) {
    permuteCases(seed, r, n, perm);
    for (let i = 0; i < n; i++) yp[i] = ctx.y[perm[i]];
    ctx.effects.forEach((f, c) => {
      const [dCe, dCr] = f(yp);
      if (dCe >= ctx.observed[c][0]) ctx.counts[c][0]++;
      if (dCr >= ctx.observed[c][1]) ctx.counts[c][1]++;
    });
    ctx.done++;
  }
}

/** Stores the p values (share of permuted effect sizes ≥ observed) in the result. */
export function finishNcaTest(res: NcaResult, ctx: NcaTestContext): NcaResult {
  const R = ctx.done;
  return {
    ...res,
    permutations: R,
    conditions: res.conditions.map((c, k) => ({
      ...c,
      ce: { ...c.ce, p: R ? ctx.counts[k][0] / R : NaN },
      cr: { ...c.cr, p: R && Number.isFinite(c.cr.effect) ? ctx.counts[k][1] / R : NaN },
    })),
  };
}

// ---------------------------------------------------------------- analysis

/** NCA of one condition X for the outcome Y. */
export function ncaPair(name: string, x: Float64Array, y: Float64Array, levels: { label: number; value: number }[], s: NcaSettings): NcaCondition {
  const scope = ncaScope(x, y);
  const { peers, ce, cr } = ceilings(x, y, scope);
  const line = Number.isFinite(cr.slope) ? { slope: cr.slope, intercept: cr.intercept } : null;
  return {
    name,
    x,
    scope,
    peers,
    ce,
    cr,
    bottleneckCe: bottleneckCe(peers, x, scope, levels, s.bottleneckX),
    bottleneckCr: bottleneckCr(line, x, scope, levels, s.bottleneckX),
  };
}

/** Construct scores (unstandardized or rescaled 0–100) of the target and its predecessors; the permutation test runs separately. */
export function computeNca(run: PlsRun, settings: NcaSettings): NcaResult {
  const core = run.estimates.core;
  const t = core.names.indexOf(settings.target);
  if (t < 0) throw new Error(`Target construct "${settings.target}" is not in the model.`);
  if (core.pred[t].length === 0) throw new Error(`"${settings.target}" has no predecessors; select an endogenous target construct.`);
  if (!Number.isInteger(settings.steps) || settings.steps < 1 || settings.steps > 100) throw new Error('The number of bottleneck steps must be a whole number from 1 to 100.');
  const warnings: string[] = [];
  let scores: Float64Array[];
  if (settings.scores === 'rescaled') {
    const ipma = computeIpma(run, { target: settings.target, scope: settings.conditions, ranges: settings.ranges });
    warnings.push(...ipma.warnings.filter((w) => !w.startsWith('Effect terms')));
    scores = ipma.scores;
  } else {
    scores = (run.unstandardized?.metric === 'unstandardized' ? run.unstandardized : unstandardize(run, 'unstandardized')).scores;
  }
  const reach = reachability(core);
  const candidates = settings.conditions === 'direct' ? [...core.pred[t]] : core.names.map((_, i) => i).filter((i) => i !== t && reach[i][t]);
  const termNames = new Set(run.plan.terms.map((x) => x.name));
  const skipped = candidates.filter((i) => termNames.has(core.names[i])).map((i) => core.names[i]);
  if (skipped.length) warnings.push(`Effect terms (${skipped.join(', ')}) are not conditions of the NCA: they have no measurement scale of their own.`);
  const selected = candidates.filter((i) => !termNames.has(core.names[i]));
  if (!selected.length) throw new Error(`"${settings.target}" has no predecessor that can serve as a condition.`);
  const y = Float64Array.from(scores[t]);
  const ys = ncaScope(y, y);
  if (!(ys.yHigh > ys.yLow)) throw new Error(`The scores of "${settings.target}" are constant; the NCA scope is empty.`);
  const levels = bottleneckLevels(y, ys, settings.steps, settings.bottleneckY);
  const conditions = selected.map((i) => {
    const x = Float64Array.from(scores[i]);
    const c = ncaPair(core.names[i], x, y, levels, settings);
    if (!(c.scope.area > 0)) warnings.push(`The scores of "${core.names[i]}" are constant; its effect size is undefined.`);
    if (!Number.isFinite(c.cr.slope)) warnings.push(`"${core.names[i]}": the CE-FDH ceiling has a single peer, so the CR-FDH line is undefined.`);
    return c;
  });
  return { target: settings.target, settings, y, conditions, levels, permutations: 0, warnings };
}
