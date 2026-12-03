/**
 * Importance-performance map analysis (Ringle & Sarstedt 2016).
 *
 * Indicators are rescaled to 0–100 with (x − min)/(max − min)·100 (min/max: user values or the
 * observed range). Outer weights are unstandardized for the rescaled indicators (w / SD) and
 * normalized to sum to 1 per construct; the rescaled construct scores are the weighted sums.
 * Performance = mean rescaled score; importance = unstandardized total effect on the target
 * (rescaled metric). Indicator importance = rescaled weight × total effect of its construct.
 */
import type { Mat } from '../linalg';
import type { PlsRun } from '../pls/pipeline';
import { totalEffects } from '../pls/structural';
import { reachability } from '../report/plsReport';

export type IpmaScope = 'all' | 'direct';

export interface IpmaSettings {
  target: string;
  /** All predecessors (direct and indirect) or direct predecessors of the target. */
  scope: IpmaScope;
  /** Indicator -> scale range; the observed minimum / maximum is used where a bound is missing. */
  ranges?: Record<string, { min?: number | null; max?: number | null }>;
}

export interface IpmaEntry {
  name: string;
  importance: number;
  performance: number;
}

export interface IpmaIndicatorEntry extends IpmaEntry {
  construct: string;
}

export interface IpmaResult {
  target: string;
  scope: IpmaScope;
  /** Constructs in the analysis (predecessors of the target). */
  constructs: IpmaEntry[];
  indicators: IpmaIndicatorEntry[];
  /** Performance of every construct (core order). */
  performance: number[];
  /** Mean rescaled value of every final-stage indicator (core indicator order). */
  indicatorPerformance: number[];
  /** Rescaled (unstandardized, normalized) outer weights per block. */
  weights: number[][];
  /** Unstandardized path coefficients and total effects in the 0–100 metric. */
  B: Mat;
  total: Mat;
  ranges: { name: string; min: number; max: number; observedMin: number; observedMax: number }[];
  /** Rescaled construct scores (0–100). */
  scores: Float64Array[];
  warnings: string[];
}

export function computeIpma(run: PlsRun, settings: IpmaSettings): IpmaResult {
  const est = run.estimates;
  const core = est.core;
  const t = core.names.indexOf(settings.target);
  if (t < 0) throw new Error(`Target construct "${settings.target}" is not in the model.`);
  if (core.pred[t].length === 0) throw new Error(`"${settings.target}" has no predecessors; select an endogenous target construct.`);
  const n = run.prepared.n;
  const warnings: string[] = [];

  // indicator ranges and rescaled moments
  const ranges = core.indicatorNames.map((name, k) => {
    const col = run.scoreColumns[k];
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < col.length; i++) {
      if (col[i] < lo) lo = col[i];
      if (col[i] > hi) hi = col[i];
    }
    const user = settings.ranges?.[name];
    const min = user?.min ?? lo;
    const max = user?.max ?? hi;
    if (!(max > min)) throw new Error(`Indicator "${name}": the scale maximum must exceed the minimum.`);
    if (lo < min || hi > max) warnings.push(`Indicator "${name}" has values outside its scale range [${min}, ${max}]; rescaled values leave 0–100.`);
    return { name, min, max, observedMin: lo, observedMax: hi };
  });
  const { means, sds } = run.moments;
  const meanR = ranges.map((r, k) => ((means[k] - r.min) / (r.max - r.min)) * 100);
  const sdR = ranges.map((r, k) => (sds[k] / (r.max - r.min)) * 100);

  // rescaled weights: w / SD of the rescaled indicator, normalized per construct
  const c = core.blocks.map((b, j) => b.reduce((s, k, pos) => s + est.pls.weights[j][pos] / sdR[k], 0));
  const weights = core.blocks.map((b, j) => b.map((k, pos) => est.pls.weights[j][pos] / sdR[k] / c[j]));
  core.blocks.forEach((b, j) =>
    b.forEach((k, pos) => {
      if (weights[j][pos] < 0) warnings.push(`Indicator "${core.indicatorNames[k]}" of "${core.names[j]}" has a negative rescaled outer weight (${weights[j][pos].toFixed(3)}); IPMA assumes positive weights.`);
    }),
  );
  const performance = core.blocks.map((b, j) => b.reduce((s, k, pos) => s + weights[j][pos] * meanR[k], 0));
  const scores = core.blocks.map((b, j) => {
    const y = new Float64Array(n);
    b.forEach((k, pos) => {
      const r = ranges[k];
      const w = weights[j][pos];
      const x = run.scoreColumns[k];
      for (let i = 0; i < n; i++) y[i] += (w * (x[i] - r.min) * 100) / (r.max - r.min);
    });
    return y;
  });

  // unstandardized structural model in the rescaled metric: SD of rescaled construct j = 1/|c_j|
  const Bstd = est.standardizedB ?? est.structural.B;
  const sdY = c.map((cj) => 1 / Math.abs(cj));
  const B: Mat = Bstd.map((row, i) => row.map((b, j) => (b === 0 ? 0 : (b * sdY[j]) / sdY[i])));
  const { total } = totalEffects(B);

  const reach = reachability(core);
  const candidates = settings.scope === 'direct' ? [...core.pred[t]] : core.names.map((_, i) => i).filter((i) => i !== t && reach[i][t]);
  // interaction / quadratic terms have no measurement scale of their own: they stay in the model but not in the map
  const termNames = new Set(run.plan.terms.map((x) => x.name));
  const selected = candidates.filter((i) => !termNames.has(core.names[i]));
  const skipped = candidates.filter((i) => termNames.has(core.names[i])).map((i) => core.names[i]);
  if (skipped.length) warnings.push(`Effect terms (${skipped.join(', ')}) are not shown in the IPMA: they have no 0–100 performance scale.`);
  const constructs = selected.map((i) => ({ name: core.names[i], importance: total[i][t], performance: performance[i] }));
  const indicators: IpmaIndicatorEntry[] = [];
  for (const i of selected)
    core.blocks[i].forEach((k, pos) =>
      indicators.push({ name: core.indicatorNames[k], construct: core.names[i], importance: weights[i][pos] * total[i][t], performance: meanR[k] }),
    );
  if (run.consistent) warnings.push('IPMA uses the composite (PLS) weights; importance values come from the consistent path coefficients.');
  return { target: settings.target, scope: settings.scope, constructs, indicators, performance, indicatorPerformance: meanR, weights, B, total, ranges, scores, warnings };
}
