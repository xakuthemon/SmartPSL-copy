/**
 * Model comparison with information criteria (Sharma et al. 2019, 2021): BIC, AIC and the
 * Geweke–Meese criterion of a target construct in each model, and their Akaike weights
 * w_m = exp(−Δ_m/2) / Σ exp(−Δ_l/2) with Δ_m = criterion_m − min criterion.
 */
import type { PlsRun } from '../pls/pipeline';

export interface ModelComparisonRow {
  model: string;
  n: number;
  /** Number of predictors of the target construct. */
  k: number;
  r2: number;
  r2adj: number;
  bic: number;
  aic: number;
  gm: number;
  bicWeight: number;
  aicWeight: number;
  gmWeight: number;
}

export interface ModelComparisonResult {
  target: string;
  rows: ModelComparisonRow[];
  /** Model with the smallest BIC. */
  best: string;
  warnings: string[];
}

export function akaikeWeights(values: number[]): number[] {
  const finite = values.filter((v) => Number.isFinite(v));
  if (!finite.length) return values.map(() => NaN);
  const min = Math.min(...finite);
  const e = values.map((v) => (Number.isFinite(v) ? Math.exp(-(v - min) / 2) : 0));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

export function compareModels(entries: { label: string; run: PlsRun }[], target: string): ModelComparisonResult {
  if (entries.length < 2) throw new Error('Select at least two models.');
  const warnings: string[] = [];
  const base = entries.map(({ label, run }) => {
    const est = run.estimates;
    const j = est.core.names.indexOf(target);
    if (j < 0) throw new Error(`Model "${label}" has no construct "${target}".`);
    if (est.core.pred[j].length === 0) throw new Error(`"${target}" is exogenous in model "${label}"; select a construct that is endogenous in every model.`);
    const sel = est.selection?.[j];
    if (!sel) throw new Error(`Model "${label}": information criteria are not available.`);
    return { model: label, n: run.prepared.n, k: est.core.pred[j].length, r2: est.structural.r2[j], r2adj: est.structural.r2adj[j], bic: sel.bic, aic: sel.aic, gm: sel.gm };
  });
  if (new Set(base.map((b) => b.n)).size > 1) warnings.push('The models use different numbers of cases (casewise deletion); the criteria are comparable only on identical cases.');
  const wb = akaikeWeights(base.map((b) => b.bic));
  const wa = akaikeWeights(base.map((b) => b.aic));
  const wg = akaikeWeights(base.map((b) => b.gm));
  const rows = base.map((b, m) => ({ ...b, bicWeight: wb[m], aicWeight: wa[m], gmWeight: wg[m] }));
  const best = rows.reduce((a, b) => (b.bic < a.bic ? b : a)).model;
  return { target, rows, best, warnings };
}
