/**
 * Gaussian copula approach to endogeneity (Park & Gupta 2012; Hult et al. 2018; Becker et al. 2022).
 *
 * For an endogenous construct Y with predictors X_1..X_k (construct scores of the PLS-SEM model),
 * the copula term of X_i is C_i = Φ^-1(H(X_i)), H = empirical CDF scaled by n/(n+1)
 * (i.e. rank/(n+1), ties get the highest rank). Each combination of copula terms is added to the
 * structural regression of Y as control function; significance comes from bootstrapping the whole
 * procedure (PLS-SEM estimation, scores, copula terms, regression) in every subsample.
 */
import type { BootstrapRaw, BootstrapSettings, ExtractAux, ParamDef, ParamPlan } from '../bootstrap/bootstrap';
import { summarizeBootstrap, ciLevels, formatLevel } from '../bootstrap/summary';
import { solve, type Mat } from '../linalg';
import type { CoreModel } from '../pls/core';
import type { PlsEstimates } from '../pls/estimate';
import type { PlsRun } from '../pls/pipeline';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import { buildPlsTables, SETTING_LABELS } from '../report/plsReport';
import { cramerVonMises } from '../stats/descriptive';
import { normalQuantile } from '../stats/distributions';

export interface CopulaAnalysis {
  kind: 'copula';
  /** Endogenous constructs (dependent variables) to analyse. */
  targets: string[];
}

export interface CopulaModelDef {
  target: number;
  predictors: number[];
  /** Predictors that receive a copula term. */
  copulas: number[];
  label: string;
}

/** Maximum number of predictors for which all copula combinations are estimated. */
export const MAX_FULL_COMBINATIONS = 5;

/** Copula term Φ^-1(rank/(n+1)) with the highest rank for ties. */
export function copulaTerm(x: ArrayLike<number>): Float64Array {
  const n = x.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const out = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && x[idx[j + 1]] === x[idx[i]]) j++;
    const h = (j + 1) / (n + 1);
    const z = normalQuantile(h);
    for (let t = i; t <= j; t++) out[idx[t]] = z;
    i = j + 1;
  }
  return out;
}

/** OLS with intercept; returns slopes, intercept and R². */
export function ols(y: ArrayLike<number>, X: ArrayLike<number>[]): { beta: number[]; intercept: number; r2: number } {
  const n = y.length;
  const q = X.length;
  const mean = (c: ArrayLike<number>) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += c[i];
    return s / n;
  };
  const my = mean(y);
  const mx = X.map(mean);
  const XtX: Mat = Array.from({ length: q }, () => new Array(q).fill(0));
  const Xty = new Array(q).fill(0);
  let yy = 0;
  for (let i = 0; i < n; i++) {
    const yi = y[i] - my;
    yy += yi * yi;
    for (let a = 0; a < q; a++) {
      const xa = X[a][i] - mx[a];
      Xty[a] += xa * yi;
      for (let b = 0; b <= a; b++) XtX[a][b] += xa * (X[b][i] - mx[b]);
    }
  }
  for (let a = 0; a < q; a++) for (let b = 0; b < a; b++) XtX[b][a] = XtX[a][b];
  const beta = solve(XtX, Xty);
  let r2 = 0;
  for (let a = 0; a < q; a++) r2 += beta[a] * Xty[a];
  return { beta, intercept: my - beta.reduce((s, b, a) => s + b * mx[a], 0), r2: r2 / yy };
}

function subsets(items: number[]): number[][] {
  const out: number[][] = [];
  const k = items.length;
  if (k <= MAX_FULL_COMBINATIONS) {
    for (let mask = 1; mask < 1 << k; mask++) out.push(items.filter((_, t) => mask & (1 << t)));
    out.sort((a, b) => a.length - b.length || a.join(',').localeCompare(b.join(','), undefined, { numeric: true }));
  } else {
    for (const i of items) out.push([i]);
    out.push([...items]);
  }
  return out;
}

export function copulaModels(core: CoreModel, analysis: CopulaAnalysis): CopulaModelDef[] {
  const models: CopulaModelDef[] = [];
  for (const name of analysis.targets) {
    const j = core.names.indexOf(name);
    if (j < 0 || core.pred[j].length === 0) continue;
    const P = [...core.pred[j]];
    models.push({ target: j, predictors: P, copulas: [], label: `${name}: without copulas` });
    for (const sset of subsets(P)) models.push({ target: j, predictors: P, copulas: sset, label: `${name}: GC(${sset.map((i) => core.names[i]).join(', ')})` });
  }
  return models;
}

export function buildCopulaParamPlan(core: CoreModel, analysis: CopulaAnalysis): ParamPlan & { models: CopulaModelDef[] } {
  const models = copulaModels(core, analysis);
  const defs: ParamDef[] = [];
  for (const m of models) {
    const y = core.names[m.target];
    for (const i of m.predictors) defs.push({ group: 'copula', label: `${m.label} | ${core.names[i]} -> ${y}` });
    for (const i of m.copulas) defs.push({ group: 'copula', label: `${m.label} | GC(${core.names[i]}) -> ${y}` });
  }
  const extract = (_est: PlsEstimates, out: Float64Array, offset: number, aux?: ExtractAux) => {
    if (!aux) throw new Error('Copula analysis needs construct scores.');
    const scores = aux.scores();
    const terms = new Map<number, Float64Array>();
    const term = (i: number) => {
      let t = terms.get(i);
      if (!t) {
        t = copulaTerm(scores[i]);
        terms.set(i, t);
      }
      return t;
    };
    let q = offset;
    for (const m of models) {
      const X = [...m.predictors.map((i) => scores[i]), ...m.copulas.map(term)];
      const { beta } = ols(scores[m.target], X);
      for (const b of beta) out[q++] = b;
    }
  };
  return { defs, extract, models };
}

// ---------------------------------------------------------------- report

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export function buildCopulaReport(run: PlsRun, raw: BootstrapRaw, settings: BootstrapSettings, analysis: CopulaAnalysis, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const core = run.estimates.core;
  const plan = buildCopulaParamPlan(core, analysis);
  const sum = summarizeBootstrap(raw, { alpha: settings.alpha, testType: settings.testType, ciMethod: settings.ciMethod });
  const [lo, hi] = ciLevels(settings.alpha, settings.testType);
  const T: Record<string, ResultTable> = {};
  const nav: NavNode[] = [];
  const warnings: string[] = [];
  const log: string[] = [];

  // normality pre-test of all predictors used
  const preds = [...new Set(plan.models.flatMap((m) => m.predictors))];
  T.normality = {
    id: 'normality',
    title: 'Normality pre-test (Cramér-von Mises)',
    rows: preds.map((i) => core.names[i]),
    cols: ['Test statistic', 'p value'],
    data: preds.map((i) => {
      const t = cramerVonMises(run.scores[i]);
      return [nn(t.statistic), nn(t.pValue)];
    }),
    threshold: ['none', 'pvalue'],
    note: 'Copula terms identify the endogeneity correction only for non-normally distributed predictors (p < significance level).',
  };
  for (const i of preds) {
    const p = cramerVonMises(run.scores[i]).pValue;
    if (!(p < settings.alpha)) warnings.push(`The scores of "${core.names[i]}" do not deviate significantly from normality (Cramér-von Mises p = ${p.toFixed(3)}); its copula term is weakly identified.`);
  }

  // one table per target
  const targetNodes: NavNode[] = [];
  let q = 0;
  const targets = [...new Set(plan.models.map((m) => m.target))];
  for (const j of targets) {
    const rows: string[] = [];
    const data: Cell[][] = [];
    for (const m of plan.models.filter((x) => x.target === j)) {
      const n = m.predictors.length + m.copulas.length;
      for (let t = 0; t < n; t++) {
        const s = sum.params[q];
        rows.push(raw.defs[q].label);
        data.push([nn(s.original), nn(s.mean), nn(s.sd), nn(s.t), nn(s.p), nn(s.ciLow), nn(s.ciHigh)]);
        q++;
      }
    }
    const id = `copula:${core.names[j]}`;
    T[id] = {
      id,
      title: `Gaussian copula models: ${core.names[j]}`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', 'Standard deviation (STDEV)', 'T statistics (|O/STDEV|)', 'P values', formatLevel(lo), formatLevel(hi)],
      data,
      threshold: ['none', 'none', 'none', 'none', 'pvalue', 'none', 'none'],
      note: 'Rows "GC(X) -> Y" are copula terms; a significant copula term indicates endogeneity of X. Path coefficients in a model with copulas are corrected for it.',
    };
    targetNodes.push({ label: core.names[j], tableId: id });
  }
  nav.push({ label: 'Final results', children: [{ label: 'Gaussian copula models', children: targetNodes }, { label: 'Normality pre-test', tableId: 'normality' }] });

  // the underlying PLS-SEM results
  const base = buildPlsTables(run, datasetName);
  for (const id of ['pathCoefficients', 'rSquare']) T[id] = base.tables[id];
  nav.push({ label: 'PLS-SEM results', children: [{ label: 'Path coefficients', tableId: 'pathCoefficients' }, { label: 'R-square', tableId: 'rSquare' }] });

  const s = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', run.prepared.n],
    ['Dependent variables', analysis.targets.join(', ')],
    ['Copula term', 'Φ^-1(rank / (n + 1))'],
    ['Subsamples', raw.B],
    ['Failed subsamples', raw.failed],
    ['Confidence interval method', settings.ciMethod === 'bca' ? 'BCa' : settings.ciMethod === 'studentized' ? 'Studentized' : 'Percentile'],
    ['Test type', settings.testType === 'twoTailed' ? 'Two-tailed' : 'One-tailed'],
    ['Significance level', settings.alpha],
    ['Random number seed', settings.seed],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[s.weightingScheme]],
  ];
  T.setting = { id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] };
  if (raw.failed > 0) warnings.push(`${raw.failed} subsample(s) could not be estimated and were excluded.`);
  log.push(`Gaussian copula approach with ${raw.B} bootstrap subsamples${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}.`);
  T.executionLog = { id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) };
  nav.push({ label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] });

  return { procedure: 'copula', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: base.overlay, log, warnings, alpha: settings.alpha };
}
