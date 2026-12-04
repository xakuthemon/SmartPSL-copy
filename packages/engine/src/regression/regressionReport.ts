/**
 * Reports of regression models: linear regression (OLS) and its bootstrap, logistic regression and
 * its bootstrap, and PROCESS (Hayes) path analysis.
 */
import { drawIndices } from '../bootstrap/bootstrap';
import type { TestType } from '../bootstrap/bootstrap';
import { SETTING_LABELS } from '../report/plsReport';
import { logTable, resampleGroupTables, settingTable, summarizeResample, type ResampleDef, type ResampleRaw } from '../report/resampleTables';
import type { Cell, DiagramOverlay, NavNode, ReportData, ResultTable, SimpleSlope } from '../report/types';
import { formatLevel } from '../bootstrap/summary';
import { binaryCoding, logisticFit, type LogisticResult } from './logistic';
import { olsFit, type HcType } from './ols';
import {
  estimatePathModel,
  indirectPaths,
  pathOrder,
  totalEffectsOf,
  type CompositeScore,
  type PathEstimates,
  type PathModel,
  type ScoreMetric,
} from './pathModel';
import { processInterval, processModel, runProcessSamples, type ProcessSettings } from './process';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export interface RegressionSettings {
  metric: ScoreMetric;
  composite: CompositeScore;
  hc: HcType;
  alpha: number;
}

export const DEFAULT_REGRESSION_SETTINGS: RegressionSettings = { metric: 'unstandardized', composite: 'mean', hc: 'none', alpha: 0.05 };

export interface LogisticSettings {
  /** Classification cut value. */
  cut: number;
  alpha: number;
  maxIterations: number;
}

export const DEFAULT_LOGISTIC_SETTINGS: LogisticSettings = { cut: 0.5, alpha: 0.05, maxIterations: 100 };

export interface RegressionBootstrapSettings {
  subsamples: number;
  alpha: number;
  testType: TestType;
  seed: number;
}

export const METRIC_LABEL: Record<ScoreMetric, string> = { unstandardized: 'Unstandardized', meanCentered: 'Mean-centered', standardized: 'Standardized' };
const HC_LABEL: Record<HcType, string> = { none: 'Ordinary (homoskedastic)', HC0: 'HC0 (White)', HC1: 'HC1', HC2: 'HC2', HC3: 'HC3', HC4: 'HC4' };

const names = (pm: PathModel) => pm.vars.map((v) => v.name);

/**
 * Simple slopes of the two-way interactions in standard deviation units: the equation is refitted on
 * standardized scores with products of the standardized factors (other variables at their means).
 */
export function pathModelSlopes(pm: PathModel): SimpleSlope[] {
  const nm = names(pm);
  const z = (c: Float64Array) => {
    const n = c.length;
    const m = c.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(c.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
    return Float64Array.from(c, (v) => (v - m) / sd);
  };
  const std = pm.vars.map((v, i) => (v.kind === 'standard' ? z(pm.rawScores[i]) : null));
  const cols = pm.vars.map((v, i) => std[i] ?? Float64Array.from({ length: pm.n }, (_, r) => v.factors.reduce((acc, f) => acc * std[f]![r], 1)));
  const out: SimpleSlope[] = [];
  for (const y of pm.endogenous)
    for (const t of pm.pred[y]) {
      const tv = pm.vars[t];
      if (tv.kind !== 'interaction' || tv.factors.length !== 2) continue;
      const [x, m] = tv.factors;
      const preds = pm.pred[y];
      if (!preds.includes(x) || !preds.includes(m)) continue;
      try {
        const fit = olsFit(
          cols[y],
          preds.map((a) => cols[a]),
          { coefOnly: true },
        );
        out.push({ term: tv.name, target: nm[y], predictor: nm[x], moderator: nm[m], bX: fit.coef[preds.indexOf(x) + 1], bM: fit.coef[preds.indexOf(m) + 1], bXM: fit.coef[preds.indexOf(t) + 1], intercept: fit.coef[0] });
      } catch {
        // singular standardized design: no slope plot
      }
    }
  return out;
}

function scoreTables(pm: PathModel, add: (t: ResultTable) => void): NavNode {
  const nm = names(pm);
  const rows = Array.from(pm.prepared.rowIndex, (i) => String(i + 1));
  add({ id: 'scores', title: 'Construct scores', rows, cols: nm, data: rows.map((_, i) => pm.columns.map((c) => nn(c[i]))), corner: 'Case', note: `${METRIC_LABEL[pm.metric]} composite scores (${pm.composite === 'mean' ? 'mean' : 'sum'} of the indicators); effect terms are products of these scores.` });
  const desc = pm.columns.map((c) => {
    const n = c.length;
    const m = c.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(c.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
    let mn = Infinity;
    let mx = -Infinity;
    for (const v of c) {
      mn = Math.min(mn, v);
      mx = Math.max(mx, v);
    }
    return [m, sd, mn, mx, n];
  });
  add({ id: 'scoreDescriptives', title: 'Descriptives of construct scores', rows: nm, cols: ['Mean', 'Standard deviation', 'Min', 'Max', 'Observations'], data: desc.map((r) => r.map(nn)), integerCols: [4], corner: 'Construct' });
  const corr = pm.columns.map((a, i) =>
    pm.columns.map((b, j) => {
      if (i === j) return 1;
      const n = a.length;
      const ma = a.reduce((s, v) => s + v, 0) / n;
      const mb = b.reduce((s, v) => s + v, 0) / n;
      let sab = 0;
      let saa = 0;
      let sbb = 0;
      for (let r = 0; r < n; r++) {
        sab += (a[r] - ma) * (b[r] - mb);
        saa += (a[r] - ma) ** 2;
        sbb += (b[r] - mb) ** 2;
      }
      return sab / Math.sqrt(saa * sbb);
    }),
  );
  add({ id: 'scoreCorrelations', title: 'Construct score correlations', rows: nm, cols: nm, data: corr.map((r) => r.map(nn)), matrix: { sep: ' <-> ', valueTitle: 'Correlation', lowerOnly: true } });
  return {
    label: 'Model and data',
    children: [
      { label: 'Construct scores', tableId: 'scores' },
      { label: 'Descriptives', tableId: 'scoreDescriptives' },
      { label: 'Correlations', tableId: 'scoreCorrelations' },
    ],
  };
}

function baseOverlay(pm: PathModel): DiagramOverlay {
  const ov: DiagramOverlay = { constructs: {}, paths: {}, outer: {} };
  pm.vars.forEach((v) => {
    ov.constructs[v.name] = {};
    for (const ind of v.indicators) ov.outer[`${v.name}|${ind}`] = { weight: pm.composite === 'mean' ? 1 / v.indicators.length : 1 };
  });
  return ov;
}

function dataSettingRows(pm: PathModel, datasetName: string): [string, Cell][] {
  return [
    ['Data file', datasetName],
    ['Construct scores', pm.composite === 'mean' ? 'Mean of the indicators (equal weights)' : 'Sum of the indicators (equal weights)'],
    ['Data metric', METRIC_LABEL[pm.metric]],
    ['Missing value treatment', SETTING_LABELS.missing[pm.prepared.treatment]],
    ['Observations used', pm.n],
  ];
}

/** f² of every predictor: refit without it on the same scores. */
function fSquares(pm: PathModel, est: PathEstimates): Map<string, number> {
  const out = new Map<string, number>();
  for (const eq of est.equations)
    eq.preds.forEach((a) => {
      const reduced = eq.preds.filter((x) => x !== a);
      const r2ex = reduced.length
        ? olsFit(
            pm.columns[eq.target],
            reduced.map((x) => pm.columns[x]),
            { coefOnly: true },
          ).r2
        : 0;
      out.set(`${a},${eq.target}`, (eq.fit.r2 - r2ex) / (1 - eq.fit.r2));
    });
  return out;
}

export function buildRegressionReport(pm: PathModel, est: PathEstimates, s: RegressionSettings, title: string, datasetName = 'Dataset'): ReportData {
  const nm = names(pm);
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const lo = formatLevel(s.alpha / 2);
  const hi = formatLevel(1 - s.alpha / 2);
  const coefRows: string[] = [];
  const coefData: Cell[][] = [];
  for (const eq of est.equations) {
    const f = eq.fit;
    coefRows.push(`Intercept -> ${nm[eq.target]}`);
    coefData.push([nn(f.coef[0]), nn(f.se[0]), null, nn(f.t[0]), nn(f.p[0]), nn(f.ciLow[0]), nn(f.ciHigh[0]), null]);
    eq.preds.forEach((a, t) => {
      coefRows.push(`${nm[a]} -> ${nm[eq.target]}`);
      coefData.push([nn(f.coef[t + 1]), nn(f.se[t + 1]), nn(f.beta[t]), nn(f.t[t + 1]), nn(f.p[t + 1]), nn(f.ciLow[t + 1]), nn(f.ciHigh[t + 1]), nn(f.vif[t])]);
    });
  }
  add({
    id: 'coefficients',
    title: 'Regression coefficients',
    rows: coefRows,
    cols: ['Unstandardized coefficient', 'Standard error', 'Standardized coefficient', 'T value', 'P value', lo, hi, 'VIF'],
    data: coefData,
    threshold: ['none', 'none', 'none', 'none', 'pvalue', 'none', 'none', 'vif'],
    corner: 'Path',
    note: `t tests with n − k − 1 degrees of freedom; ${HC_LABEL[s.hc]} standard errors.`,
  });
  const matrixOf = (M: number[][], id: string, title2: string, valueTitle: string) =>
    add({ id, title: title2, rows: nm, cols: nm, data: nm.map((_, a) => nm.map((__, b) => (pm.pred[b].includes(a) ? nn(M[a][b]) : null))), matrix: { sep: ' -> ', valueTitle } });
  matrixOf(est.Bstd, 'pathCoefficients', 'Path coefficients (standardized)', 'Path coefficients');
  matrixOf(est.B, 'unstdCoefficients', 'Path coefficients (unstandardized)', 'Unstandardized coefficients');
  const order = pathOrder(pm);
  const Tu = totalEffectsOf(est.B, order);
  const Ts = totalEffectsOf(est.Bstd, order);
  const paths = indirectPaths(pm);
  const finalNav: NavNode[] = [
    { label: 'Regression coefficients', tableId: 'coefficients' },
    { label: 'Path coefficients', tableId: 'pathCoefficients' },
    { label: 'Unstandardized coefficients', tableId: 'unstdCoefficients' },
  ];
  if (paths.length) {
    const prod = (M: number[][], p: number[]) => p.slice(1).reduce((acc, v, i) => acc * M[p[i]][v], 1);
    add({
      id: 'specificIndirect',
      title: 'Specific indirect effects',
      rows: paths.map((p) => p.map((i) => nm[i]).join(' -> ')),
      cols: ['Standardized', 'Unstandardized'],
      data: paths.map((p) => [nn(prod(est.Bstd, p)), nn(prod(est.B, p))]),
      corner: 'Path',
    });
    const pairs: [number, number][] = [];
    for (const p of paths) if (!pairs.some(([a, b]) => a === p[0] && b === p[p.length - 1])) pairs.push([p[0], p[p.length - 1]]);
    add({
      id: 'totalIndirect',
      title: 'Total indirect effects',
      rows: pairs.map(([a, b]) => `${nm[a]} -> ${nm[b]}`),
      cols: ['Standardized', 'Unstandardized'],
      data: pairs.map(([a, b]) => [nn(Ts[a][b] - (pm.pred[b].includes(a) ? est.Bstd[a][b] : 0)), nn(Tu[a][b] - (pm.pred[b].includes(a) ? est.B[a][b] : 0))]),
      corner: 'Effect',
    });
    add({
      id: 'totalEffects',
      title: 'Total effects',
      rows: pairs.concat(est.equations.flatMap((eq) => eq.preds.filter((a) => !pairs.some(([x, y]) => x === a && y === eq.target)).map((a) => [a, eq.target] as [number, number]))).map(([a, b]) => `${nm[a]} -> ${nm[b]}`),
      cols: ['Standardized', 'Unstandardized'],
      data: pairs
        .concat(est.equations.flatMap((eq) => eq.preds.filter((a) => !pairs.some(([x, y]) => x === a && y === eq.target)).map((a) => [a, eq.target] as [number, number])))
        .map(([a, b]) => [nn(Ts[a][b]), nn(Tu[a][b])]),
      corner: 'Effect',
    });
    finalNav.push({ label: 'Specific indirect effects', tableId: 'specificIndirect' }, { label: 'Total indirect effects', tableId: 'totalIndirect' }, { label: 'Total effects', tableId: 'totalEffects' });
  }
  const endoNames = est.equations.map((eq) => nm[eq.target]);
  add({ id: 'rSquare', title: 'R-square', rows: endoNames, cols: ['R-square', 'R-square adjusted'], data: est.equations.map((eq) => [nn(eq.fit.r2), nn(eq.fit.r2adj)]), corner: 'Construct' });
  add({
    id: 'fTest',
    title: 'F test',
    rows: endoNames,
    cols: ['F', 'df1', 'df2', 'P value', 'R', 'MSE', 'Standard error of the estimate'],
    data: est.equations.map((eq) => [nn(eq.fit.F), eq.fit.df1, eq.fit.df2, nn(eq.fit.pF), nn(Math.sqrt(eq.fit.r2)), nn(eq.fit.mse), nn(Math.sqrt(eq.fit.mse))]),
    integerCols: [1, 2],
    threshold: ['none', 'none', 'none', 'pvalue', 'none', 'none', 'none'],
    corner: 'Construct',
    note: 'H0: all slopes of the regression are zero.',
  });
  const f2 = fSquares(pm, est);
  const f2Rows: string[] = [];
  const f2Data: Cell[][] = [];
  const vifRows: string[] = [];
  const vifData: Cell[][] = [];
  for (const eq of est.equations)
    eq.preds.forEach((a, t) => {
      f2Rows.push(`${nm[a]} -> ${nm[eq.target]}`);
      f2Data.push([nn(f2.get(`${a},${eq.target}`) ?? NaN)]);
      vifRows.push(`${nm[a]} -> ${nm[eq.target]}`);
      vifData.push([nn(eq.fit.vif[t])]);
    });
  add({ id: 'fSquare', title: 'f-square', rows: f2Rows, cols: ['f-square'], data: f2Data, threshold: 'f2', corner: 'Path' });
  add({ id: 'vif', title: 'Collinearity statistics (VIF)', rows: vifRows, cols: ['VIF'], data: vifData, threshold: 'vif', corner: 'Path' });
  add({
    id: 'selection',
    title: 'Model selection criteria',
    rows: endoNames,
    cols: ['AIC', 'BIC'],
    data: est.equations.map((eq) => {
      const n = eq.fit.n;
      const k = eq.fit.k;
      const l = n * Math.log(eq.fit.sse / n);
      return [nn(l + 2 * (k + 1)), nn(l + Math.log(n) * (k + 1))];
    }),
    corner: 'Construct',
    note: 'AIC = n·ln(SSE/n) + 2(k + 1); BIC = n·ln(SSE/n) + (k + 1)·ln(n).',
  });
  const dataNav = scoreTables(pm, add);
  add(settingTable([...dataSettingRows(pm, datasetName), ['Standard errors', HC_LABEL[s.hc]], ['Confidence level', 1 - s.alpha]]));
  const log = [`OLS regression of ${est.equations.length} endogenous construct(s) on their predecessors.`, ...pm.notes];
  add(logTable(log));
  const ov = baseOverlay(pm);
  for (const eq of est.equations) {
    ov.constructs[nm[eq.target]] = { r2: eq.fit.r2, r2adj: eq.fit.r2adj };
    eq.preds.forEach((a, t) => (ov.paths[`${nm[a]} -> ${nm[eq.target]}`] = { coef: eq.fit.beta[t], unstd: eq.fit.coef[t + 1], t: Math.abs(eq.fit.t[t + 1]), p: eq.fit.p[t + 1], f2: f2.get(`${a},${eq.target}`) ?? NaN }));
  }
  const slopes = pathModelSlopes(pm);
  if (slopes.length) finalNav.push({ label: 'Simple slope analysis', view: 'simpleSlopes' });
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: finalNav },
    {
      label: 'Quality criteria',
      children: [
        { label: 'R-square', tableId: 'rSquare' },
        { label: 'F test', tableId: 'fTest' },
        { label: 'f-square', tableId: 'fSquare' },
        { label: 'Collinearity statistics (VIF)', tableId: 'vif' },
        { label: 'Model selection criteria', tableId: 'selection' },
      ],
    },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
    dataNav,
  ];
  return { procedure: 'regression', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, log, warnings: [], alpha: s.alpha, slopes };
}

// ---------------------------------------------------------------- regression bootstrapping

export interface RegressionParamPlan {
  defs: ResampleDef[];
  value: (e: PathEstimates) => number[];
}

export function regressionParamPlan(pm: PathModel): RegressionParamPlan {
  const nm = names(pm);
  const defs: ResampleDef[] = [];
  const getters: ((e: PathEstimates) => number)[] = [];
  const push = (group: string, label: string, g: (e: PathEstimates) => number) => {
    defs.push({ group, label });
    getters.push(g);
  };
  const eqs = pm.endogenous;
  for (const y of eqs) for (const a of pm.pred[y]) push('paths', `${nm[a]} -> ${nm[y]}`, (e) => e.Bstd[a][y]);
  for (const y of eqs) for (const a of pm.pred[y]) push('unstd', `${nm[a]} -> ${nm[y]}`, (e) => e.B[a][y]);
  for (const y of eqs) push('intercepts', nm[y], (e) => e.equations.find((q) => q.target === y)!.fit.coef[0]);
  const order = pathOrder(pm);
  const paths = indirectPaths(pm);
  for (const p of paths) push('specificIndirect', p.map((i) => nm[i]).join(' -> '), (e) => p.slice(1).reduce((acc, v, i) => acc * e.Bstd[p[i]][v], 1));
  const pairs: [number, number][] = [];
  for (const p of paths) if (!pairs.some(([a, b]) => a === p[0] && b === p[p.length - 1])) pairs.push([p[0], p[p.length - 1]]);
  for (const [a, b] of pairs) push('totalIndirect', `${nm[a]} -> ${nm[b]}`, (e) => totalEffectsOf(e.Bstd, order)[a][b] - (pm.pred[b].includes(a) ? e.Bstd[a][b] : 0));
  for (const [a, b] of pairs) push('totalEffects', `${nm[a]} -> ${nm[b]}`, (e) => totalEffectsOf(e.Bstd, order)[a][b]);
  for (const y of eqs) push('r2', nm[y], (e) => e.r2[y]);
  for (const y of eqs) push('r2adj', nm[y], (e) => e.r2adj[y]);
  return { defs, value: (e) => getters.map((g) => g(e)) };
}

export function runRegressionSamples(pm: PathModel, plan: RegressionParamPlan, seed: number, from: number, to: number, values: Float64Array): number {
  const P = plan.defs.length;
  const idx = new Int32Array(pm.n);
  let failed = 0;
  for (let b = from; b < to; b++) {
    drawIndices(seed, b, pm.n, idx);
    try {
      const v = plan.value(estimatePathModel(pm, { rows: idx, coefOnly: true }));
      for (let q = 0; q < P; q++) values[b * P + q] = v[q];
    } catch {
      failed++;
      for (let q = 0; q < P; q++) values[b * P + q] = NaN;
    }
  }
  return failed;
}

const REG_GROUPS = [
  { group: 'paths', id: 'pathCoefficients', title: 'Path coefficients (standardized)' },
  { group: 'unstd', id: 'unstdCoefficients', title: 'Unstandardized coefficients' },
  { group: 'intercepts', id: 'intercepts', title: 'Intercepts' },
  { group: 'specificIndirect', id: 'specificIndirect', title: 'Specific indirect effects' },
  { group: 'totalIndirect', id: 'totalIndirect', title: 'Total indirect effects' },
  { group: 'totalEffects', id: 'totalEffects', title: 'Total effects' },
];

export function buildRegressionBootstrapReport(pm: PathModel, est: PathEstimates, plan: RegressionParamPlan, values: Float64Array, failed: number, bs: RegressionBootstrapSettings, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const raw: ResampleRaw = { defs: plan.defs, original: plan.value(est), values, B: bs.subsamples };
  const o = { alpha: bs.alpha, testType: bs.testType };
  const sum = summarizeResample(raw, o);
  const T: Record<string, ResultTable> = {};
  const finalNav = resampleGroupTables(raw, sum, o, REG_GROUPS, T);
  const qualityNav = resampleGroupTables(
    raw,
    sum,
    o,
    [
      { group: 'r2', id: 'rSquare', title: 'R-square' },
      { group: 'r2adj', id: 'rSquareAdjusted', title: 'R-square adjusted' },
    ],
    T,
  );
  T.setting = settingTable([
    ...dataSettingRows(pm, datasetName),
    ['Subsamples', bs.subsamples],
    ['Test type', bs.testType === 'twoTailed' ? 'Two-tailed' : 'One-tailed'],
    ['Significance level', bs.alpha],
    ['Seed', String(bs.seed)],
    ['Failed subsamples', failed],
  ]);
  const log = [
    `Regression bootstrapping with ${bs.subsamples} subsamples${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}: every subsample re-estimates all regressions on the resampled construct scores.`,
    `p values from Student's t distribution with ${bs.subsamples - 1} degrees of freedom.`,
    ...pm.notes,
  ];
  const warnings = failed ? [`${failed} subsample(s) could not be estimated and were excluded.`] : [];
  T.executionLog = logTable([...log, ...warnings]);
  const ov = baseOverlay(pm);
  const nm = names(pm);
  raw.defs.forEach((d, q) => {
    const s = sum.params[q];
    if (d.group === 'paths') ov.paths[d.label] = { coef: s.original, t: s.t, p: s.p };
    if (d.group === 'r2') ov.constructs[d.label] = { ...(ov.constructs[d.label] ?? {}), r2: s.original, tR2: s.t, pR2: s.p };
  });
  void nm;
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: finalNav },
    { label: 'Quality criteria', children: qualityNav },
    { label: 'Histograms', view: 'histograms' },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'regressionBoot', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, histograms: sum.histograms, log, warnings, alpha: bs.alpha };
}

// ---------------------------------------------------------------- logistic regression

export interface LogisticEquation {
  target: number;
  preds: number[];
  fit: LogisticResult;
  coding: { zero: number; one: number };
}

export interface LogisticModel {
  pm: PathModel;
  /** 0/1 outcome columns by target index. */
  outcomes: Map<number, Float64Array>;
  coding: Map<number, { zero: number; one: number }>;
}

export function prepareLogistic(pm: PathModel): LogisticModel {
  const outcomes = new Map<number, Float64Array>();
  const coding = new Map<number, { zero: number; one: number }>();
  for (const y of pm.endogenous) {
    const v = pm.vars[y];
    if (v.indicators.length !== 1) throw new Error(`The dependent variable "${v.name}" of a logistic regression must be measured by a single indicator.`);
    const c = binaryCoding(pm.rawScores[y], v.name);
    outcomes.set(y, c.y);
    coding.set(y, { zero: c.zero, one: c.one });
  }
  return { pm, outcomes, coding };
}

export function estimateLogistic(lm: LogisticModel, s: LogisticSettings, rows?: ArrayLike<number>, coefOnly = false): LogisticEquation[] {
  const { pm } = lm;
  return pm.endogenous.map((y) => ({
    target: y,
    preds: pm.pred[y],
    fit: logisticFit(
      lm.outcomes.get(y)!,
      pm.pred[y].map((a) => pm.columns[a]),
      { rows, alpha: s.alpha, maxIterations: s.maxIterations, cut: s.cut, coefOnly },
    ),
    coding: lm.coding.get(y)!,
  }));
}

export function buildLogisticReport(lm: LogisticModel, eqs: LogisticEquation[], s: LogisticSettings, title: string, datasetName = 'Dataset'): ReportData {
  const pm = lm.pm;
  const nm = names(pm);
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const lo = formatLevel(s.alpha / 2);
  const hi = formatLevel(1 - s.alpha / 2);
  const rows: string[] = [];
  const data: Cell[][] = [];
  for (const eq of eqs) {
    const f = eq.fit;
    const label = (t: number) => (t === 0 ? `Intercept -> ${nm[eq.target]}` : `${nm[eq.preds[t - 1]]} -> ${nm[eq.target]}`);
    f.coef.forEach((b, t) => {
      rows.push(label(t));
      data.push([nn(b), nn(f.se[t]), nn(f.z[t]), nn(f.wald[t]), 1, nn(f.p[t]), nn(f.oddsRatio[t]), nn(f.orLow[t]), nn(f.orHigh[t])]);
    });
  }
  add({
    id: 'coefficients',
    title: 'Coefficients',
    rows,
    cols: ['B', 'Standard error', 'z', 'Wald', 'df', 'P value', 'Exp(B) (odds ratio)', `Exp(B) ${lo}`, `Exp(B) ${hi}`],
    data,
    integerCols: [4],
    threshold: ['none', 'none', 'none', 'none', 'none', 'pvalue', 'none', 'none', 'none'],
    corner: 'Path',
    note: 'Maximum likelihood estimates (log odds); Wald = (B / SE)² with 1 degree of freedom.',
  });
  const endo = eqs.map((eq) => nm[eq.target]);
  add({
    id: 'modelFit',
    title: 'Model fit',
    rows: endo,
    cols: ['−2 log-likelihood', 'Null −2 log-likelihood', 'Chi-square (likelihood ratio)', 'df', 'P value', 'AIC', 'BIC', 'Iterations'],
    data: eqs.map((eq) => [nn(-2 * eq.fit.ll), nn(-2 * eq.fit.ll0), nn(eq.fit.lrChi2), eq.fit.lrDf, nn(eq.fit.lrP), nn(eq.fit.aic), nn(eq.fit.bic), eq.fit.iterations]),
    integerCols: [3, 7],
    threshold: ['none', 'none', 'none', 'none', 'pvalue', 'none', 'none', 'none'],
    corner: 'Construct',
    note: 'Omnibus likelihood-ratio test of all coefficients against the intercept-only model.',
  });
  add({
    id: 'pseudoR2',
    title: 'Pseudo R-square',
    rows: endo,
    cols: ['McFadden', 'Cox & Snell', 'Nagelkerke'],
    data: eqs.map((eq) => [nn(eq.fit.mcFadden), nn(eq.fit.coxSnell), nn(eq.fit.nagelkerke)]),
    corner: 'Construct',
  });
  const cls: string[] = [];
  const clsData: Cell[][] = [];
  for (const eq of eqs) {
    const [[tn, fp], [fn, tp]] = eq.fit.table;
    const c = eq.coding;
    cls.push(`${nm[eq.target]} = ${c.zero} (0)`, `${nm[eq.target]} = ${c.one} (1)`, `${nm[eq.target]}: overall`);
    clsData.push([tn, fp, tn + fp ? (100 * tn) / (tn + fp) : null], [fn, tp, fn + tp ? (100 * tp) / (fn + tp) : null], [null, null, (100 * (tn + tp)) / eq.fit.n]);
  }
  add({ id: 'classification', title: 'Classification table', rows: cls, cols: ['Predicted 0', 'Predicted 1', 'Percentage correct'], data: clsData, integerCols: [0, 1], corner: 'Observed', note: `Cut value ${s.cut}: a case is predicted as 1 when its fitted probability is at least the cut value.` });
  add({
    id: 'coding',
    title: 'Dependent variable encoding',
    rows: eqs.flatMap((eq) => [`${nm[eq.target]}: ${eq.coding.zero}`, `${nm[eq.target]}: ${eq.coding.one}`]),
    cols: ['Internal value', 'Cases'],
    data: eqs.flatMap((eq) => [
      [0, eq.fit.n - eq.fit.n1],
      [1, eq.fit.n1],
    ]),
    integerCols: [0, 1],
    corner: 'Original value',
  });
  const dataNav = scoreTables(pm, add);
  add(settingTable([...dataSettingRows(pm, datasetName), ['Estimation', 'Maximum likelihood (IRLS)'], ['Maximum number of iterations', s.maxIterations], ['Classification cut value', s.cut], ['Confidence level', 1 - s.alpha]]));
  const warnings = eqs.flatMap((eq) => eq.fit.warnings.map((w) => `${nm[eq.target]}: ${w}`));
  const log = [`Binary logistic regression of ${eqs.length} dependent variable(s).`, ...pm.notes];
  add(logTable([...log, ...warnings]));
  const ov = baseOverlay(pm);
  for (const eq of eqs) {
    ov.constructs[nm[eq.target]] = { r2: eq.fit.nagelkerke };
    eq.preds.forEach((a, t) => (ov.paths[`${nm[a]} -> ${nm[eq.target]}`] = { coef: eq.fit.coef[t + 1], t: Math.abs(eq.fit.z[t + 1]), p: eq.fit.p[t + 1] }));
  }
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: [{ label: 'Coefficients', tableId: 'coefficients' }, { label: 'Dependent variable encoding', tableId: 'coding' }] },
    {
      label: 'Quality criteria',
      children: [
        { label: 'Model fit', tableId: 'modelFit' },
        { label: 'Pseudo R-square', tableId: 'pseudoR2' },
        { label: 'Classification table', tableId: 'classification' },
      ],
    },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
    dataNav,
  ];
  return { procedure: 'logistic', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, log, warnings, alpha: s.alpha };
}

export function logisticParamPlan(lm: LogisticModel): ResampleDef[] {
  const nm = names(lm.pm);
  const defs: ResampleDef[] = [];
  for (const y of lm.pm.endogenous) {
    defs.push({ group: 'coef', label: `Intercept -> ${nm[y]}` });
    for (const a of lm.pm.pred[y]) defs.push({ group: 'coef', label: `${nm[a]} -> ${nm[y]}` });
  }
  for (const y of lm.pm.endogenous) {
    defs.push({ group: 'or', label: `Intercept -> ${nm[y]}` });
    for (const a of lm.pm.pred[y]) defs.push({ group: 'or', label: `${nm[a]} -> ${nm[y]}` });
  }
  for (const y of lm.pm.endogenous) defs.push({ group: 'r2', label: nm[y] });
  return defs;
}

export function logisticValues(eqs: LogisticEquation[]): number[] {
  return [...eqs.flatMap((e) => e.fit.coef), ...eqs.flatMap((e) => e.fit.coef.map(Math.exp)), ...eqs.map((e) => e.fit.nagelkerke)];
}

export function runLogisticSamples(lm: LogisticModel, s: LogisticSettings, P: number, seed: number, from: number, to: number, values: Float64Array): number {
  const idx = new Int32Array(lm.pm.n);
  let failed = 0;
  for (let b = from; b < to; b++) {
    drawIndices(seed, b, lm.pm.n, idx);
    try {
      const eqs = estimateLogistic(lm, s, idx, true);
      if (eqs.some((e) => !e.fit.converged)) throw new Error('not converged');
      const v = logisticValues(eqs);
      for (let q = 0; q < P; q++) values[b * P + q] = v[q];
    } catch {
      failed++;
      for (let q = 0; q < P; q++) values[b * P + q] = NaN;
    }
  }
  return failed;
}

export function buildLogisticBootstrapReport(lm: LogisticModel, eqs: LogisticEquation[], values: Float64Array, failed: number, bs: RegressionBootstrapSettings, s: LogisticSettings, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const defs = logisticParamPlan(lm);
  const raw: ResampleRaw = { defs, original: logisticValues(eqs), values, B: bs.subsamples };
  const o = { alpha: bs.alpha, testType: bs.testType };
  const sum = summarizeResample(raw, o);
  const T: Record<string, ResultTable> = {};
  const finalNav = resampleGroupTables(
    raw,
    sum,
    o,
    [
      { group: 'coef', id: 'coefficients', title: 'Coefficients' },
      { group: 'or', id: 'oddsRatios', title: 'Odds ratios' },
    ],
    T,
  );
  const qualityNav = resampleGroupTables(raw, sum, o, [{ group: 'r2', id: 'nagelkerke', title: 'Nagelkerke R-square' }], T);
  T.setting = settingTable([
    ...dataSettingRows(lm.pm, datasetName),
    ['Subsamples', bs.subsamples],
    ['Test type', bs.testType === 'twoTailed' ? 'Two-tailed' : 'One-tailed'],
    ['Significance level', bs.alpha],
    ['Seed', String(bs.seed)],
    ['Failed subsamples', failed],
    ['Maximum number of iterations', s.maxIterations],
  ]);
  const log = [
    `Logistic regression bootstrapping with ${bs.subsamples} subsamples${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}.`,
    'Subsamples without a converged maximum likelihood solution (e.g. separation) are excluded.',
    ...lm.pm.notes,
  ];
  const warnings = failed ? [`${failed} subsample(s) could not be estimated and were excluded.`] : [];
  T.executionLog = logTable([...log, ...warnings]);
  const ov = baseOverlay(lm.pm);
  raw.defs.forEach((d, q) => {
    const sm = sum.params[q];
    if (d.group === 'coef' && !d.label.startsWith('Intercept')) ov.paths[d.label] = { coef: sm.original, t: sm.t, p: sm.p };
    if (d.group === 'r2') ov.constructs[d.label] = { r2: sm.original };
  });
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: finalNav },
    { label: 'Quality criteria', children: qualityNav },
    { label: 'Histograms', view: 'histograms' },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'logisticBoot', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, histograms: sum.histograms, log, warnings, alpha: bs.alpha };
}

// ---------------------------------------------------------------- PROCESS

export function buildProcessReport(pm: PathModel, est: PathEstimates, s: ProcessSettings, values: Float64Array, failed: number, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const nm = names(pm);
  const info = processModel(pm, est, s);
  const Q = info.quantities.length;
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const lo = formatLevel(s.alpha / 2);
  const hi = formatLevel(1 - s.alpha / 2);
  const sd0 = pm.columns.map((c) => {
    const n = c.length;
    const m = c.reduce((a, b) => a + b, 0) / n;
    return Math.sqrt(c.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  });
  const original = info.quantities.map((q) => q.value(est, sd0));
  const intervals = info.quantities.map((_q, k) => {
    const samples: number[] = [];
    for (let b = 0; b < s.bootstrap; b++) samples.push(values[b * Q + k]);
    return processInterval(samples, original[k], s.alpha, s.ciMethod);
  });
  const outcomeNav: NavNode[] = [];
  for (const eq of est.equations) {
    const y = eq.target;
    const f = eq.fit;
    const id = `outcome${y}`;
    const rowsC = ['constant', ...eq.preds.map((a) => nm[a])];
    add({
      id: `${id}:coef`,
      title: `Outcome ${nm[y]} - Model`,
      rows: rowsC,
      cols: ['coeff', 'se', 't', 'p', 'LLCI', 'ULCI'],
      data: f.coef.map((b, t) => [nn(b), nn(f.se[t]), nn(f.t[t]), nn(f.p[t]), nn(f.ciLow[t]), nn(f.ciHigh[t])]),
      threshold: ['none', 'none', 'none', 'pvalue', 'none', 'none'],
      corner: 'Predictor',
      note: `${HC_LABEL[s.hc]} standard errors; t-based ${Math.round((1 - s.alpha) * 100)}% confidence intervals.`,
    });
    add({
      id: `${id}:summary`,
      title: `Outcome ${nm[y]} - Model summary`,
      rows: [nm[y]],
      cols: ['R', 'R-sq', 'MSE', 'F', 'df1', 'df2', 'p'],
      data: [[nn(Math.sqrt(f.r2)), nn(f.r2), nn(f.mse), nn(f.F), f.df1, f.df2, nn(f.pF)]],
      integerCols: [4, 5],
      threshold: ['none', 'none', 'none', 'none', 'none', 'none', 'pvalue'],
      corner: 'Outcome',
    });
    const children: NavNode[] = [
      { label: 'Model summary', tableId: `${id}:summary` },
      { label: 'Model', tableId: `${id}:coef` },
    ];
    const tests = info.interactionTests.filter((t) => t.target === y);
    if (tests.length) {
      add({
        id: `${id}:int`,
        title: `Outcome ${nm[y]} - Test(s) of highest order unconditional interaction(s)`,
        rows: tests.map((t) => nm[t.term]),
        cols: ['R2-chng', 'F', 'df1', 'df2', 'p'],
        data: tests.map((t) => [nn(t.r2change), nn(t.F), t.df1, t.df2, nn(t.p)]),
        integerCols: [2, 3],
        threshold: ['none', 'none', 'none', 'none', 'pvalue'],
        corner: 'Term',
      });
      children.push({ label: 'Test of highest order interactions', tableId: `${id}:int` });
    }
    for (const ce of info.conditionalEffects.filter((c) => c.to === y)) {
      const tid = `${id}:cond${ce.from}`;
      add({
        id: tid,
        title: `Conditional effects of ${nm[ce.from]} on ${nm[y]}`,
        rows: ce.rows.map((r) => r.at.map((a) => `${nm[a.variable]} = ${a.value.toFixed(3)} (${a.label})`).join(', ')),
        cols: ['Effect', 'se', 't', 'p', 'LLCI', 'ULCI'],
        data: ce.rows.map((r) => [nn(r.effect), nn(r.se), nn(r.t), nn(r.p), nn(r.llci), nn(r.ulci)]),
        threshold: ['none', 'none', 'none', 'pvalue', 'none', 'none'],
        corner: 'Moderator value(s)',
        note: `Focal predictor: ${nm[ce.from]}. ${s.moderatorValues === 'percentiles' ? 'Moderator values: 16th, 50th and 84th percentiles' : 'Moderator values: mean and ± 1 SD'} (both values of a dichotomous moderator).`,
      });
      children.push({ label: `Conditional effects of ${nm[ce.from]}`, tableId: tid });
    }
    outcomeNav.push({ label: `Outcome: ${nm[y]}`, children });
  }
  // direct and indirect effects
  const effectNav: NavNode[] = [];
  if (info.directEffects.length) {
    add({
      id: 'directEffects',
      title: 'Direct effects',
      rows: info.directEffects.map((d) => `${nm[d.from]} -> ${nm[d.to]}`),
      cols: ['Effect', 'se', 't', 'p', 'LLCI', 'ULCI'],
      data: info.directEffects.map((d) => {
        const eq = est.equations.find((e) => e.target === d.to)!;
        const t = eq.preds.indexOf(d.from) + 1;
        return [nn(eq.fit.coef[t]), nn(eq.fit.se[t]), nn(eq.fit.t[t]), nn(eq.fit.p[t]), nn(eq.fit.ciLow[t]), nn(eq.fit.ciHigh[t])];
      }),
      threshold: ['none', 'none', 'none', 'pvalue', 'none', 'none'],
      corner: 'Effect',
    });
    effectNav.push({ label: 'Direct effects', tableId: 'directEffects' });
  }
  const bootTable = (group: string, id: string, title2: string, note?: string) => {
    const idx = info.quantities.map((q, k) => (q.group === group ? k : -1)).filter((k) => k >= 0);
    if (!idx.length) return;
    add({
      id,
      title: title2,
      rows: idx.map((k) => info.quantities[k].label),
      cols: ['Effect', 'BootSE', 'BootLLCI', 'BootULCI', 'Boot mean'],
      data: idx.map((k) => [nn(intervals[k].original), nn(intervals[k].se), nn(intervals[k].low), nn(intervals[k].high), nn(intervals[k].mean)]),
      corner: 'Effect',
      note,
    });
    effectNav.push({ label: title2, tableId: id });
  };
  const ciNote = `${s.ciMethod === 'percentile' ? 'Percentile' : 'Bias-corrected'} bootstrap ${Math.round((1 - s.alpha) * 100)}% confidence intervals (${lo}, ${hi}); ${s.bootstrap} bootstrap samples.`;
  bootTable('indirect', 'indirectEffects', 'Indirect effects', ciNote);
  bootTable('totalIndirect', 'totalIndirectEffects', 'Total indirect effects', ciNote);
  bootTable('condIndirect', 'conditionalIndirect', 'Conditional indirect effects', ciNote);
  bootTable('index', 'indexModMed', 'Indices of moderated mediation', ciNote);
  bootTable('condIndex', 'conditionalIndex', 'Indices of conditional moderated mediation', ciNote);
  bootTable('stdIndirect', 'stdIndirect', 'Completely standardized indirect effects', `${ciNote} Indirect effect × SD(X) / SD(Y), recomputed in every bootstrap sample.`);
  bootTable('total', 'totalEffects', 'Total effects', ciNote);
  bootTable('coef', 'bootCoefficients', 'Bootstrap results for regression model parameters', ciNote);
  // moderator values
  if (info.probes.size) {
    const pr = [...info.probes.values()];
    add({
      id: 'moderatorValues',
      title: 'Moderator values',
      rows: pr.flatMap((p) => p.labels.map((l) => `${nm[p.variable]}: ${l}`)),
      cols: ['Value'],
      data: pr.flatMap((p) => p.values.map((v) => [nn(v)])),
      corner: 'Moderator',
    });
  }
  const dataNav = scoreTables(pm, add);
  add(
    settingTable([
      ...dataSettingRows(pm, datasetName),
      ['Standard errors', HC_LABEL[s.hc]],
      ['Confidence level', 1 - s.alpha],
      ['Bootstrap samples', s.bootstrap],
      ['Bootstrap confidence intervals', s.ciMethod === 'percentile' ? 'Percentile' : 'Bias-corrected'],
      ['Moderator values', s.moderatorValues === 'percentiles' ? '16th, 50th, 84th percentiles' : 'Mean − 1 SD, mean, mean + 1 SD'],
      ['Seed', String(s.seed)],
      ['Failed bootstrap samples', failed],
    ]),
  );
  const log = [
    `PROCESS: ${est.equations.length} outcome model(s) estimated by OLS; ${s.bootstrap} bootstrap samples${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}.`,
    'Moderator values and centering are fixed in the original sample; bootstrap samples are drawn from the rows of the transformed data.',
    ...pm.notes,
  ];
  const warnings = failed ? [`${failed} bootstrap sample(s) could not be estimated and were excluded.`] : [];
  add(logTable([...log, ...warnings]));
  const ov = baseOverlay(pm);
  for (const eq of est.equations) {
    ov.constructs[nm[eq.target]] = { r2: eq.fit.r2, r2adj: eq.fit.r2adj };
    eq.preds.forEach((a, t) => (ov.paths[`${nm[a]} -> ${nm[eq.target]}`] = { coef: eq.fit.coef[t + 1], t: Math.abs(eq.fit.t[t + 1]), p: eq.fit.p[t + 1] }));
  }
  const slopes = pathModelSlopes(pm);
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Outcome models', children: outcomeNav },
    { label: 'Direct and indirect effects', children: effectNav },
    ...(slopes.length ? [{ label: 'Simple slope analysis', view: 'simpleSlopes' as const }] : []),
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, ...(T.moderatorValues ? [{ label: 'Moderator values', tableId: 'moderatorValues' }] : []), { label: 'Execution log', tableId: 'executionLog' }] },
    dataNav,
  ];
  return { procedure: 'process', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, log, warnings, alpha: s.alpha, slopes };
}

export { runProcessSamples, processModel };
