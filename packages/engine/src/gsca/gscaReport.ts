/**
 * GSCA and GSCA bootstrapping reports.
 */
import { drawIndices } from '../bootstrap/bootstrap';
import type { TestType } from '../bootstrap/bootstrap';
import { outerPairs, pathLabel, SETTING_LABELS } from '../report/plsReport';
import { logTable, resampleGroupTables, settingTable, summarizeResample, type ResampleDef, type ResampleRaw } from '../report/resampleTables';
import type { Cell, DiagramOverlay, NavNode, ReportData, ResultTable } from '../report/types';
import { gscaRows, type GscaEstimates, type GscaRun } from './gsca';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

function overlayOf(e: GscaEstimates): DiagramOverlay {
  const { core } = e;
  const ov: DiagramOverlay = { constructs: {}, paths: {}, outer: {} };
  core.names.forEach((nm, j) => (ov.constructs[nm] = core.pred[j].length ? { r2: e.r2[j], r2adj: e.r2adj[j] } : {}));
  for (let j = 0; j < core.J; j++) for (const i of core.pred[j]) ov.paths[`${core.names[i]} -> ${core.names[j]}`] = { coef: e.B[i][j] };
  for (const p of outerPairs(core)) ov.outer[`${core.names[p.j]}|${core.indicatorNames[p.k]}`] = { loading: Number.isFinite(e.loadings[p.j][p.t]) ? e.loadings[p.j][p.t] : e.SW[p.k][p.j], weight: e.weights[p.j][p.t] };
  return ov;
}

const FIT_ROWS: [keyof GscaEstimates, string][] = [
  ['fit', 'FIT'],
  ['afit', 'AFIT (adjusted FIT)'],
  ['fitM', 'FITM (measurement model)'],
  ['fitS', 'FITS (structural model)'],
  ['gfi', 'GFI'],
  ['srmr', 'SRMR'],
];

export function buildGscaReport(run: GscaRun, title: string, datasetName = 'Dataset'): ReportData {
  const e = run.est;
  const { core } = e;
  const names = core.names;
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const matrix = (id: string, title2: string, M: number[][], mask: (i: number, j: number) => boolean, valueTitle: string) =>
    add({ id, title: title2, rows: names, cols: names, data: names.map((_, i) => names.map((__, j) => (mask(i, j) ? nn(M[i][j]) : null))), matrix: { sep: ' -> ', valueTitle } });
  matrix('pathCoefficients', 'Path coefficients', e.B, (i, j) => core.pred[j].includes(i), 'Path coefficients');
  matrix('totalIndirectEffects', 'Total indirect effects', e.totalIndirect, (i, j) => Math.abs(e.totalIndirect[i][j]) > 0, 'Total indirect effects');
  matrix('totalEffects', 'Total effects', e.total, (i, j) => Math.abs(e.total[i][j]) > 0, 'Total effects');
  add({ id: 'specificIndirectEffects', title: 'Specific indirect effects', rows: e.specific.map((s) => pathLabel(core, s.path)), cols: ['Specific indirect effects'], data: e.specific.map((s) => [nn(s.value)]), corner: 'Path' });
  const pairs = outerPairs(core);
  const indRows = core.indicatorNames;
  add({
    id: 'outerLoadings',
    title: 'Outer loadings',
    rows: indRows,
    cols: names,
    data: indRows.map((_, k) => names.map((__, j) => {
      const t = core.blocks[j].indexOf(k);
      return t >= 0 && Number.isFinite(e.loadings[j][t]) ? e.loadings[j][t] : null;
    })),
    matrix: { sep: ' <- ', valueTitle: 'Outer loadings' },
    threshold: 'loading',
    note: 'Loadings are estimated for the indicators of reflective (Mode A) constructs.',
  });
  add({
    id: 'outerWeights',
    title: 'Outer weights',
    rows: indRows,
    cols: names,
    data: indRows.map((_, k) => names.map((__, j) => {
      const t = core.blocks[j].indexOf(k);
      return t >= 0 ? nn(e.weights[j][t]) : null;
    })),
    matrix: { sep: ' -> ', valueTitle: 'Outer weights' },
  });
  add({ id: 'crossLoadings', title: 'Cross loadings', rows: indRows, cols: names, data: e.SW.map((r) => r.map(nn)), corner: 'Indicator' });
  add({ id: 'componentCorrelations', title: 'Component correlations', rows: names, cols: names, data: e.Phi.map((r) => r.map(nn)), matrix: { sep: ' <-> ', valueTitle: 'Correlation', lowerOnly: true } });
  const endo = names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  add({ id: 'rSquare', title: 'R-square', rows: endo.map((j) => names[j]), cols: ['R-square', 'R-square adjusted'], data: endo.map((j) => [nn(e.r2[j]), nn(e.r2adj[j])]), corner: 'Construct' });
  add({
    id: 'modelFit',
    title: 'Model fit',
    rows: FIT_ROWS.map((r) => r[1]),
    cols: ['Value'],
    data: FIT_ROWS.map(([k]) => [nn(e[k] as number)]),
    threshold: ['none'],
    corner: 'Index',
    note: `FIT = 1 − SS(ZV − ZWA)/SS(ZV); AFIT = 1 − (1 − FIT)·d0/d1 with d0 = n·(number of indicators) = ${e.n * core.p} and d1 = d0 − ${e.parameters} free parameters. GFI and SRMR compare the observed with the model-implied indicator correlations of the composite model.`,
  });
  add({ id: 'iterations', title: 'Iterations', rows: e.history.map((_, i) => `Iteration ${i + 1}`), cols: ['SS(ZV − ZWA) / n'], data: e.history.map((v) => [nn(v)]), corner: 'Iteration' });
  add(
    settingTable([
      ['Data file', datasetName],
      ['Algorithm', 'Alternating least squares (Hwang & Takane 2004)'],
      ['Initial weights', '+1'],
      ['Maximum number of iterations', run.settings.maxIterations],
      ['Stop criterion', `10^-${run.settings.stopExponent}`],
      ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
      ['Observations used', run.prepared.n],
      ['Iterations', e.iterations],
    ]),
  );
  const warnings = e.converged ? [] : [`GSCA did not converge within ${run.settings.maxIterations} iterations.`];
  const log = [`GSCA converged after ${e.iterations} iteration(s); ${e.parameters} free parameters.`];
  add(logTable([...log, ...warnings]));
  void pairs;
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    {
      label: 'Final results',
      children: [
        { label: 'Path coefficients', tableId: 'pathCoefficients' },
        { label: 'Total indirect effects', tableId: 'totalIndirectEffects' },
        { label: 'Specific indirect effects', tableId: 'specificIndirectEffects' },
        { label: 'Total effects', tableId: 'totalEffects' },
        { label: 'Outer loadings', tableId: 'outerLoadings' },
        { label: 'Outer weights', tableId: 'outerWeights' },
        { label: 'Component correlations', tableId: 'componentCorrelations' },
      ],
    },
    {
      label: 'Quality criteria',
      children: [
        { label: 'R-square', tableId: 'rSquare' },
        { label: 'Model fit', tableId: 'modelFit' },
        { label: 'Cross loadings', tableId: 'crossLoadings' },
      ],
    },
    {
      label: 'Algorithm',
      children: [
        { label: 'Iterations', tableId: 'iterations' },
        { label: 'Setting', tableId: 'setting' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return { procedure: 'gsca', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: overlayOf(e), log, warnings };
}

export interface GscaParamPlan {
  defs: ResampleDef[];
  values: (e: GscaEstimates) => number[];
}

export function gscaParamPlan(run: GscaRun): GscaParamPlan {
  const { core } = run.est;
  const names = core.names;
  const defs: ResampleDef[] = [];
  const get: ((e: GscaEstimates) => number)[] = [];
  const push = (group: string, label: string, g: (e: GscaEstimates) => number) => {
    defs.push({ group, label });
    get.push(g);
  };
  for (let j = 0; j < core.J; j++) for (const i of core.pred[j]) push('paths', `${names[i]} -> ${names[j]}`, (e) => e.B[i][j]);
  for (let i = 0; i < core.J; i++) for (let j = 0; j < core.J; j++) if (Math.abs(run.est.total[i][j]) > 0) push('total', `${names[i]} -> ${names[j]}`, (e) => e.total[i][j]);
  for (const p of outerPairs(core)) if (core.modes[p.j] === 'A') push('loadings', `${p.label} <- ${names[p.j]}`, (e) => e.loadings[p.j][p.t]);
  for (const p of outerPairs(core)) push('weights', `${p.label} -> ${names[p.j]}`, (e) => e.weights[p.j][p.t]);
  for (let j = 0; j < core.J; j++) if (core.pred[j].length) push('r2', names[j], (e) => e.r2[j]);
  for (const [k, label] of FIT_ROWS) push('fit', label, (e) => e[k] as number);
  return { defs, values: (e) => get.map((g) => g(e)) };
}

export function runGscaSamples(run: GscaRun, plan: GscaParamPlan, seed: number, from: number, to: number, values: Float64Array): number {
  const P = plan.defs.length;
  const n = run.prepared.n;
  const idx = new Int32Array(n);
  let failed = 0;
  for (let b = from; b < to; b++) {
    drawIndices(seed, b, n, idx);
    try {
      const e = gscaRows(run, idx);
      // align component signs with the original solution
      const v = plan.values(alignSigns(e, run.est));
      for (let q = 0; q < P; q++) values[b * P + q] = v[q];
    } catch {
      failed++;
      for (let q = 0; q < P; q++) values[b * P + q] = NaN;
    }
  }
  return failed;
}

/** Flip a component of a resample when the sum of its weights has the opposite sign of the original solution. */
function alignSigns(e: GscaEstimates, ref: GscaEstimates): GscaEstimates {
  const J = e.core.J;
  const sg = e.weights.map((w, j) => (w.reduce((s, v, t) => s + v * ref.weights[j][t], 0) < 0 ? -1 : 1));
  if (sg.every((s) => s === 1)) return e;
  return {
    ...e,
    weights: e.weights.map((w, j) => w.map((v) => v * sg[j])),
    loadings: e.loadings.map((l, j) => l.map((v) => v * sg[j])),
    B: e.B.map((r, i) => r.map((v, j) => v * sg[i] * sg[j])),
    total: e.total.map((r, i) => r.map((v, j) => v * sg[i] * sg[j])),
    totalIndirect: e.totalIndirect.map((r, i) => r.map((v, j) => v * sg[i] * sg[j])),
    Phi: Array.from({ length: J }, (_, i) => Array.from({ length: J }, (__, j) => e.Phi[i][j] * sg[i] * sg[j])),
  };
}

export interface GscaBootstrapSettings {
  subsamples: number;
  alpha: number;
  testType: TestType;
  seed: number;
}

export function buildGscaBootstrapReport(run: GscaRun, plan: GscaParamPlan, values: Float64Array, failed: number, bs: GscaBootstrapSettings, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const raw: ResampleRaw = { defs: plan.defs, original: plan.values(run.est), values, B: bs.subsamples };
  const o = { alpha: bs.alpha, testType: bs.testType };
  const sum = summarizeResample(raw, o);
  const T: Record<string, ResultTable> = {};
  const finalNav = resampleGroupTables(
    raw,
    sum,
    o,
    [
      { group: 'paths', id: 'pathCoefficients', title: 'Path coefficients' },
      { group: 'total', id: 'totalEffects', title: 'Total effects' },
      { group: 'loadings', id: 'outerLoadings', title: 'Outer loadings' },
      { group: 'weights', id: 'outerWeights', title: 'Outer weights' },
    ],
    T,
  );
  const qualityNav = resampleGroupTables(
    raw,
    sum,
    o,
    [
      { group: 'r2', id: 'rSquare', title: 'R-square' },
      { group: 'fit', id: 'modelFit', title: 'Model fit' },
    ],
    T,
  );
  T.setting = settingTable([
    ['Data file', datasetName],
    ['Subsamples', bs.subsamples],
    ['Test type', bs.testType === 'twoTailed' ? 'Two-tailed' : 'One-tailed'],
    ['Significance level', bs.alpha],
    ['Seed', String(bs.seed)],
    ['Failed subsamples', failed],
    ['Maximum number of iterations', run.settings.maxIterations],
    ['Stop criterion', `10^-${run.settings.stopExponent}`],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Observations used', run.prepared.n],
  ]);
  const log = [`GSCA bootstrapping with ${bs.subsamples} subsamples${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}; component signs aligned with the original solution.`];
  const warnings = failed ? [`${failed} subsample(s) could not be estimated and were excluded.`] : [];
  T.executionLog = logTable([...log, ...warnings]);
  const ov = overlayOf(run.est);
  raw.defs.forEach((d, q) => {
    const s = sum.params[q];
    if (d.group === 'paths') ov.paths[d.label] = { coef: s.original, t: s.t, p: s.p };
    if (d.group === 'loadings' || d.group === 'weights') {
      const [ind, con] = d.label.split(d.group === 'loadings' ? ' <- ' : ' -> ');
      const key = `${con}|${ind}`;
      const o2 = (ov.outer[key] = ov.outer[key] ?? {});
      if (d.group === 'loadings') Object.assign(o2, { loading: s.original, tLoading: s.t, pLoading: s.p });
      else Object.assign(o2, { weight: s.original, tWeight: s.t, pWeight: s.p });
    }
  });
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: finalNav },
    { label: 'Quality criteria', children: qualityNav },
    { label: 'Histograms', view: 'histograms' },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'gscaBoot', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: ov, histograms: sum.histograms, log, warnings, alpha: bs.alpha };
}
