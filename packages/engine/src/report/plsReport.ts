/**
 * Builds the PLS-SEM algorithm report (tables + navigation + diagram overlay).
 */
import type { Mat } from '../linalg';
import type { PlsRun } from '../pls/estimate';
import type { CoreModel } from '../pls/core';
import type { Cell, DiagramOverlay, NavNode, ReportData, ResultTable } from './types';

export const SETTING_LABELS = {
  weightingScheme: { path: 'Path', factor: 'Factor', centroid: 'Centroid', pca: 'PCA' } as Record<string, string>,
  missing: { mean: 'Mean replacement', casewise: 'Casewise deletion', pairwise: 'Pairwise deletion' } as Record<string, string>,
  metric: { standardized: 'Standardized', unstandardized: 'Unstandardized', meanCentered: 'Mean-centered' } as Record<string, string>,
};

const nanToNull = (v: number): Cell => (Number.isFinite(v) ? v : null);

/** Indicator labels for (construct, indicator) pairs; indicator name unless used in several constructs. */
export function outerPairs(core: CoreModel): { j: number; k: number; t: number; label: string }[] {
  const count = new Map<number, number>();
  core.blocks.forEach((b) => b.forEach((k) => count.set(k, (count.get(k) ?? 0) + 1)));
  const out: { j: number; k: number; t: number; label: string }[] = [];
  core.blocks.forEach((b, j) =>
    b.forEach((k, t) => out.push({ j, k, t, label: count.get(k)! > 1 ? `${core.indicatorNames[k]} (${core.names[j]})` : core.indicatorNames[k] })),
  );
  return out;
}

export function reachability(core: CoreModel): boolean[][] {
  const J = core.J;
  const r = Array.from({ length: J }, () => new Array(J).fill(false));
  for (let s = 0; s < J; s++) {
    const stack = [...core.succ[s]];
    while (stack.length) {
      const x = stack.pop()!;
      if (r[s][x]) continue;
      r[s][x] = true;
      stack.push(...core.succ[x]);
    }
  }
  return r;
}

export function hasIndirect(core: CoreModel): boolean[][] {
  const J = core.J;
  const reach = reachability(core);
  const out = Array.from({ length: J }, () => new Array(J).fill(false));
  for (let i = 0; i < J; i++) for (const m of core.succ[i]) for (let j = 0; j < J; j++) if (reach[m][j]) out[i][j] = true;
  return out;
}

function constructMatrix(core: CoreModel, M: Mat, mask: (i: number, j: number) => boolean): Cell[][] {
  return core.names.map((_, i) => core.names.map((__, j) => (mask(i, j) ? nanToNull(M[i][j]) : null)));
}

export function pathLabel(core: CoreModel, path: number[]): string {
  return path.map((i) => core.names[i]).join(' -> ');
}

export function caseLabels(run: PlsRun): string[] {
  return Array.from(run.prepared.rowIndex, (i) => String(i + 1));
}

function columnsTable(id: string, title: string, rows: string[], names: string[], cols: ArrayLike<number>[]): ResultTable {
  const data: Cell[][] = rows.map((_, i) => cols.map((c) => nanToNull(c[i])));
  return { id, title, rows, cols: names, data, corner: 'Case' };
}

function correlationOfColumns(cols: Float64Array[]): Mat {
  const p = cols.length;
  const n = cols[0]?.length ?? 0;
  const m = cols.map((c) => c.reduce((s, v) => s + v, 0) / n);
  const sd = cols.map((c, j) => Math.sqrt(c.reduce((s, v) => s + (v - m[j]) ** 2, 0) / (n - 1)));
  return Array.from({ length: p }, (_, a) =>
    Array.from({ length: p }, (_, b) => {
      if (a === b) return 1;
      let s = 0;
      for (let i = 0; i < n; i++) s += (cols[a][i] - m[a]) * (cols[b][i] - m[b]);
      return s / (n - 1) / (sd[a] * sd[b]);
    }),
  );
}

export interface PlsReportBundle {
  tables: Record<string, ResultTable>;
  nav: NavNode[];
  overlay: DiagramOverlay;
  log: string[];
  warnings: string[];
}

export function buildPlsTables(run: PlsRun, datasetName = 'Dataset'): PlsReportBundle {
  const { core, pls, structural, reliability: rel, fit } = run.estimates;
  const est = run.estimates;
  const names = core.names;
  const J = core.J;
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const pairs = outerPairs(core);
  const reach = reachability(core);
  const ind = hasIndirect(core);
  const isPath = (i: number, j: number) => core.pred[j].includes(i);
  const endo = names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  const refl = names.map((_, j) => j).filter((j) => core.modes[j] === 'A');
  const warnings: string[] = [];
  const log: string[] = [];

  // ---------- Final results
  add({ id: 'pathCoefficients', title: 'Path coefficients', rows: names, cols: names, data: constructMatrix(core, structural.B, isPath), matrix: { sep: ' -> ', valueTitle: 'Path coefficients' } });
  add({ id: 'totalIndirectEffects', title: 'Total indirect effects', rows: names, cols: names, data: constructMatrix(core, structural.totalIndirect, (i, j) => ind[i][j]), matrix: { sep: ' -> ', valueTitle: 'Total indirect effects' } });
  add({
    id: 'specificIndirectEffects',
    title: 'Specific indirect effects',
    rows: structural.specific.map((s) => pathLabel(core, s.path)),
    cols: ['Specific indirect effects'],
    data: structural.specific.map((s) => [s.value]),
  });
  add({ id: 'totalEffects', title: 'Total effects', rows: names, cols: names, data: constructMatrix(core, structural.total, (i, j) => reach[i][j]), matrix: { sep: ' -> ', valueTitle: 'Total effects' } });

  const indRows = uniqueIndicatorRows(core);
  const outerMatrix = (value: (j: number, k: number, t: number) => number): Cell[][] =>
    indRows.map((r) => names.map((_, j) => {
      const t = core.blocks[j].indexOf(r.k);
      return t >= 0 ? nanToNull(value(j, r.k, t)) : null;
    }));
  add({ id: 'outerLoadings', title: 'Outer loadings', rows: indRows.map((r) => r.label), cols: names, data: outerMatrix((j, k) => pls.SW[k][j]), matrix: { sep: ' <- ', valueTitle: 'Outer loadings' }, threshold: 'loading' });
  add({ id: 'outerWeights', title: 'Outer weights', rows: indRows.map((r) => r.label), cols: names, data: outerMatrix((j, _k, t) => pls.weights[j][t]), matrix: { sep: ' -> ', valueTitle: 'Outer weights' } });

  const cases = caseLabels(run);
  add(columnsTable('latentVariableScores', 'Latent variable scores', cases, names, run.scores));
  add({ id: 'latentVariableCorrelations', title: 'Latent variable correlations', rows: names, cols: names, data: pls.C.map((r) => r.map(nanToNull)) });
  add({ id: 'latentVariableCovariances', title: 'Latent variable covariances', rows: names, cols: names, data: pls.C.map((r) => r.map(nanToNull)) });

  // residuals
  const outerRes = pairs.map(({ j, k }) => {
    const z = run.zData[k];
    const y = run.scores[j];
    const lam = pls.SW[k][j];
    return Float64Array.from(z, (v, i) => v - lam * y[i]);
  });
  const outerResLabels = pairs.map((p) => p.label);
  add(columnsTable('outerResidualScores', 'Outer model residual scores', cases, outerResLabels, outerRes));
  add({ id: 'outerResidualCorrelations', title: 'Outer model residual correlations', rows: outerResLabels, cols: outerResLabels, data: correlationOfColumns(outerRes).map((r) => r.map(nanToNull)) });
  const innerRes = endo.map((j) => {
    const y = run.scores[j];
    return Float64Array.from(y, (v, i) => v - core.pred[j].reduce((s, p) => s + structural.B[p][j] * run.scores[p][i], 0));
  });
  const endoNames = endo.map((j) => names[j]);
  add(columnsTable('innerResidualScores', 'Inner model residual scores', cases, endoNames, innerRes));
  add({ id: 'innerResidualCorrelations', title: 'Inner model residual correlations', rows: endoNames, cols: endoNames, data: correlationOfColumns(innerRes).map((r) => r.map(nanToNull)) });

  // unstandardized results
  const un = run.unstandardized;
  if (un) {
    const label = un.metric === 'meanCentered' ? 'mean-centered' : 'unstandardized';
    add({ id: 'pathCoefficientsUnstd', title: `Path coefficients (${label})`, rows: names, cols: names, data: constructMatrix(core, un.B, isPath), matrix: { sep: ' -> ', valueTitle: 'Path coefficients' } });
    add({ id: 'interceptsUnstd', title: `Intercepts (${label})`, rows: endoNames, cols: ['Intercept'], data: endo.map((j) => [nanToNull(un.intercepts[j])]) });
    add({ id: 'outerWeightsUnstd', title: `Outer weights (${label})`, rows: indRows.map((r) => r.label), cols: names, data: outerMatrix((j, _k, t) => un.weights[j][t]), matrix: { sep: ' -> ', valueTitle: 'Outer weights' } });
    add(columnsTable('latentVariableScoresUnstd', `Latent variable scores (${label})`, cases, names, un.scores));
  }

  // ---------- Quality criteria
  add({
    id: 'rSquare',
    title: 'R-square',
    rows: endoNames,
    cols: ['R-square', 'R-square adjusted'],
    data: endo.map((j) => [nanToNull(structural.r2[j]), nanToNull(structural.r2adj[j])]),
  });
  add({ id: 'fSquare', title: 'f-square', rows: names, cols: names, data: constructMatrix(core, structural.f2, isPath), matrix: { sep: ' -> ', valueTitle: 'f-square' }, threshold: 'f2' });
  add({
    id: 'constructReliability',
    title: 'Construct reliability and validity',
    rows: refl.map((j) => names[j]),
    cols: ["Cronbach's alpha", 'Composite reliability (rho_a)', 'Composite reliability (rho_c)', 'Average variance extracted (AVE)'],
    data: refl.map((j) => [nanToNull(rel[j].alpha), nanToNull(rel[j].rhoA), nanToNull(rel[j].rhoC), nanToNull(rel[j].ave)]),
    threshold: ['reliability', 'reliability', 'reliability', 'ave'],
  });
  const reflNames = refl.map((j) => names[j]);
  const lowerOf = (M: Mat) => refl.map((i, a) => refl.map((j, b) => (b < a ? nanToNull(M[i][j]) : null)));
  add({ id: 'htmt', title: 'Heterotrait-monotrait ratio (HTMT)', rows: reflNames, cols: reflNames, data: lowerOf(est.htmt), matrix: { sep: ' <-> ', valueTitle: 'Heterotrait-monotrait ratio (HTMT)', lowerOnly: true }, threshold: 'htmt' });
  if (est.htmt2)
    add({ id: 'htmt2', title: 'Heterotrait-monotrait ratio (HTMT2)', rows: reflNames, cols: reflNames, data: lowerOf(est.htmt2), matrix: { sep: ' <-> ', valueTitle: 'Heterotrait-monotrait ratio (HTMT2)', lowerOnly: true }, threshold: 'htmt' });
  add({
    id: 'fornellLarcker',
    title: 'Fornell-Larcker criterion',
    rows: names,
    cols: names,
    data: names.map((_, i) => names.map((__, j) => (j < i ? nanToNull(pls.C[i][j]) : j === i ? (core.modes[i] === 'A' ? nanToNull(Math.sqrt(rel[i].ave)) : null) : null))),
  });
  add({ id: 'crossLoadings', title: 'Cross loadings', rows: core.indicatorNames, cols: names, data: pls.SW.map((r) => r.map(nanToNull)) });
  add({
    id: 'outerVif',
    title: 'Collinearity statistics (VIF) - outer model',
    rows: pairs.map((p) => p.label),
    cols: ['VIF'],
    data: pairs.map(({ j, t }) => [nanToNull(est.outerVif[j][t])]),
    threshold: 'vif',
  });
  add({ id: 'innerVif', title: 'Collinearity statistics (VIF) - inner model', rows: names, cols: names, data: constructMatrix(core, structural.innerVif, isPath), matrix: { sep: ' -> ', valueTitle: 'VIF' }, threshold: 'vif' });
  if (fit) {
    const f = (k: keyof typeof fit.saturated) => [nanToNull(fit.saturated[k]), nanToNull(fit.estimated[k])];
    add({
      id: 'modelFit',
      title: 'Model fit',
      rows: ['SRMR', 'd_ULS', 'd_G', 'Chi-square', 'NFI'],
      cols: ['Saturated model', 'Estimated model'],
      data: [f('srmr'), f('dUls'), f('dG'), f('chiSquare'), f('nfi')],
    });
    add({ id: 'rmsTheta', title: 'rms Theta', rows: ['rms Theta'], cols: ['Value'], data: [[nanToNull(fit.rmsTheta)]] });
  }
  if (est.selection) {
    add({
      id: 'modelSelection',
      title: 'Model selection criteria',
      rows: endoNames,
      cols: ['BIC (Bayesian information criterion)', 'AIC (Akaike information criterion)', 'GM (Geweke-Meese criterion)'],
      data: endo.map((j) => {
        const s = est.selection![j]!;
        return [nanToNull(s.bic), nanToNull(s.aic), nanToNull(s.gm)];
      }),
    });
  }
  add({
    id: 'minimumSampleSize',
    title: 'Minimum sample size (inverse square root method)',
    rows: ['Minimum absolute path coefficient', 'z(1 - α) + z(1 - β)', 'Significance level', 'Statistical power', 'Minimum sample size', 'Sample size used'],
    cols: ['Value'],
    data: [[nanToNull(est.minSample.betaMin)], [est.minSample.zSum], [0.05], [0.8], [nanToNull(est.minSample.nMin)], [run.prepared.n]],
    note: 'Kock & Hadaya (2018): N > ((z(1-α) + z(power)) / |β_min|)², one-tailed test.',
  });

  // ---------- Algorithm
  const s = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', run.prepared.n],
    ['Missing values (cells)', run.prepared.missingCells],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[s.weightingScheme]],
    ['Maximum number of iterations', s.maxIterations],
    ['Stop criterion', `10^-${s.stopCriterionExponent}`],
    ['Initial weights', s.initialWeights && Object.keys(s.initialWeights).length ? 'Individual' : '+1 (all)'],
    ['Results', SETTING_LABELS.metric[s.resultsMetric]],
    ['Iterations', pls.iterations],
    ['Converged', pls.converged ? 'Yes' : 'No'],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });
  if (pls.history) {
    const labels = pairs.map((p) => `${core.indicatorNames[p.k]} -> ${names[p.j]}`);
    add({
      id: 'stopCriterionChanges',
      title: 'Stop criterion changes',
      rows: pls.history.map((_, i) => `Iteration ${i}`),
      cols: [...labels, 'Stop criterion (Σ|Δw|)'],
      data: pls.history.map((h) => [...h.weights, nanToNull(h.change)]),
      corner: 'Iteration',
    });
  }
  if (!pls.converged) warnings.push(`The PLS-SEM algorithm did not converge within ${s.maxIterations} iterations.`);
  log.push(`PLS-SEM algorithm ${pls.converged ? 'converged' : 'stopped'} after ${pls.iterations} iteration(s) (stop criterion 10^-${s.stopCriterionExponent}).`);
  log.push(`${run.prepared.n} of ${run.prepared.totalRows} observations used; ${run.prepared.missingCells} missing cell(s) handled by ${SETTING_LABELS.missing[run.prepared.treatment].toLowerCase()}.`);
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  // ---------- Model and data
  add({
    id: 'modelSetup',
    title: 'Model setup',
    rows: names,
    cols: ['Measurement model', 'Indicators', 'Predecessors', 'Successors'],
    data: names.map((_, j) => [
      core.modes[j] === 'A' ? 'Reflective (Mode A)' : 'Formative (Mode B)',
      core.blocks[j].map((k) => core.indicatorNames[k]).join(', '),
      core.pred[j].map((i) => names[i]).join(', '),
      core.succ[j].map((i) => names[i]).join(', '),
    ]),
  });
  add(columnsTable('indicatorDataOriginal', 'Indicator data (original)', cases, core.indicatorNames, run.prepared.scoreColumns));
  add(columnsTable('indicatorDataStandardized', 'Indicator data (standardized)', cases, core.indicatorNames, run.zData));
  add({ id: 'indicatorCorrelations', title: 'Indicator data (correlations)', rows: core.indicatorNames, cols: core.indicatorNames, data: run.estimates.S.map((r) => r.map(nanToNull)) });
  if (fit) {
    add({ id: 'impliedSaturated', title: 'Model implied saturated correlation matrix', rows: core.indicatorNames, cols: core.indicatorNames, data: fit.impliedSaturated.map((r) => r.map(nanToNull)) });
    add({ id: 'impliedEstimated', title: 'Model implied estimated correlation matrix', rows: core.indicatorNames, cols: core.indicatorNames, data: fit.impliedEstimated.map((r) => r.map(nanToNull)) });
  }

  // ---------- overlay
  const overlay: DiagramOverlay = { constructs: {}, paths: {}, outer: {} };
  names.forEach((n, j) => {
    const v: Record<string, number> = {};
    if (core.pred[j].length) {
      v.r2 = structural.r2[j];
      v.r2adj = structural.r2adj[j];
    }
    if (core.modes[j] === 'A') {
      v.ave = rel[j].ave;
      v.alpha = rel[j].alpha;
      v.rhoA = rel[j].rhoA;
      v.rhoC = rel[j].rhoC;
    }
    overlay.constructs[n] = v;
  });
  for (let j = 0; j < J; j++) for (const i of core.pred[j]) overlay.paths[`${names[i]} -> ${names[j]}`] = { coef: structural.B[i][j], f2: structural.f2[i][j] };
  for (const p of pairs) overlay.outer[`${names[p.j]}|${core.indicatorNames[p.k]}`] = { loading: pls.SW[p.k][p.j], weight: pls.weights[p.j][p.t] };

  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    {
      label: 'Final results',
      children: [
        { label: 'Path coefficients', tableId: 'pathCoefficients' },
        { label: 'Indirect effects', children: [{ label: 'Total indirect effects', tableId: 'totalIndirectEffects' }, { label: 'Specific indirect effects', tableId: 'specificIndirectEffects' }] },
        { label: 'Total effects', tableId: 'totalEffects' },
        { label: 'Outer loadings', tableId: 'outerLoadings' },
        { label: 'Outer weights', tableId: 'outerWeights' },
        {
          label: 'Latent variables',
          children: [
            { label: 'Scores', tableId: 'latentVariableScores' },
            { label: 'Correlations', tableId: 'latentVariableCorrelations' },
            { label: 'Covariances', tableId: 'latentVariableCovariances' },
          ],
        },
        {
          label: 'Residuals',
          children: [
            { label: 'Outer model residual scores', tableId: 'outerResidualScores' },
            { label: 'Outer model residual correlations', tableId: 'outerResidualCorrelations' },
            { label: 'Inner model residual scores', tableId: 'innerResidualScores' },
            { label: 'Inner model residual correlations', tableId: 'innerResidualCorrelations' },
          ],
        },
        ...(un
          ? [
              {
                label: un.metric === 'meanCentered' ? 'Mean-centered results' : 'Unstandardized results',
                children: [
                  { label: 'Path coefficients', tableId: 'pathCoefficientsUnstd' },
                  { label: 'Intercepts', tableId: 'interceptsUnstd' },
                  { label: 'Outer weights', tableId: 'outerWeightsUnstd' },
                  { label: 'Latent variable scores', tableId: 'latentVariableScoresUnstd' },
                ],
              },
            ]
          : []),
      ],
    },
    {
      label: 'Quality criteria',
      children: [
        { label: 'R-square', tableId: 'rSquare' },
        { label: 'f-square', tableId: 'fSquare' },
        { label: 'Construct reliability and validity', tableId: 'constructReliability' },
        {
          label: 'Discriminant validity',
          children: [
            { label: 'Heterotrait-monotrait ratio (HTMT)', tableId: 'htmt' },
            ...(T.htmt2 ? [{ label: 'Heterotrait-monotrait ratio (HTMT2)', tableId: 'htmt2' }] : []),
            { label: 'Fornell-Larcker criterion', tableId: 'fornellLarcker' },
            { label: 'Cross loadings', tableId: 'crossLoadings' },
          ],
        },
        {
          label: 'Collinearity statistics (VIF)',
          children: [
            { label: 'Outer model', tableId: 'outerVif' },
            { label: 'Inner model', tableId: 'innerVif' },
          ],
        },
        ...(T.modelFit ? [{ label: 'Model fit', children: [{ label: 'Fit summary', tableId: 'modelFit' }, { label: 'rms Theta', tableId: 'rmsTheta' }] }] : []),
        ...(T.modelSelection ? [{ label: 'Model selection criteria', tableId: 'modelSelection' }] : []),
        { label: 'Minimum sample size', tableId: 'minimumSampleSize' },
      ],
    },
    {
      label: 'Algorithm',
      children: [
        { label: 'Setting', tableId: 'setting' },
        ...(T.stopCriterionChanges ? [{ label: 'Stop criterion changes', tableId: 'stopCriterionChanges' }] : []),
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
    {
      label: 'Model and data',
      children: [
        { label: 'Model setup', tableId: 'modelSetup' },
        {
          label: 'Indicator data',
          children: [
            { label: 'Original', tableId: 'indicatorDataOriginal' },
            { label: 'Standardized', tableId: 'indicatorDataStandardized' },
            { label: 'Correlations', tableId: 'indicatorCorrelations' },
            ...(T.impliedSaturated ? [{ label: 'Implied correlations (saturated)', tableId: 'impliedSaturated' }] : []),
            ...(T.impliedEstimated ? [{ label: 'Implied correlations (estimated)', tableId: 'impliedEstimated' }] : []),
          ],
        },
      ],
    },
  ];
  return { tables: T, nav, overlay, log, warnings };
}

/** Rows for indicator x construct matrices: one row per unique indicator (model order). */
function uniqueIndicatorRows(core: CoreModel): { k: number; label: string }[] {
  const seen = new Set<number>();
  const rows: { k: number; label: string }[] = [];
  core.blocks.forEach((b) =>
    b.forEach((k) => {
      if (seen.has(k)) return;
      seen.add(k);
      rows.push({ k, label: core.indicatorNames[k] });
    }),
  );
  return rows;
}

export function buildPlsReport(run: PlsRun, title: string, datasetName = 'Dataset'): ReportData {
  const b = buildPlsTables(run, datasetName);
  return {
    procedure: 'pls',
    title,
    createdAt: new Date().toISOString(),
    nav: b.nav,
    tables: b.tables,
    overlay: b.overlay,
    log: b.log,
    warnings: b.warnings,
  };
}
