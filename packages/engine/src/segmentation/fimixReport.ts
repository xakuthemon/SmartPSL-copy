import type { PlsRun } from '../pls/pipeline';
import { caseLabels, SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import { fimixAssignment, type FimixResult } from './fimix';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export const FIMIX_FIT_ROWS: [keyof FimixResult['fit'], string][] = [
  ['aic', "AIC (Akaike's information criterion)"],
  ['aic3', 'AIC3 (modified AIC with factor 3)'],
  ['aic4', 'AIC4 (modified AIC with factor 4)'],
  ['bic', 'BIC (Bayesian information criterion)'],
  ['caic', 'CAIC (consistent AIC)'],
  ['hq', 'HQ (Hannan-Quinn criterion)'],
  ['mdl5', 'MDL5 (minimum description length with factor 5)'],
  ['lnL', 'LnL (log-likelihood)'],
  ['en', 'EN (normed entropy statistic)'],
  ['nfi', 'NFI (non-fuzzy index)'],
  ['nec', 'NEC (normalized entropy criterion)'],
];

export function buildFimixReport(run: PlsRun, fx: FimixResult, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const s = fx.settings;
  const d = fx.data;
  const K = fx.best.segments.length;
  const segNames = fx.best.segments.map((_, k) => `Segment ${k + 1}`);
  const cols = ['Original', ...segNames];
  const endoNames = d.endogenous.map((m) => d.names[m]);
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const metric = s.scores === 'unstandardized' ? 'unstandardized' : 'standardized';
  const all = [fx.single.segments[0], ...fx.best.segments];

  const pathRows: string[] = [];
  const pathData: Cell[][] = [];
  d.endogenous.forEach((m, e) =>
    d.pred[e].forEach((p, q) => {
      pathRows.push(`${d.names[p]} -> ${d.names[m]}`);
      pathData.push(all.map((g) => nn(g.coef[e][q])));
    }),
  );
  add({
    id: 'fimixPaths',
    title: 'Path coefficients',
    rows: pathRows,
    cols,
    data: pathData,
    corner: 'Path',
    note: `Segment-specific regression coefficients of the ${metric} construct scores${d.intercepts ? ' (with intercepts)' : ''}. Original = the same regressions on the full sample (one segment).`,
  });
  if (d.intercepts)
    add({ id: 'fimixIntercepts', title: 'Intercepts', rows: endoNames, cols, data: endoNames.map((_, e) => all.map((g) => nn(g.intercept[e]))), corner: 'Construct' });
  add({ id: 'fimixRSquare', title: 'R-square', rows: endoNames, cols, data: endoNames.map((_, e) => all.map((g) => nn(g.r2[e]))), corner: 'Construct', note: 'Weighted by the membership probabilities of the segment.' });
  add({ id: 'fimixResiduals', title: 'Residual variances', rows: endoNames, cols, data: endoNames.map((_, e) => all.map((g) => nn(g.psi[e]))), corner: 'Construct' });

  const assign = fimixAssignment(fx.best.P);
  const counts = new Array(K).fill(0);
  for (const k of assign) counts[k]++;
  add({
    id: 'fimixSegmentSizes',
    title: 'Segment sizes',
    rows: segNames,
    cols: ['Relative segment size (ρ)', 'Cases (maximum probability)', 'Share of cases (maximum probability)'],
    data: segNames.map((_, k) => [nn(fx.best.segments[k].rho), counts[k], counts[k] / d.N]),
    integerCols: [1],
    corner: 'Segment',
    note: 'ρ = mixing proportion of the segment. Cases are assigned to the segment with the highest membership probability.',
  });
  add({
    id: 'fimixFit',
    title: 'Fit indices',
    rows: FIMIX_FIT_ROWS.map((r) => r[1]),
    cols: [`${K} segment${K === 1 ? '' : 's'}`],
    data: FIMIX_FIT_ROWS.map(([key]) => [nn(fx.fit[key])]),
    corner: 'Criterion',
    note: `Information criteria = −2·LnL + penalty × ${fx.fit.parameters} free parameters (penalty: AIC 2, AIC3 3, AIC4 4, BIC ln N, CAIC ln N + 1, HQ 2·ln ln N, MDL5 5·ln N); N = ${d.N}. EN, NFI and NEC are not defined for one segment; NEC uses the LnL of the one-segment solution (${fx.single.lnL.toFixed(3)}).`,
  });
  add({
    id: 'fimixProbabilities',
    title: 'Membership probabilities',
    rows: caseLabels(run),
    cols: [...segNames, 'Segment (maximum probability)'],
    data: fx.best.P.map((row, i) => [...Array.from(row, (v) => nn(v)), assign[i] + 1]),
    integerCols: [K],
    corner: 'Case',
  });
  add({
    id: 'fimixRepetitions',
    title: 'Repetitions',
    rows: fx.repetitions.map((r) => `Repetition ${r.repetition}`),
    cols: ['LnL', 'Iterations', 'Converged', 'Selected'],
    data: fx.repetitions.map((r) => [nn(r.lnL), r.iterations, r.failed ? `Failed: ${r.failed}` : r.converged ? 'Yes' : 'No', r.repetition === fx.best.repetition ? 'Yes' : '']),
    integerCols: [1],
    corner: 'Repetition',
  });

  const ps = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Number of segments', K],
    ['Maximum number of iterations', s.maxIterations],
    ['Stop criterion (change of LnL)', `10^-${s.stopExponent}`],
    ['Number of repetitions', K === 1 ? 1 : s.repetitions],
    ['Random seed', s.seed],
    ['Construct scores', s.scores === 'unstandardized' ? 'Unstandardized latent variable scores' : 'Standardized latent variable scores'],
    ['Intercepts', d.intercepts ? 'Yes' : 'No'],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', d.N],
    ['PLS weighting scheme', SETTING_LABELS.weightingScheme[ps.weightingScheme]],
    ['PLS maximum number of iterations', ps.maxIterations],
    ['PLS stop criterion', `10^-${ps.stopCriterionExponent}`],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });

  const R = d.pred.reduce((a, p) => a + p.length, 0);
  const ok = fx.repetitions.filter((r) => !r.failed);
  const log = [
    `FIMIX-PLS with ${K} segment(s) on the ${metric} construct scores of the PLS-SEM estimation: ${d.endogenous.length} endogenous construct(s), ${R} structural path(s)${d.intercepts ? ', segment-specific intercepts' : ''}; ${fx.fit.parameters} free parameters.`,
    K === 1
      ? 'One segment: the full-sample regressions (no EM iterations).'
      : `EM algorithm from random membership probabilities (seed ${s.seed}, one random stream per repetition); ${fx.repetitions.length} repetition(s), ${ok.length} without failure; repetition ${fx.best.repetition} has the highest LnL (${fx.best.lnL.toFixed(4)}, ${fx.best.iterations} iterations).`,
    'Segments are numbered by their relative size (largest first).',
  ];
  if (elapsedMs !== undefined) log.push(`Computation time: ${(elapsedMs / 1000).toFixed(1)} s.`);
  const warnings: string[] = [];
  const failed = fx.repetitions.filter((r) => r.failed);
  if (failed.length) warnings.push(`${failed.length} repetition(s) failed (${failed[0].failed}).`);
  const nc = fx.repetitions.filter((r) => !r.failed && !r.converged);
  if (nc.length) warnings.push(`${nc.length} repetition(s) reached the maximum number of iterations (${s.maxIterations}) before the stop criterion.`);
  if (K > 1 && !fx.best.converged) warnings.push('The selected repetition did not converge; increase the maximum number of iterations.');
  counts.forEach((c, k) => {
    if (K > 1 && c === 0) warnings.push(`No case has its highest membership probability in segment ${k + 1}.`);
  });
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'Path coefficients', tableId: 'fimixPaths' },
        ...(d.intercepts ? [{ label: 'Intercepts', tableId: 'fimixIntercepts' }] : []),
        { label: 'R-square', tableId: 'fimixRSquare' },
        { label: 'Residual variances', tableId: 'fimixResiduals' },
        { label: 'Segment sizes', tableId: 'fimixSegmentSizes' },
        { label: 'Membership probabilities', tableId: 'fimixProbabilities' },
      ],
    },
    { label: 'Quality criteria', children: [{ label: 'Fit indices', tableId: 'fimixFit' }] },
    {
      label: 'Algorithm',
      children: [
        { label: 'Repetitions', tableId: 'fimixRepetitions' },
        { label: 'Setting', tableId: 'setting' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return { procedure: 'fimix', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: { constructs: {}, paths: {}, outer: {} }, log, warnings };
}
