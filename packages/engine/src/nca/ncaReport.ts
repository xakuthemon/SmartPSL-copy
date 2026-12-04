import type { PlsRun } from '../pls/pipeline';
import { buildPlsTables, caseLabels, SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import type { NcaDisplay, NcaResult } from './nca';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export const NCA_DISPLAY_LABEL: Record<NcaDisplay, string> = { percentRange: 'Percentage of range', actual: 'Actual values', percentile: 'Percentiles' };
const UNIT: Record<NcaDisplay, string> = { percentRange: '% of range', actual: 'actual', percentile: 'percentile' };

function levelLabel(v: number, display: NcaDisplay): string {
  if (display === 'actual') return v.toFixed(3);
  const r = Math.round(v * 1e6) / 1e6;
  return Number.isInteger(r) ? String(r) : r.toFixed(2);
}

export function buildNcaReport(run: PlsRun, nca: NcaResult, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const s = nca.settings;
  const conds = nca.conditions;
  const names = conds.map((c) => c.name);
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const tested = nca.permutations > 0;

  add({
    id: 'ncaEffectSizes',
    title: `NCA effect sizes (d): ${nca.target}`,
    rows: names,
    cols: tested ? ['CE-FDH d', 'CE-FDH p value', 'CR-FDH d', 'CR-FDH p value'] : ['CE-FDH d', 'CR-FDH d'],
    data: conds.map((c) => (tested ? [nn(c.ce.effect), nn(c.ce.p), nn(c.cr.effect), nn(c.cr.p)] : [nn(c.ce.effect), nn(c.cr.effect)])),
    threshold: tested ? ['none', 'pvalue', 'none', 'pvalue'] : undefined,
    corner: 'Condition',
    note: `d = ceiling zone / scope (0 ≤ d ≤ 1; Dul 2016: 0–0.1 small, 0.1–0.3 medium, 0.3–0.5 large, ≥ 0.5 very large).${tested ? ` p values from ${nca.permutations} permutations.` : ''}`,
  });
  add({
    id: 'ncaCeilings',
    title: 'Ceiling lines',
    rows: names,
    cols: ['CE-FDH ceiling zone', 'CE-FDH accuracy (%)', 'CR-FDH ceiling zone', 'CR-FDH accuracy (%)', 'CR-FDH cases above', 'CR-FDH fit (%)', 'CR-FDH slope', 'CR-FDH intercept'],
    data: conds.map((c) => [nn(c.ce.zone), nn(c.ce.accuracy), nn(c.cr.zone), nn(c.cr.accuracy), nn(c.cr.above), nn(c.cr.fit), nn(c.cr.slope), nn(c.cr.intercept)]),
    integerCols: [4],
    corner: 'Condition',
    note: 'Accuracy = percentage of cases on or below the ceiling; fit = 100 − |d − d(CE-FDH)| / d(CE-FDH) · 100. CR-FDH = OLS line through the CE-FDH peers.',
  });
  add({
    id: 'ncaScope',
    title: 'Scope',
    rows: names,
    cols: ['Scope', 'X minimum', 'X maximum', 'Y minimum', 'Y maximum', 'CE-FDH peers'],
    data: conds.map((c) => [nn(c.scope.area), c.scope.xLow, c.scope.xHigh, c.scope.yLow, c.scope.yHigh, c.peers.x.length]),
    integerCols: [5],
    corner: 'Condition',
    note: 'Empirical scope: observed minimum and maximum of the condition (X) and the outcome (Y).',
  });
  const rows = nca.levels.map((l) => levelLabel(l.label, s.bottleneckY));
  const bnNote = `Required level of each condition (${UNIT[s.bottleneckX]}) for the outcome level in the row (${UNIT[s.bottleneckY]}). NN = not necessary (any observed level of the condition allows the outcome level); NA = the outcome level is not reached within the observed range of the condition.`;
  for (const [id, label, key] of [
    ['bottleneckCeFdh', 'CE-FDH', 'bottleneckCe'],
    ['bottleneckCrFdh', 'CR-FDH', 'bottleneckCr'],
  ] as const)
    add({
      id,
      title: `Bottleneck table (${label})`,
      rows,
      cols: names,
      data: nca.levels.map((_, r) => conds.map((c) => c[key][r])),
      corner: `${nca.target} (${UNIT[s.bottleneckY]})`,
      note: bnNote,
    });
  const metric = s.scores === 'rescaled' ? 'rescaled 0–100' : 'unstandardized';
  add({
    id: 'ncaData',
    title: `Construct scores used (${metric})`,
    rows: caseLabels(run),
    cols: [nca.target, ...names],
    data: caseLabels(run).map((_, i) => [nca.y[i], ...conds.map((c) => c.x[i])]),
    corner: 'Case',
  });

  const base = buildPlsTables(run, datasetName);
  for (const id of ['pathCoefficients', 'totalEffects', 'rSquare']) add(base.tables[id]);

  const ps = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Outcome (target construct)', nca.target],
    ['Conditions', s.conditions === 'all' ? 'All predecessors' : 'Direct predecessors'],
    ['Construct scores', s.scores === 'rescaled' ? 'Rescaled latent variable scores (0–100)' : 'Unstandardized latent variable scores'],
    ['Ceiling lines', 'CE-FDH, CR-FDH'],
    ['Scope', 'Empirical'],
    ['Bottleneck steps', s.steps],
    ['Bottleneck outcome levels', NCA_DISPLAY_LABEL[s.bottleneckY]],
    ['Bottleneck condition levels', NCA_DISPLAY_LABEL[s.bottleneckX]],
    ['Permutations', nca.permutations],
    ['Random seed', tested ? s.seed : '–'],
    ['Significance level', s.alpha],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', run.prepared.n],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[ps.weightingScheme]],
    ['Maximum number of iterations', ps.maxIterations],
    ['Stop criterion', `10^-${ps.stopCriterionExponent}`],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });
  const log = [
    ...base.log,
    `NCA of "${nca.target}" (outcome) with ${conds.length} condition(s) on ${metric} construct scores: CE-FDH and CR-FDH ceilings, empirical scope.`,
    tested
      ? `Permutation test: ${nca.permutations} permutations of the outcome scores (seed ${s.seed}); every condition is paired with the same permuted outcome; p = share of permuted effect sizes ≥ the observed effect size.`
      : 'No permutation test (0 permutations).',
  ];
  if (elapsedMs !== undefined) log.push(`Computation time: ${(elapsedMs / 1000).toFixed(1)} s.`);
  const warnings = [...base.warnings, ...nca.warnings];
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  const nav: NavNode[] = [
    { label: 'NCA plots', view: 'ncaPlots' },
    {
      label: 'Final results',
      children: [
        { label: 'Effect sizes', tableId: 'ncaEffectSizes' },
        { label: 'Ceiling lines', tableId: 'ncaCeilings' },
        { label: 'Bottleneck table (CE-FDH)', tableId: 'bottleneckCeFdh' },
        { label: 'Bottleneck table (CR-FDH)', tableId: 'bottleneckCrFdh' },
        { label: 'Scope', tableId: 'ncaScope' },
        { label: 'Construct scores used', tableId: 'ncaData' },
      ],
    },
    {
      label: 'PLS-SEM results',
      children: [
        { label: 'Path coefficients', tableId: 'pathCoefficients' },
        { label: 'Total effects', tableId: 'totalEffects' },
        { label: 'R-square', tableId: 'rSquare' },
      ],
    },
    {
      label: 'Algorithm',
      children: [
        { label: 'Setting', tableId: 'setting' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return {
    procedure: 'nca',
    title,
    createdAt: new Date().toISOString(),
    nav,
    tables: T,
    overlay: base.overlay,
    log,
    warnings,
    alpha: s.alpha,
    nca: {
      target: nca.target,
      metric,
      plots: conds.map((c) => ({
        condition: c.name,
        x: Array.from(c.x),
        y: Array.from(nca.y),
        scope: { xLow: c.scope.xLow, xHigh: c.scope.xHigh, yLow: c.scope.yLow, yHigh: c.scope.yHigh },
        peers: c.peers,
        cr: Number.isFinite(c.cr.slope) ? { slope: c.cr.slope, intercept: c.cr.intercept } : null,
        dCe: c.ce.effect,
        dCr: c.cr.effect,
      })),
    },
  };
}
