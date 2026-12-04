import type { PlsRun } from '../pls/pipeline';
import { buildPlsTables, caseLabels, reachability, SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import type { IpmaResult } from './ipma';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export function buildIpmaReport(run: PlsRun, ipma: IpmaResult, title: string, datasetName = 'Dataset'): ReportData {
  const core = run.estimates.core;
  const names = core.names;
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const reach = reachability(core);

  add({
    id: 'ipmaConstructs',
    title: `Importance-performance map: ${ipma.target} (constructs)`,
    rows: ipma.constructs.map((c) => c.name),
    cols: ['Importance', 'Performance'],
    data: ipma.constructs.map((c) => [nn(c.importance), nn(c.performance)]),
    note: 'Importance = unstandardized total effect on the target construct; performance = mean rescaled construct score (0–100).',
  });
  add({
    id: 'ipmaIndicators',
    title: `Importance-performance map: ${ipma.target} (indicators)`,
    rows: ipma.indicators.map((i) => i.name),
    cols: ['Construct', 'Importance', 'Performance'],
    data: ipma.indicators.map((i) => [i.construct, nn(i.importance), nn(i.performance)]),
    note: 'Indicator importance = rescaled outer weight × total effect of its construct on the target.',
  });
  add({ id: 'constructPerformance', title: 'Construct performances', rows: names, cols: ['Performance'], data: ipma.performance.map((v) => [nn(v)]) });
  add({ id: 'indicatorPerformance', title: 'Indicator performances', rows: core.indicatorNames, cols: ['Performance'], data: ipma.indicatorPerformance.map((v) => [nn(v)]) });
  add({
    id: 'unstdTotalEffects',
    title: 'Unstandardized total effects (rescaled metric)',
    rows: names,
    cols: names,
    data: names.map((_, i) => names.map((__, j) => (reach[i][j] ? nn(ipma.total[i][j]) : null))),
    matrix: { sep: ' -> ', valueTitle: 'Total effects' },
  });
  add({
    id: 'unstdPathCoefficients',
    title: 'Unstandardized path coefficients (rescaled metric)',
    rows: names,
    cols: names,
    data: names.map((_, i) => names.map((__, j) => (core.pred[j].includes(i) ? nn(ipma.B[i][j]) : null))),
    matrix: { sep: ' -> ', valueTitle: 'Path coefficients' },
  });
  const seen = new Set<number>();
  const indRows: number[] = [];
  core.blocks.forEach((b) => b.forEach((k) => !seen.has(k) && (seen.add(k), indRows.push(k))));
  add({
    id: 'rescaledWeights',
    title: 'Rescaled outer weights',
    rows: indRows.map((k) => core.indicatorNames[k]),
    cols: names,
    data: indRows.map((k) => names.map((_, j) => {
      const pos = core.blocks[j].indexOf(k);
      return pos >= 0 ? nn(ipma.weights[j][pos]) : null;
    })),
    matrix: { sep: ' -> ', valueTitle: 'Rescaled outer weights' },
    note: 'Unstandardized weights of the 0–100 rescaled indicators (w / SD), normalized to sum to 1 per construct.',
  });
  add({
    id: 'rescaledScores',
    title: 'Rescaled latent variable scores (0–100)',
    rows: caseLabels(run),
    cols: names,
    data: caseLabels(run).map((_, i) => ipma.scores.map((c) => nn(c[i]))),
    corner: 'Case',
  });
  add({
    id: 'indicatorRanges',
    title: 'Indicator scale ranges',
    rows: ipma.ranges.map((r) => r.name),
    cols: ['Scale minimum', 'Scale maximum', 'Observed minimum', 'Observed maximum'],
    data: ipma.ranges.map((r) => [r.min, r.max, r.observedMin, r.observedMax]),
  });

  const base = buildPlsTables(run, datasetName);
  for (const id of ['pathCoefficients', 'totalEffects', 'outerWeights', 'rSquare']) add(base.tables[id]);

  const s = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Target construct', ipma.target],
    ['Constructs', ipma.scope === 'all' ? 'All predecessors' : 'Direct predecessors'],
    ['Rescaling', '(x − min) / (max − min) · 100'],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', run.prepared.n],
    ['Weighting vector', run.prepared.weightName ?? '–'],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[s.weightingScheme]],
    ['Maximum number of iterations', s.maxIterations],
    ['Stop criterion', `10^-${s.stopCriterionExponent}`],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });
  const log = [...base.log, `IPMA for "${ipma.target}" with ${ipma.constructs.length} construct(s) and ${ipma.indicators.length} indicator(s).`];
  const warnings = [...base.warnings, ...ipma.warnings];
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  const nav: NavNode[] = [
    { label: 'Importance-performance map', view: 'ipmaMap' },
    {
      label: 'Final results',
      children: [
        { label: 'Constructs', tableId: 'ipmaConstructs' },
        { label: 'Indicators', tableId: 'ipmaIndicators' },
        { label: 'Construct performances', tableId: 'constructPerformance' },
        { label: 'Indicator performances', tableId: 'indicatorPerformance' },
        { label: 'Unstandardized total effects', tableId: 'unstdTotalEffects' },
        { label: 'Unstandardized path coefficients', tableId: 'unstdPathCoefficients' },
        { label: 'Rescaled outer weights', tableId: 'rescaledWeights' },
        { label: 'Rescaled latent variable scores', tableId: 'rescaledScores' },
      ],
    },
    {
      label: 'PLS-SEM results',
      children: [
        { label: 'Path coefficients', tableId: 'pathCoefficients' },
        { label: 'Total effects', tableId: 'totalEffects' },
        { label: 'Outer weights', tableId: 'outerWeights' },
        { label: 'R-square', tableId: 'rSquare' },
      ],
    },
    {
      label: 'Algorithm',
      children: [
        { label: 'Setting', tableId: 'setting' },
        { label: 'Indicator scale ranges', tableId: 'indicatorRanges' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return {
    procedure: 'ipma',
    title,
    createdAt: new Date().toISOString(),
    nav,
    tables: T,
    overlay: base.overlay,
    log,
    warnings,
    ipma: {
      target: ipma.target,
      constructs: ipma.constructs.map((c) => ({ label: c.name, importance: c.importance, performance: c.performance })),
      indicators: ipma.indicators.map((i) => ({ label: i.name, importance: i.importance, performance: i.performance })),
    },
  };
}
