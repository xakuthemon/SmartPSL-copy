import type { PlsRun } from '../pls/pipeline';
import { caseLabels, SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import type { PosResult } from './pos';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export const POS_START_LABEL: Record<PosResult['settings']['start'], string> = { random: 'Random', fimix: 'FIMIX-PLS', variable: 'Pre-segmentation variable' };

export function buildPosReport(run: PlsRun, pos: PosResult, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const s = pos.settings;
  const est = run.estimates;
  const core = est.core;
  const K = pos.segments.length;
  const segNames = pos.segments.map((_, k) => `Segment ${k + 1}`);
  const cols = ['Original', ...segNames];
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const endo = core.names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  const targetNames = pos.targets.map((j) => core.names[j]);
  const criterion = s.criterion === 'target' ? `R² of ${targetNames[0]}` : 'sum of the R² of all endogenous constructs';
  const objectiveLabel = `${s.weighted ? 'Size-weighted ' : ''}${criterion}`;

  const pathRows: string[] = [];
  const pathData: Cell[][] = [];
  for (const m of endo)
    for (const p of core.pred[m]) {
      pathRows.push(`${core.names[p]} -> ${core.names[m]}`);
      pathData.push([nn(est.structural.B[p][m]), ...pos.segments.map((g) => nn(g.B[p][m]))]);
    }
  add({ id: 'posPaths', title: 'Path coefficients', rows: pathRows, cols, data: pathData, corner: 'Path', note: 'PLS-SEM estimated separately in every segment (standardized within the segment). Original = full sample.' });
  add({ id: 'posRSquare', title: 'R-square', rows: endo.map((j) => core.names[j]), cols, data: endo.map((j) => [nn(est.structural.r2[j]), ...pos.segments.map((g) => nn(g.r2[j]))]), corner: 'Construct' });
  const outerRows: { label: string; j: number; k: number; t: number }[] = [];
  core.blocks.forEach((b, j) => b.forEach((k, t) => outerRows.push({ label: core.indicatorNames[k], j, k, t })));
  add({
    id: 'posLoadings',
    title: 'Outer loadings',
    rows: outerRows.map((r) => `${r.label} <- ${core.names[r.j]}`),
    cols,
    data: outerRows.map((r) => [nn(est.pls.SW[r.k][r.j]), ...pos.segments.map((g) => nn(g.SW[r.k][r.j]))]),
    corner: 'Indicator',
    threshold: 'loading',
  });
  add({
    id: 'posWeights',
    title: 'Outer weights',
    rows: outerRows.map((r) => `${r.label} -> ${core.names[r.j]}`),
    cols,
    data: outerRows.map((r) => [nn(est.pls.weights[r.j][r.t]), ...pos.segments.map((g) => nn(g.weights[r.j][r.t]))]),
    corner: 'Indicator',
  });
  const initialCounts = new Array(K).fill(0);
  for (const k of pos.initial) initialCounts[k]++;
  const N = pos.assign.length;
  add({
    id: 'posSegmentSizes',
    title: 'Segment sizes',
    rows: segNames,
    cols: ['Cases', 'Relative segment size', 'Cases (initial separation)'],
    data: pos.segments.map((g, k) => [g.n, g.n / N, initialCounts[k]]),
    integerCols: [0, 2],
    corner: 'Segment',
    note: `Minimum segment size: ${pos.minSize} cases.`,
  });
  add({
    id: 'posObjective',
    title: 'Objective criterion',
    rows: ['Initial separation', 'Final segmentation', 'Improvement'],
    cols: [objectiveLabel],
    data: [[nn(pos.initialObjective)], [nn(pos.objective)], [nn(pos.objective - pos.initialObjective)]],
    corner: 'Partition',
    note: s.weighted ? 'Each segment contributes its R² weighted by its relative size (cases / N).' : 'Unweighted sum over the segments.',
  });
  add({
    id: 'posAssignment',
    title: 'Segment assignment',
    rows: caseLabels(run),
    cols: ['Final segment', 'Initial segment'],
    data: Array.from(pos.assign, (k, i) => [k + 1, pos.initial[i] + 1]),
    integerCols: [0, 1],
    corner: 'Case',
  });
  add({
    id: 'posHistory',
    title: 'Iterations',
    rows: pos.history.map((h) => `Iteration ${h.iteration}`),
    cols: [objectiveLabel, 'Cases moved'],
    data: pos.history.map((h) => [nn(h.objective), h.moves]),
    integerCols: [1],
    corner: 'Iteration',
  });

  const ps = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Number of segments', K],
    ['Maximum number of iterations', s.maxIterations],
    ['Search depth', s.searchDepth > 0 ? Math.min(s.searchDepth, N) : N],
    ['Initial separation', s.start === 'variable' && s.variable ? `${POS_START_LABEL[s.start]} (${s.variable})` : POS_START_LABEL[s.start]],
    ['Random seed', s.start === 'random' ? s.seed : '–'],
    ['Optimization criterion', s.criterion === 'target' ? `R² of the target construct (${targetNames[0]})` : 'Sum of R² of all endogenous constructs'],
    ['Weighted by segment size', s.weighted ? 'Yes' : 'No'],
    ['Minimum segment size', pos.minSize],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', N],
    ['PLS weighting scheme', SETTING_LABELS.weightingScheme[ps.weightingScheme]],
    ['PLS maximum number of iterations', ps.maxIterations],
    ['PLS stop criterion', `10^-${ps.stopCriterionExponent}`],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });
  const log = [
    `PLS-POS with ${K} segments; objective: ${objectiveLabel}.`,
    `Initial separation: ${settingRows[4][1]}; objective ${pos.initialObjective.toFixed(4)}.`,
    `Hill-climbing: ${pos.iterations} iteration(s), ${pos.moves} case(s) moved; final objective ${pos.objective.toFixed(4)}. ${pos.converged ? 'Stopped because no reassignment improved the objective.' : 'Stopped at the maximum number of iterations.'}`,
    'Distance of a case to a segment: sum of the squared structural residuals of the objective constructs, with the case scored by the segment’s outer weights and indicator standardization.',
    'Segments are numbered by size (largest first).',
  ];
  if (elapsedMs !== undefined) log.push(`Computation time: ${(elapsedMs / 1000).toFixed(1)} s.`);
  const warnings = [...pos.warnings];
  if (!pos.converged) warnings.push(`PLS-POS stopped at the maximum number of iterations (${s.maxIterations}) while reassignments still improved the objective.`);
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'Path coefficients', tableId: 'posPaths' },
        { label: 'R-square', tableId: 'posRSquare' },
        { label: 'Outer loadings', tableId: 'posLoadings' },
        { label: 'Outer weights', tableId: 'posWeights' },
        { label: 'Segment sizes', tableId: 'posSegmentSizes' },
        { label: 'Segment assignment', tableId: 'posAssignment' },
      ],
    },
    { label: 'Quality criteria', children: [{ label: 'Objective criterion', tableId: 'posObjective' }] },
    {
      label: 'Algorithm',
      children: [
        { label: 'Iterations', tableId: 'posHistory' },
        { label: 'Setting', tableId: 'setting' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return { procedure: 'pos', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: { constructs: {}, paths: {}, outer: {} }, log, warnings };
}
