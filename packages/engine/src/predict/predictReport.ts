import type { MissingTreatment } from '../data/prepare';
import type { PlsAlgorithmSettings } from '../pls/core';
import { SETTING_LABELS } from '../report/plsReport';
import type { Cell, Histogram, NavNode, ReportData, ResultTable } from '../report/types';
import type { ModelComparisonResult } from './modelComparison';
import type { CvpatComparison, CvpatResult, PredictResult, PredictSettings } from './predict';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);
const EMPTY_OVERLAY = { constructs: {}, paths: {}, outer: {} };

const APPROACH = { earliestAntecedents: 'Earliest antecedents (EA)', directAntecedents: 'Direct antecedents (DA)' } as const;
const AGGREGATION = { predictions: 'Average of the case predictions', metrics: 'Average of the repetition metrics' } as const;

function settingTable(rows: [string, Cell][]): ResultTable {
  return { id: 'setting', title: 'Setting', rows: rows.map((r) => r[0]), cols: ['Value'], data: rows.map((r) => [r[1]]), integerCols: [0] };
}

function cvSettingRows(ps: PredictSettings, pls: PlsAlgorithmSettings, missing: MissingTreatment, n: number, datasetName: string): [string, Cell][] {
  return [
    ['Data file', datasetName],
    ['Number of folds', ps.folds],
    ['Number of repetitions', ps.repetitions],
    ['Random seed', ps.seed],
    ['Prediction approach', APPROACH[ps.approach]],
    ['Missing value treatment', SETTING_LABELS.missing[missing]],
    ['Number of observations used', n],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[pls.weightingScheme]],
    ['Maximum number of iterations', pls.maxIterations],
    ['Stop criterion', `10^-${pls.stopCriterionExponent}`],
  ];
}

function logTable(messages: string[]): ResultTable {
  return { id: 'executionLog', title: 'Execution log', rows: messages.map((_, i) => String(i + 1)), cols: ['Message'], data: messages.map((m) => [m]) };
}

function histogram(label: string, group: string, values: ArrayLike<number>, bins = 20): Histogram {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  if (!Number.isFinite(min)) min = max = 0;
  if (!(max > min)) max = min + 1;
  const counts = new Array(bins).fill(0);
  for (let i = 0; i < values.length; i++) if (Number.isFinite(values[i])) counts[Math.min(bins - 1, Math.floor(((values[i] - min) / (max - min)) * bins))]++;
  return { label, group, original: 0, min, max, counts, barsLabel: 'prediction errors of the cases', lineLabel: 'zero error' };
}

export function buildPredictReport(res: PredictResult, pls: PlsAlgorithmSettings, missing: MissingTreatment, title: string, datasetName = 'Dataset'): ReportData {
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const ind = res.indicators.map((x) => x.name);
  const lvNames = res.constructs.map((c) => c.name);
  add({
    id: 'mvSummary',
    title: 'Manifest variable (MV) prediction summary',
    rows: ind,
    cols: ['Q²predict', 'PLS-SEM_RMSE', 'PLS-SEM_MAE', 'PLS-SEM_MAPE', 'LM_RMSE', 'LM_MAE', 'LM_MAPE'],
    data: res.indicators.map((x) => [nn(x.q2), nn(x.pls.rmse), nn(x.pls.mae), nn(x.pls.mape), nn(x.lm.rmse), nn(x.lm.mae), nn(x.lm.mape)]),
    threshold: ['q2', 'none', 'none', 'none', 'none', 'none', 'none'],
    note: 'Q²predict = 1 − SSE(PLS-SEM) / SSE(training-sample mean). MAPE in percent (cases with a non-zero value). Compare PLS-SEM with the linear model (LM) benchmark indicator by indicator.',
  });
  add({
    id: 'lvSummary',
    title: 'Latent variable (LV) prediction summary',
    rows: lvNames,
    cols: ['Q²predict', 'RMSE', 'MAE'],
    data: res.constructs.map((c) => [nn(c.q2), nn(c.rmse), nn(c.mae)]),
    threshold: ['q2', 'none', 'none'],
    note: 'Construct scores in the standardized metric of the training samples; the naive benchmark is the training mean (0).',
  });
  const errs = (pred: Float64Array[]) => res.actual.map((y, t) => Float64Array.from(y, (v, i) => v - pred[t][i]));
  const plsErr = errs(res.plsPredictions);
  const lmErr = errs(res.lmPredictions);
  const caseTable = (id: string, tt: string, names: string[], cols: ArrayLike<number>[]): ResultTable => ({
    id,
    title: tt,
    rows: res.cases,
    cols: names,
    data: res.cases.map((_, i) => cols.map((c) => nn(c[i]))),
    corner: 'Case',
  });
  add(caseTable('mvPredictions', 'MV predictions (PLS-SEM)', ind, res.plsPredictions));
  add(caseTable('mvErrors', 'MV prediction errors (PLS-SEM)', ind, plsErr));
  add(caseTable('lmPredictions', 'MV predictions (LM)', ind, res.lmPredictions));
  add(caseTable('lmErrors', 'MV prediction errors (LM)', ind, lmErr));
  add(caseTable('lvPredictions', 'LV predictions', lvNames, res.lvPredictions));
  add(
    caseTable(
      'lvErrors',
      'LV prediction errors',
      lvNames,
      res.lvActual.map((a, e) => Float64Array.from(a, (v, i) => v - res.lvPredictions[e][i])),
    ),
  );
  const s = res.settings;
  add(settingTable([['Model', res.model], ...cvSettingRows(s, pls, missing, res.n, datasetName), ['Repetitions combined by', AGGREGATION[s.aggregation]]]));
  const log = [
    `PLSpredict: ${s.folds} folds × ${s.repetitions} repetitions, ${res.n} cases, ${res.indicators.length} endogenous indicator(s).`,
    `Q²predict > 0 for ${res.indicators.filter((x) => x.q2 > 0).length} of ${res.indicators.length} indicator(s); PLS-SEM RMSE below LM RMSE for ${res.indicators.filter((x) => x.pls.rmse < x.lm.rmse).length}.`,
  ];
  add(logTable([...log, ...res.warnings]));
  const histograms = [
    ...ind.map((nm, t) => histogram(nm, 'PLS-SEM prediction errors', plsErr[t])),
    ...ind.map((nm, t) => histogram(nm, 'LM prediction errors', lmErr[t])),
    ...lvNames.map((nm, e) => histogram(nm, 'LV prediction errors', T.lvErrors.data.map((r) => (r[e] as number) ?? NaN))),
  ];
  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'MV prediction summary', tableId: 'mvSummary' },
        { label: 'LV prediction summary', tableId: 'lvSummary' },
      ],
    },
    {
      label: 'Case-wise results',
      children: [
        { label: 'MV predictions (PLS-SEM)', tableId: 'mvPredictions' },
        { label: 'MV prediction errors (PLS-SEM)', tableId: 'mvErrors' },
        { label: 'MV predictions (LM)', tableId: 'lmPredictions' },
        { label: 'MV prediction errors (LM)', tableId: 'lmErrors' },
        { label: 'LV predictions', tableId: 'lvPredictions' },
        { label: 'LV prediction errors', tableId: 'lvErrors' },
        { label: 'Error histograms', view: 'histograms' },
      ],
    },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'predict', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: EMPTY_OVERLAY, histograms, log, warnings: res.warnings };
}

function cvpatTable(id: string, title: string, c: CvpatComparison, note: string, twoSided = false): ResultTable {
  return {
    id,
    title,
    rows: c.rows.map((r) => r.label),
    cols: [`${c.a} loss`, `${c.b} loss`, 'Average loss difference', 't value', 'p value', ...(twoSided ? ['p value (two-sided)'] : [])],
    data: c.rows.map((r) => [nn(r.lossA), nn(r.lossB), nn(r.diff), nn(r.t), nn(r.p), ...(twoSided ? [nn(r.pTwo)] : [])]),
    threshold: ['none', 'none', 'none', 'none', 'pvalue', ...(twoSided ? (['none'] as const) : [])],
    note,
  };
}

export function buildCvpatReport(res: CvpatResult, pls: PlsAlgorithmSettings, missing: MissingTreatment, title: string, datasetName = 'Dataset', alpha = 0.05): ReportData {
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const testNote = 'Loss = squared prediction error averaged over the endogenous indicators (original metric) and over the repetitions. t = D̄ / (s_D / √n), df = n − 1, one-sided test of H1: ';
  add(cvpatTable('cvpatIa', 'PLS-SEM vs. indicator average (IA)', res.ia, `${testNote}PLS-SEM has the smaller loss.`));
  add(cvpatTable('cvpatLm', 'PLS-SEM vs. linear model (LM)', res.lm, `${testNote}PLS-SEM has the smaller loss.`));
  if (res.models) add(cvpatTable('cvpatModels', `${res.models.a} vs. ${res.models.b}`, res.models, `${testNote}"${res.models.a}" has the smaller loss; the two-sided p value tests whether the losses differ. Both models use the same folds.`, true));
  const s = res.settings;
  add(
    settingTable([
      ['Model', res.model],
      ...(res.models ? ([['Compared with', res.models.b]] as [string, Cell][]) : []),
      ...cvSettingRows(s, pls, missing, res.n, datasetName),
      ['Significance level', alpha],
    ]),
  );
  const sig = (c: CvpatComparison) => (c.rows[0].p < alpha ? 'significantly smaller' : 'not significantly smaller');
  const log = [
    `CVPAT: ${s.folds} folds × ${s.repetitions} repetitions, ${res.n} cases.`,
    `Overall loss of PLS-SEM vs. IA: ${sig(res.ia)} (p = ${res.ia.rows[0].p.toFixed(3)}); vs. LM: ${sig(res.lm)} (p = ${res.lm.rows[0].p.toFixed(3)}).`,
    ...(res.models ? [`"${res.models.a}" vs. "${res.models.b}": overall loss difference ${res.models.rows[0].diff.toFixed(4)}, p (one-sided) = ${res.models.rows[0].p.toFixed(3)}.`] : []),
  ];
  add(logTable([...log, ...res.warnings]));
  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'PLS-SEM vs. indicator average (IA)', tableId: 'cvpatIa' },
        { label: 'PLS-SEM vs. linear model (LM)', tableId: 'cvpatLm' },
        ...(res.models ? [{ label: 'Model comparison', tableId: 'cvpatModels' }] : []),
      ],
    },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'cvpat', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: EMPTY_OVERLAY, log, warnings: res.warnings, alpha };
}

export function buildModelComparisonReport(res: ModelComparisonResult, pls: PlsAlgorithmSettings, missing: MissingTreatment, title: string, datasetName = 'Dataset'): ReportData {
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  add({
    id: 'criteria',
    title: `Model selection criteria: ${res.target}`,
    rows: res.rows.map((r) => r.model),
    cols: ['Observations', 'Predictors', 'R-square', 'R-square adjusted', 'BIC', 'BIC weight', 'AIC', 'AIC weight', 'GM', 'GM weight'],
    data: res.rows.map((r) => [r.n, r.k, nn(r.r2), nn(r.r2adj), nn(r.bic), nn(r.bicWeight), nn(r.aic), nn(r.aicWeight), nn(r.gm), nn(r.gmWeight)]),
    integerCols: [0, 1],
    corner: 'Model',
    note: 'Smaller BIC / AIC / GM is better. Weights: exp(−Δ/2) / Σ exp(−Δ/2) with Δ = criterion − smallest criterion (probability that the model is the best of the set).',
  });
  add(
    settingTable([
      ['Data file', datasetName],
      ['Target construct', res.target],
      ['Models', res.rows.map((r) => r.model).join(', ')],
      ['Missing value treatment', SETTING_LABELS.missing[missing]],
      ['Weighting scheme', SETTING_LABELS.weightingScheme[pls.weightingScheme]],
      ['Maximum number of iterations', pls.maxIterations],
      ['Stop criterion', `10^-${pls.stopCriterionExponent}`],
    ]),
  );
  const log = [`Model comparison for "${res.target}" across ${res.rows.length} models; smallest BIC: "${res.best}".`];
  add(logTable([...log, ...res.warnings]));
  const nav: NavNode[] = [
    { label: 'Final results', children: [{ label: 'Model selection criteria', tableId: 'criteria' }] },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: 'modelComparison', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: EMPTY_OVERLAY, log, warnings: res.warnings };
}
