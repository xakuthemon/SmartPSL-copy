/**
 * Phase 3 vs. the independent NumPy reference (tools/reference/phase3_reference.py):
 * PLSpredict (EA / DA, both repetition aggregations, casewise deletion), CVPAT (vs IA, LM and a
 * competing model) and model comparison with information criteria and Akaike weights.
 * Both implementations draw identical folds, so the comparison is exact up to rounding.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  akaikeWeights,
  buildCvpatReport,
  buildModelComparisonReport,
  buildPredictReport,
  compareModels,
  DEFAULT_PLS_SETTINGS,
  foldAssignment,
  lossTest,
  runCvpat,
  runPlsAlgorithm,
  runPlsPredict,
  type ModelSpec,
  type PredictResult,
  type PredictSettings,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference_phase3.json'), 'utf8'));
const data = loadRetail();
const TOL = 1e-9;
const PS: PredictSettings = { folds: ref.settings.folds, repetitions: ref.settings.repetitions, seed: ref.settings.seed, approach: 'earliestAntecedents', aggregation: 'predictions' };
const rows: { key: string; ours: number; ref: number; diff: number }[] = [];

function done(c: DiffCollector) {
  rows.push(...c.rows.map((r) => ({ ...r, key: `${expect.getState().currentTestName} | ${r.key}` })));
  expect(c.rows.length).toBeGreaterThan(5);
  expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
}

const without = (m: ModelSpec, from: string, to: string): ModelSpec => ({ ...m, paths: m.paths.filter((p) => !(p.from === from && p.to === to)) });

function comparePredict(res: PredictResult, r: Record<string, Record<string, number>>) {
  const c = new DiffCollector(TOL);
  for (const x of res.indicators) {
    const e = r[x.name];
    c.add(`${x.name} Q2predict`, x.q2, e.q2);
    c.add(`${x.name} PLS RMSE`, x.pls.rmse, e.pls_rmse);
    c.add(`${x.name} PLS MAE`, x.pls.mae, e.pls_mae);
    c.add(`${x.name} PLS MAPE`, x.pls.mape, e.pls_mape);
    c.add(`${x.name} LM RMSE`, x.lm.rmse, e.lm_rmse);
    c.add(`${x.name} LM MAE`, x.lm.mae, e.lm_mae);
    c.add(`${x.name} LM MAPE`, x.lm.mape, e.lm_mape);
  }
  for (const x of res.constructs) {
    const e = r[x.name];
    c.add(`${x.name} LV Q2predict`, x.q2, e.q2);
    c.add(`${x.name} LV RMSE`, x.rmse, e.rmse);
    c.add(`${x.name} LV MAE`, x.mae, e.mae);
  }
  done(c);
}

describe('Fold assignment', () => {
  it('matches the reference streams and balances the folds', () => {
    const f = foldAssignment(300, 10, ref.settings.seed, 0);
    expect(Array.from(f.slice(0, 20))).toEqual(ref.folds_rep0_first20);
    const sizes = new Array(10).fill(0);
    f.forEach((k) => sizes[k]++);
    expect(sizes.every((s) => s === 30)).toBe(true);
    const g = foldAssignment(23, 5, 3, 1);
    const s2 = new Array(5).fill(0);
    g.forEach((k) => s2[k]++);
    expect(Math.max(...s2) - Math.min(...s2)).toBeLessThanOrEqual(1);
  });
});

describe('PLSpredict vs reference', () => {
  const input = { data, settings: DEFAULT_PLS_SETTINGS, missing: 'mean' as const, model: retailModel() };
  it('earliest antecedents, averaged predictions', () => comparePredict(runPlsPredict(input, PS), ref.predict_ea));
  it('direct antecedents', () => comparePredict(runPlsPredict(input, { ...PS, approach: 'directAntecedents' }), ref.predict_da));
  it('averaged repetition metrics', () => comparePredict(runPlsPredict(input, { ...PS, aggregation: 'metrics' }), ref.predict_ea_metrics));
  it('casewise deletion', () => {
    const res = runPlsPredict({ ...input, missing: 'casewise' }, PS);
    expect(res.n).toBe(ref.predict_casewise_n);
    comparePredict(res, ref.predict_casewise);
  });
  it('report tables', () => {
    const res = runPlsPredict(input, PS);
    const rep = buildPredictReport(res, DEFAULT_PLS_SETTINGS, 'mean', 'p');
    expect(rep.tables.mvSummary.rows).toEqual(res.indicators.map((x) => x.name));
    expect(rep.tables.mvErrors.data).toHaveLength(res.n);
    expect(rep.histograms?.length).toBe(2 * res.indicators.length + res.constructs.length);
    expect(rep.procedure).toBe('predict');
  });
  it('rejects staged models and pairwise deletion', () => {
    const term: ModelSpec = {
      ...retailModel(),
      constructs: [...retailModel().constructs, { name: 'SAT x TRUST', mode: 'A', indicators: [], kind: 'interaction', factors: ['SAT', 'TRUST'] }],
      paths: [...retailModel().paths, { from: 'SAT x TRUST', to: 'LOY' }],
    };
    expect(() => runPlsPredict({ ...input, model: term }, PS)).toThrow(/interaction/);
    expect(() => runPlsPredict({ ...input, missing: 'pairwise' }, PS)).toThrow(/complete data/);
  });
});

describe('CVPAT vs reference', () => {
  it('PLS-SEM vs IA, LM and a competing model', () => {
    const res = runCvpat({ data, settings: DEFAULT_PLS_SETTINGS, missing: 'mean', model: retailModel(), label: 'A', other: without(retailModel(), 'TRUST', 'LOY'), otherLabel: 'B' }, PS);
    const c = new DiffCollector(TOL);
    const check = (prefix: string, list: typeof res.ia.rows) => {
      for (const r of list) {
        const e = ref.cvpat[`${prefix}|${r.label}`];
        for (const k of ['lossA', 'lossB', 'diff', 't', 'p', 'pTwo'] as const) c.add(`${prefix} ${r.label} ${k}`, r[k], e[k]);
      }
    };
    check('ia', res.ia.rows);
    check('lm', res.lm.rows);
    check('models', res.models!.rows);
    done(c);
    const rep = buildCvpatReport(res, DEFAULT_PLS_SETTINGS, 'mean', 'c');
    expect(Object.keys(rep.tables)).toEqual(expect.arrayContaining(['cvpatIa', 'cvpatLm', 'cvpatModels', 'setting']));
  });
  it('paired t test', () => {
    const r = lossTest('x', [1, 2, 3, 4], [1.5, 2.1, 3.7, 4.2]);
    expect(r.diff).toBeCloseTo(-0.375, 12);
    expect(r.t).toBeLessThan(0);
    expect(r.p).toBeLessThan(0.5);
    expect(r.pTwo).toBeCloseTo(2 * r.p, 12);
  });
});

describe('Model comparison vs reference', () => {
  it('information criteria and Akaike weights', () => {
    const run = (m: ModelSpec) => runPlsAlgorithm({ data, model: m, settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
    const entries = [
      { label: 'A', run: run(retailModel()) },
      { label: 'B', run: run(without(retailModel(), 'TRUST', 'LOY')) },
      { label: 'C', run: run(without(retailModel(), 'VAL', 'LOY')) },
    ];
    const res = compareModels(entries, 'LOY');
    const c = new DiffCollector(TOL);
    for (const r of res.rows) {
      const e = ref.model_comparison[r.model];
      for (const k of ['bic', 'aic', 'gm', 'r2', 'bicWeight', 'aicWeight', 'gmWeight'] as const) c.add(`${r.model} ${k}`, r[k], e[k]);
    }
    done(c);
    expect(res.best).toBe('C');
    const rep = buildModelComparisonReport(res, DEFAULT_PLS_SETTINGS, 'mean', 'm');
    expect(rep.tables.criteria.rows).toEqual(['A', 'B', 'C']);
    expect(akaikeWeights([1, 1]).every((w) => Math.abs(w - 0.5) < 1e-15)).toBe(true);
    expect(() => compareModels(entries, 'SERV')).toThrow(/exogenous/);
  });
});

describe('Comparison table', () => {
  it('writes the phase-3 comparison table', () => {
    writeFileSync(fixture('../../phase3-comparison.csv'), ['statistic,ours,reference,abs_diff', ...rows.map((r) => `"${r.key}",${r.ours},${r.ref},${r.diff}`)].join('\n'));
    expect(rows.length).toBeGreaterThan(200);
  });
});
