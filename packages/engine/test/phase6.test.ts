/**
 * Phase 6 vs. the independent NumPy/statsmodels reference (tools/reference/phase6_reference.py):
 * OLS regression (+HC standard errors, bootstrapping), logistic regression (+bootstrapping),
 * PROCESS models 4, 6, 7, 1 (dichotomous moderator, HC3) and 3, GSCA (+bootstrapping) and PCA.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  buildGscaReport,
  buildLogisticReport,
  buildPathModel,
  buildPcaReport,
  buildProcessReport,
  buildRegressionReport,
  DEFAULT_LOGISTIC_SETTINGS,
  DEFAULT_PCA_SETTINGS,
  DEFAULT_PROCESS_SETTINGS,
  DEFAULT_REGRESSION_SETTINGS,
  estimateLogistic,
  estimatePathModel,
  gscaParamPlan,
  logisticParamPlan,
  prepareLogistic,
  processInterval,
  processModel,
  regressionParamPlan,
  runGsca,
  runGscaSamples,
  runLogisticSamples,
  runPca,
  runProcessSamples,
  runRegressionSamples,
  type ConstructSpec,
  type HcType,
  type ModelSpec,
  type PathModel,
  type PcaSettings,
  type ProcessSettings,
  type ScoreMetric,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference_phase6.json'), 'utf8'));
const data = loadRetail();
const TOL = 1e-6;
const rows: { key: string; ours: number; ref: number; diff: number }[] = [];

/** Absolute difference, relative above 1. */
class RelCollector extends DiffCollector {
  override add(key: string, ours: number, theirs: number) {
    super.add(key, ours, theirs);
    const r = this.rows[this.rows.length - 1];
    if (Math.abs(theirs) > 1) r.diff = r.diff / Math.abs(theirs);
  }
}

function done(c: DiffCollector, min = 5) {
  rows.push(...c.rows.map((r) => ({ ...r, key: `${expect.getState().currentTestName} | ${r.key}` })));
  expect(c.rows.length).toBeGreaterThan(min);
  expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
}

const IND: Record<string, string[]> = Object.fromEntries([...retailModel().constructs.map((c) => [c.name, c.indicators]), ['GROUP', ['group']]]);
const std = (name: string): ConstructSpec => ({ name, mode: 'A', indicators: IND[name] });
const term = (name: string, factors: string[]): ConstructSpec => ({ name, mode: 'A', indicators: [], kind: 'interaction', factors });
const vi = (pm: PathModel, name: string) => pm.vars.findIndex((v) => v.name === name);

function compareEq(c: DiffCollector, label: string, fit: { coef: number[]; se: number[]; t: number[]; p: number[]; ciLow: number[]; ciHigh: number[]; r2: number; F: number; mse: number }, r: Record<string, any>) {
  for (const k of ['coef', 'se', 't', 'p'] as const) (r[k] as number[]).forEach((v, i) => c.add(`${label} ${k}[${i}]`, fit[k][i], v));
  (r.lo as number[]).forEach((v, i) => c.add(`${label} lo[${i}]`, fit.ciLow[i], v));
  (r.hi as number[]).forEach((v, i) => c.add(`${label} hi[${i}]`, fit.ciHigh[i], v));
  c.add(`${label} R2`, fit.r2, r.r2);
  c.add(`${label} F`, fit.F, r.F);
  c.add(`${label} MSE`, fit.mse, r.mse);
}

describe('OLS regression', () => {
  const R = ref.regression;
  const pm = buildPathModel({ data, model: retailModel(), missing: 'mean' });
  const est = estimatePathModel(pm);
  const report = buildRegressionReport(pm, est, DEFAULT_REGRESSION_SETTINGS, 'Regression');

  it('coefficients, tests, R², F, VIF, f², AIC/BIC and effects match statsmodels', () => {
    const c = new RelCollector(TOL);
    for (const [y, r] of Object.entries<any>(R.eqs)) {
      const eq = est.equations.find((q) => pm.vars[q.target].name === y)!;
      compareEq(c, y, eq.fit, r);
      (r.beta as number[]).forEach((v, i) => c.add(`${y} beta[${i}]`, eq.fit.beta[i], v));
      c.add(`${y} R2adj`, eq.fit.r2adj, r.r2adj);
      c.add(`${y} pF`, eq.fit.pF, r.pF);
      c.add(`${y} SSE`, eq.fit.sse, r.sse);
      (r.vif as number[]).forEach((v, i) => c.add(`${y} VIF[${i}]`, eq.fit.vif[i], v));
      (r.cov as number[][]).forEach((row, i) => row.forEach((v, j) => c.add(`${y} cov[${i},${j}]`, eq.fit.cov[i][j], v)));
      for (const [a, v] of Object.entries<number>(r.f2)) {
        const t = report.tables.fSquare;
        c.add(`${y} f2 ${a}`, t.data[t.rows.indexOf(`${a} -> ${y}`)][0] as number, v);
      }
      const sel = report.tables.selection;
      c.add(`${y} AIC`, sel.data[sel.rows.indexOf(y)][0] as number, r.aic);
      c.add(`${y} BIC`, sel.data[sel.rows.indexOf(y)][1] as number, r.bic);
    }
    const te = report.tables.totalEffects;
    for (const [k, v] of Object.entries<number>(R.total_std)) c.add(`total std ${k}`, te.data[te.rows.indexOf(k)][0] as number, v);
    for (const [k, v] of Object.entries<number>(R.total_unstd)) c.add(`total unstd ${k}`, te.data[te.rows.indexOf(k)][1] as number, v);
    done(c, 100);
  });

  it('heteroscedasticity-consistent standard errors HC0–HC4', () => {
    const c = new RelCollector(TOL);
    for (const [h, r] of Object.entries<any>(R.hc)) {
      const e = estimatePathModel(pm, { hc: h as HcType });
      const eq = e.equations.find((q) => pm.vars[q.target].name === 'LOY')!;
      (r.se as number[]).forEach((v, i) => c.add(`${h} se[${i}]`, eq.fit.se[i], v));
      c.add(`${h} F (Wald)`, eq.fit.F, r.F);
      if (r.t) (r.t as number[]).forEach((v, i) => c.add(`${h} t[${i}]`, eq.fit.t[i], v));
      if (r.p) (r.p as number[]).forEach((v, i) => c.add(`${h} p[${i}]`, eq.fit.p[i], v));
      if (r.lo) (r.lo as number[]).forEach((v, i) => c.add(`${h} lo[${i}]`, eq.fit.ciLow[i], v));
      if (r.pF !== undefined) c.add(`${h} pF`, eq.fit.pF, r.pF);
    }
    done(c, 30);
  });

  it('bootstrap samples (same subsamples) match', () => {
    const c = new RelCollector(TOL);
    const plan = regressionParamPlan(pm);
    const P = plan.defs.length;
    const values = new Float64Array(R.B * P);
    expect(runRegressionSamples(pm, plan, R.seed, 0, R.B, values)).toBe(0);
    const col = (group: string, label: string) => plan.defs.findIndex((d) => d.group === group && d.label === label);
    (R.boot as Record<string, number>[]).forEach((row, b) => {
      for (const [k, v] of Object.entries(row)) {
        const [g, label] = k.split('|');
        const q = col({ std: 'paths', unstd: 'unstd', r2: 'r2' }[g]!, label);
        expect(q, k).toBeGreaterThanOrEqual(0);
        c.add(`b${b} ${k}`, values[b * P + q], v);
      }
    });
    done(c, 1000);
  });
});

describe('logistic regression', () => {
  const L = ref.logistic;
  const model: ModelSpec = {
    constructs: ['SAT', 'TRUST', 'LOY', 'GROUP'].map(std),
    paths: ['SAT', 'TRUST', 'LOY'].map((a) => ({ from: a, to: 'GROUP' })),
  };
  const pm = buildPathModel({ data, model, missing: 'casewise' });
  const lm = prepareLogistic(pm);
  const eqs = estimateLogistic(lm, DEFAULT_LOGISTIC_SETTINGS);
  const f = eqs[0].fit;

  it('IRLS estimates, Wald tests, odds ratios, likelihoods and pseudo R² match statsmodels Logit', () => {
    const c = new RelCollector(TOL);
    expect(f.n).toBe(L.n);
    expect(f.converged).toBe(true);
    for (const [k, ours] of [
      ['coef', f.coef],
      ['se', f.se],
      ['z', f.z],
      ['p', f.p],
      ['or', f.oddsRatio],
      ['orLow', f.orLow],
      ['orHigh', f.orHigh],
    ] as const)
      (L[k] as number[]).forEach((v, i) => c.add(`${k}[${i}]`, ours[i], v));
    for (const [k, ours] of [
      ['ll', f.ll],
      ['ll0', f.ll0],
      ['lr', f.lrChi2],
      ['lrP', f.lrP],
      ['mcfadden', f.mcFadden],
      ['coxSnell', f.coxSnell],
      ['nagelkerke', f.nagelkerke],
      ['aic', f.aic],
      ['bic', f.bic],
    ] as const)
      c.add(k, ours, L[k]);
    expect(f.table).toEqual(L.table);
    const report = buildLogisticReport(lm, eqs, DEFAULT_LOGISTIC_SETTINGS, 'Logistic regression');
    expect(Object.keys(report.tables)).toEqual(expect.arrayContaining(['coefficients', 'modelFit', 'pseudoR2', 'classification']));
    done(c, 30);
  });

  it('bootstrap coefficients (same subsamples) match', () => {
    const c = new RelCollector(TOL);
    const defs = logisticParamPlan(lm);
    const P = defs.length;
    const values = new Float64Array(L.B * P);
    expect(runLogisticSamples(lm, DEFAULT_LOGISTIC_SETTINGS, P, L.seed, 0, L.B, values)).toBe(0);
    (L.boot as number[][]).forEach((coef, b) => coef.forEach((v, i) => c.add(`b${b} coef[${i}]`, values[b * P + i], v)));
    done(c, 300);
  });
});

interface ProcessCase {
  constructs: ConstructSpec[];
  paths: [string, string][];
  metric: ScoreMetric;
  settings: Partial<ProcessSettings>;
}

const PROCESS: Record<string, ProcessCase> = {
  p4: {
    constructs: ['SERV', 'TRUST', 'SAT', 'LOY'].map(std),
    paths: [
      ['SERV', 'TRUST'],
      ['SERV', 'SAT'],
      ['SERV', 'LOY'],
      ['TRUST', 'LOY'],
      ['SAT', 'LOY'],
    ],
    metric: 'unstandardized',
    settings: { seed: 3, bootstrap: 500 },
  },
  p6: {
    constructs: ['SERV', 'TRUST', 'SAT', 'LOY'].map(std),
    paths: [
      ['SERV', 'TRUST'],
      ['SERV', 'SAT'],
      ['TRUST', 'SAT'],
      ['SERV', 'LOY'],
      ['TRUST', 'LOY'],
      ['SAT', 'LOY'],
    ],
    metric: 'unstandardized',
    settings: { seed: 4, bootstrap: 300 },
  },
  p7: {
    constructs: [...['PRICE', 'IMAGE', 'SAT', 'LOY'].map(std), term('PxI', ['PRICE', 'IMAGE'])],
    paths: [
      ['PRICE', 'SAT'],
      ['IMAGE', 'SAT'],
      ['PxI', 'SAT'],
      ['PRICE', 'LOY'],
      ['SAT', 'LOY'],
    ],
    metric: 'meanCentered',
    settings: { seed: 8, bootstrap: 400 },
  },
  p1d: {
    constructs: [...['SAT', 'GROUP', 'LOY'].map(std), term('SxG', ['SAT', 'GROUP'])],
    paths: [
      ['SAT', 'LOY'],
      ['GROUP', 'LOY'],
      ['SxG', 'LOY'],
    ],
    metric: 'unstandardized',
    settings: { hc: 'HC3', moderatorValues: 'meanSd', bootstrap: 10 },
  },
  p3: {
    constructs: [...['SAT', 'TRUST', 'IMAGE', 'LOY'].map(std), term('SxTxI', ['SAT', 'TRUST', 'IMAGE']), term('SxT', ['SAT', 'TRUST']), term('SxI', ['SAT', 'IMAGE']), term('TxI', ['TRUST', 'IMAGE'])],
    paths: ['SAT', 'TRUST', 'IMAGE', 'SxTxI', 'SxT', 'SxI', 'TxI'].map((a) => [a, 'LOY'] as [string, string]),
    metric: 'standardized',
    settings: { moderatorValues: 'meanSd', bootstrap: 10 },
  },
};

describe('PROCESS', () => {
  for (const [id, pc] of Object.entries(PROCESS)) {
    it(`${id}: regressions, interaction tests, conditional effects and bootstrap intervals match`, () => {
      const r = ref.process[id];
      const s: ProcessSettings = { ...DEFAULT_PROCESS_SETTINGS, ...pc.settings };
      const pm = buildPathModel({ data, model: { constructs: pc.constructs, paths: pc.paths.map(([from, to]) => ({ from, to })) }, missing: 'casewise', metric: pc.metric });
      expect(pm.notes).toHaveLength(0);
      const est = estimatePathModel(pm, { hc: s.hc, alpha: s.alpha });
      const info = processModel(pm, est, s);
      const c = new RelCollector(TOL);
      for (const [y, re] of Object.entries<any>(r.eqs)) compareEq(c, y, est.equations.find((q) => pm.vars[q.target].name === y)!.fit, re);
      for (const [k, v] of Object.entries<any>(r.int)) {
        const [t, y] = k.split('|');
        const it2 = info.interactionTests.find((x) => x.term === vi(pm, t) && x.target === vi(pm, y))!;
        expect(it2, k).toBeDefined();
        c.add(`int ${k} R2 change`, it2.r2change, v.r2c);
        c.add(`int ${k} F`, it2.F, v.F);
        c.add(`int ${k} p`, it2.p, v.p);
      }
      for (const [k, list] of Object.entries<any[]>(r.cond)) {
        const [x, y] = k.split('->');
        const ce = info.conditionalEffects.find((e) => e.from === vi(pm, x) && e.to === vi(pm, y))!;
        expect(ce, k).toBeDefined();
        expect(ce.rows).toHaveLength(list.length);
        // the reference orders moderators alphabetically
        const mods = [...ce.moderators].sort((a, b) => pm.vars[a].name.localeCompare(pm.vars[b].name));
        for (const row of list) {
          const match = ce.rows.find((cr) => mods.every((m, i) => Math.abs(cr.at.find((a) => a.variable === m)!.value - row.at[i]) < 1e-9));
          expect(match, `${k} at ${row.at}`).toBeDefined();
          c.add(`cond ${k} at ${row.at.map((v: number) => v.toFixed(3))} effect`, match!.effect, row.effect);
          c.add(`cond ${k} at ${row.at.map((v: number) => v.toFixed(3))} se`, match!.se, row.se);
          c.add(`cond ${k} at ${row.at.map((v: number) => v.toFixed(3))} p`, match!.p, row.p);
        }
      }
      for (const [m, vals] of Object.entries<number[]>(r.probes)) vals.forEach((v, i) => c.add(`probe ${m}[${i}]`, info.probes.get(vi(pm, m))!.values[i], v));
      // bootstrap
      const Q = info.quantities.length;
      const values = new Float64Array(s.bootstrap * Q);
      expect(runProcessSamples(pm, info, s.seed, 0, s.bootstrap, values)).toBe(0);
      const sd0 = pm.columns.map((col) => {
        const m = col.reduce((a, b) => a + b, 0) / col.length;
        return Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / (col.length - 1));
      });
      const find = (key: string) => {
        const [kind, rest] = key.split('|');
        if (kind === 'ind') return info.quantities.findIndex((q) => q.group === 'indirect' && q.label === rest);
        if (kind === 'std') return info.quantities.findIndex((q) => q.group === 'stdIndirect' && q.label === rest);
        if (kind === 'tot') return info.quantities.findIndex((q) => q.group === 'totalIndirect' && q.label === rest);
        if (kind === 'total') return info.quantities.findIndex((q) => q.group === 'total' && q.label === rest);
        if (kind === 'cind') return info.quantities.findIndex((q) => q.group === 'condIndirect' && Math.abs(q.at![0].value - Number(rest)) < 1e-6);
        if (kind === 'index') return info.quantities.findIndex((q) => q.group === 'index' && q.label.startsWith(`Index of moderated mediation (${rest})`));
        return -1;
      };
      for (const [k, v] of Object.entries<any>(r.quantities)) {
        const q = find(k);
        expect(q, k).toBeGreaterThanOrEqual(0);
        const samples = Array.from({ length: s.bootstrap }, (_, b) => values[b * Q + q]);
        const iv = processInterval(samples, info.quantities[q].value(est, sd0), s.alpha, 'percentile');
        c.add(`${k} effect`, iv.original, v.effect);
        c.add(`${k} boot mean`, iv.mean, v.mean);
        c.add(`${k} boot SE`, iv.se, v.se);
        c.add(`${k} LLCI`, iv.low, v.lo);
        c.add(`${k} ULCI`, iv.high, v.hi);
      }
      const rep = buildProcessReport(pm, est, s, values, 0, 'PROCESS');
      expect(rep.procedure).toBe('process');
      done(c, 10);
    });
  }

  it('model 7 reports no indirect effect through the moderator and model 3 probes only the focal predictor', () => {
    const pm7 = buildPathModel({ data, model: { constructs: PROCESS.p7.constructs, paths: PROCESS.p7.paths.map(([from, to]) => ({ from, to })) }, missing: 'casewise', metric: 'meanCentered' });
    const i7 = processModel(pm7, estimatePathModel(pm7), DEFAULT_PROCESS_SETTINGS);
    expect(i7.quantities.filter((q) => q.label.startsWith('IMAGE ->'))).toHaveLength(0);
    expect(i7.quantities.filter((q) => q.group === 'condIndirect')).toHaveLength(3);
    const pm3 = buildPathModel({ data, model: { constructs: PROCESS.p3.constructs, paths: PROCESS.p3.paths.map(([from, to]) => ({ from, to })) }, missing: 'casewise', metric: 'standardized' });
    const i3 = processModel(pm3, estimatePathModel(pm3), { ...DEFAULT_PROCESS_SETTINGS, moderatorValues: 'meanSd' });
    expect(i3.conditionalEffects.map((e) => pm3.vars[e.from].name)).toEqual(['SAT']);
    expect(i3.interactionTests.map((t) => pm3.vars[t.term].name)).toEqual(['SxTxI']);
  });

  it('adds the main effects and lower-order terms of a three-way interaction', () => {
    const pm = buildPathModel({
      data,
      model: { constructs: [...['SAT', 'TRUST', 'IMAGE', 'LOY'].map(std), term('SxTxI', ['SAT', 'TRUST', 'IMAGE'])], paths: [{ from: 'SxTxI', to: 'LOY' }] },
      missing: 'casewise',
      metric: 'standardized',
    });
    const loy = vi(pm, 'LOY');
    expect(pm.pred[loy].map((p) => pm.vars[p].name)).toEqual(['SAT', 'TRUST', 'IMAGE', 'SxTxI', 'SAT x TRUST', 'SAT x IMAGE', 'TRUST x IMAGE']);
    expect(pm.notes.length).toBe(6);
    // same regression as the explicit model 3
    const est = estimatePathModel(pm);
    const c = new RelCollector(TOL);
    (ref.process.p3.eqs.LOY.coef as number[]).forEach((v, i) => c.add(`coef[${i}]`, est.equations[0].fit.coef[i], v));
    done(c, 5);
  });
});

describe('GSCA', () => {
  const G = ref.gsca;
  const runs = { mixed: runGsca({ data, model: retailModel(), missing: 'mean' }), allA: runGsca({ data, model: retailModel('A'), missing: 'mean' }) };
  for (const [id, run] of Object.entries(runs)) {
    it(`${id}: ALS solution and fit indices match`, () => {
      const r = G[id];
      const e = run.est;
      const core = e.core;
      const ix = (n: string) => core.names.indexOf(n);
      const ind = run.prepared.names;
      const c = new RelCollector(1e-5);
      expect(e.converged).toBe(true);
      expect(Math.abs(e.iterations - r.iterations)).toBeLessThanOrEqual(1);
      for (const k of ['fit', 'afit', 'fitM', 'fitS', 'gfi', 'srmr'] as const) c.add(k, e[k], r[k]);
      for (const [k, v] of Object.entries<number>(r.paths)) {
        const [a, b] = k.split(' -> ');
        c.add(`path ${k}`, e.B[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.r2)) c.add(`R2 ${k}`, e.r2[ix(k)], v);
      for (const [k, v] of Object.entries<number>(r.loadings)) {
        const [i, j] = k.split(' <- ');
        c.add(`loading ${k}`, e.loadings[ix(j)][core.blocks[ix(j)].indexOf(ind.indexOf(i))], v);
      }
      for (const [k, v] of Object.entries<number>(r.weights)) {
        const [i, j] = k.split(' -> ');
        c.add(`weight ${k}`, e.weights[ix(j)][core.blocks[ix(j)].indexOf(ind.indexOf(i))], v);
      }
      const rep = buildGscaReport(run, 'GSCA');
      expect(rep.tables.modelFit.rows.length).toBeGreaterThan(3);
      done(c, 40);
    });
  }

  it('bootstrap path coefficients (same subsamples, aligned signs) match', () => {
    const run = runs.mixed;
    const plan = gscaParamPlan(run);
    const P = plan.defs.length;
    const values = new Float64Array(G.B * P);
    expect(runGscaSamples(run, plan, G.seed, 0, G.B, values)).toBe(0);
    const c = new RelCollector(1e-5);
    (G.boot as Record<string, number>[]).forEach((row, b) => {
      for (const [k, v] of Object.entries(row)) {
        const q = plan.defs.findIndex((d) => d.group === 'paths' && d.label === k);
        c.add(`b${b} ${k}`, values[b * P + q], v);
      }
    });
    done(c, 200);
  });
});

describe('PCA', () => {
  const P = ref.pca;
  const indicators = ['SERV', 'PRICE', 'IMAGE', 'TRUST', 'SAT', 'LOY'].flatMap((k) => IND[k]);
  const cases: Record<string, PcaSettings> = {
    none: { ...DEFAULT_PCA_SETTINGS, rotation: 'none' },
    varimax: { ...DEFAULT_PCA_SETTINGS, rotation: 'varimax' },
    quartimax: { ...DEFAULT_PCA_SETTINGS, rotation: 'quartimax' },
    promax: { ...DEFAULT_PCA_SETTINGS, rotation: 'promax' },
    fixed3: { ...DEFAULT_PCA_SETTINGS, extraction: 'fixed', components: 3, rotation: 'varimax' },
  };
  for (const [id, s] of Object.entries(cases)) {
    it(`${id}: eigenvalues, loadings, rotation, score coefficients, KMO and Bartlett match R conventions`, () => {
      const r = P[id];
      const run = runPca(data, indicators, 'mean', s);
      const x = run.pca;
      const c = new RelCollector(1e-6);
      expect(x.m).toBe(r.m);
      (r.eigen as number[]).forEach((v, i) => c.add(`eigen[${i}]`, x.eigenvalues[i], v));
      const mat = (name: string, ours: number[][], theirs: number[][]) => theirs.forEach((row, i) => row.forEach((v, j) => c.add(`${name}[${i},${j}]`, ours[i][j], v)));
      mat('loadings', x.loadings, r.loadings);
      (r.communalities as number[]).forEach((v, i) => c.add(`communality[${i}]`, x.communalities[i], v));
      if (r.rotated) mat('rotated', x.rotated, r.rotated);
      if (r.phi) mat('phi', x.componentCorrelations!, r.phi);
      if (r.structure) mat('structure', x.structure!, r.structure);
      mat('score coefficients', x.scoreCoefficients, r.scores);
      c.add('KMO', x.kmo, r.kmo);
      (r.msa as number[]).forEach((v, i) => c.add(`MSA[${i}]`, x.msa[i], v));
      c.add('Bartlett chi2', x.bartlett.chi2, r.bartlett[0]);
      c.add('Bartlett df', x.bartlett.df, r.bartlett[1]);
      c.add('Bartlett p', x.bartlett.p, r.bartlett[2]);
      const rep = buildPcaReport(run, 'PCA');
      expect(rep.tables.eigenvalues.rows).toHaveLength(indicators.length);
      done(c, 100);
    });
  }
});

describe('phase-6 comparison table', () => {
  it('writes the comparison CSV', () => {
    const lines = ['test | statistic,ours,reference,abs_diff', ...rows.map((r) => `"${r.key}",${r.ours},${r.ref},${r.diff}`)];
    writeFileSync(fixture('../../phase6-comparison.csv'), lines.join('\n'));
    expect(rows.length).toBeGreaterThan(3000);
  });
});
