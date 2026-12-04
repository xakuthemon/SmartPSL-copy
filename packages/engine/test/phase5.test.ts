/**
 * Phase 5 vs. the independent NumPy reference (tools/reference/phase5_reference.py).
 * WPLS: with integer case weights every scale-free statistic equals unweighted PLS on the data with
 * each case repeated weight times; scores and n-dependent statistics are checked with weighted formulas.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  buildFimixReport,
  buildPosReport,
  createFimix,
  createPos,
  DEFAULT_FIMIX_SETTINGS,
  DEFAULT_POS_SETTINGS,
  fimixAssignment,
  fimixRepetition,
  finishFimix,
  finishPos,
  posIteration,
  posRandomStart,
  runFimixSync,
  runPosSync,
  type FimixSettings,
  type PosSettings,
  buildCtaReport,
  buildNcaReport,
  createCta,
  runCtaSamples,
  summarizeCta,
  tetradLabel,
  buildPlsReport,
  computeIpma,
  computeNca,
  createNcaTest,
  DEFAULT_NCA_SETTINGS,
  finishNcaTest,
  runNcaPermutations,
  bottleneckLevels,
  ncaPair,
  ncaScope,
  type BottleneckCell,
  type NcaSettings,
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  runBootstrapSync,
  runPlsAlgorithm,
  summarizeBootstrap,
  type MissingTreatment,
  type ModelSpec,
  type PlsRun,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference_phase5.json'), 'utf8'));
const base = loadRetail();
const weights = Float64Array.from(ref.weights as (number | null)[], (v) => (v === null ? NaN : v));
const data = { names: [...base.names, 'wt'], columns: [...base.columns, weights] };
const TOL = 2e-6;
const rows: { key: string; ours: number; ref: number; diff: number }[] = [];

function done(c: DiffCollector, min = 5) {
  rows.push(...c.rows.map((r) => ({ ...r, key: `${expect.getState().currentTestName} | ${r.key}` })));
  expect(c.rows.length).toBeGreaterThan(min);
  expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
}

const wrun = (model: ModelSpec, missing: MissingTreatment, extra: { consistent?: boolean; unstandardized?: boolean } = {}) =>
  runPlsAlgorithm({
    data,
    model,
    settings: { ...DEFAULT_PLS_SETTINGS, resultsMetric: extra.unstandardized ? 'unstandardized' : 'standardized' },
    missing,
    consistent: extra.consistent,
    weightName: 'wt',
  });

const pair = (k: string, sep: string) => k.split(sep) as [string, string];

/** Scale-free statistics of a weighted run vs the replicated-data reference. */
function compareScaleFree(c: DiffCollector, run: PlsRun, r: Record<string, any>) {
  const e = run.estimates;
  const core = e.core;
  const ix = (n: string) => core.names.indexOf(n);
  const ii = (n: string) => core.indicatorNames.indexOf(n);
  for (const g of ['paths', 'f2', 'innerVif', 'totalEffects', 'totalIndirect'] as const) {
    const m = { paths: e.structural.B, f2: e.structural.f2, innerVif: e.structural.innerVif, totalEffects: e.structural.total, totalIndirect: e.structural.totalIndirect }[g];
    for (const [k, v] of Object.entries<number>(r[g])) {
      const [a, b] = pair(k, ' -> ');
      c.add(`${g} ${k}`, m[ix(a)][ix(b)], v);
    }
  }
  for (const [k, v] of Object.entries<number>(r.r2)) c.add(`R2 ${k}`, e.structural.r2[ix(k)], v);
  const spec = new Map(e.structural.specific.map((s) => [s.path.map((p) => core.names[p]).join(' -> '), s.value]));
  for (const [k, v] of Object.entries<number>(r.specific)) c.add(`specific ${k}`, spec.get(k) ?? NaN, v);
  for (const [k, v] of Object.entries<number>(r.loadings)) {
    const [ind, con] = pair(k, ' <- ');
    c.add(`loading ${k}`, e.pls.SW[ii(ind)][ix(con)], v);
  }
  for (const [k, v] of Object.entries<number>(r.weights)) {
    const [ind, con] = pair(k, ' -> ');
    const j = ix(con);
    c.add(`weight ${k}`, e.pls.weights[j][core.blocks[j].indexOf(ii(ind))], v);
  }
  for (const [k, v] of Object.entries<number>(r.crossLoadings)) {
    const [ind, con] = pair(k, '|');
    c.add(`cross ${k}`, e.pls.SW[ii(ind)][ix(con)], v);
  }
  for (const [k, v] of Object.entries<number>(r.outerVif)) {
    const j = core.blocks.findIndex((b) => b.includes(ii(k)));
    c.add(`outerVIF ${k}`, e.outerVif[j][core.blocks[j].indexOf(ii(k))], v);
  }
  for (const g of ['alpha', 'rhoA', 'rhoC', 'ave'] as const) for (const [k, v] of Object.entries<number>(r[g])) c.add(`${g} ${k}`, e.reliability[ix(k)][g], v);
  for (const [g, m] of [
    ['htmt', e.htmt],
    ['htmt2', e.htmt2!],
    ['lvCorr', e.pls.C],
  ] as const)
    for (const [k, v] of Object.entries<number>(r[g])) {
      const [a, b] = pair(k, ' <-> ');
      c.add(`${g} ${k}`, m[ix(a)][ix(b)], v);
    }
  for (const m of ['saturated', 'estimated'] as const) for (const k of ['srmr', 'dUls', 'dG', 'nfi'] as const) c.add(`fit ${m} ${k}`, e.fit![m][k], r.fit[m][k]);
  c.add('rms_theta', e.fit!.rmsTheta, r.rmsTheta);
  c.add('beta_min', e.minSample.betaMin, r.minSample.betaMin);
}

/** Scores and n-dependent statistics vs the direct weighted computation. */
function compareDirect(c: DiffCollector, run: PlsRun, d: Record<string, any>) {
  const e = run.estimates;
  const ix = (n: string) => e.core.names.indexOf(n);
  expect(run.prepared.n).toBe(d.n);
  for (const [k, v] of Object.entries<number[]>(d.scoresHead)) v.forEach((x, i) => c.add(`score ${k}[${i}]`, run.scores[ix(k)][i], x));
  for (const [k, v] of Object.entries<number>(d.r2adj)) c.add(`R2adj ${k}`, e.structural.r2adj[ix(k)], v);
  for (const g of ['bic', 'aic', 'gm'] as const) for (const [k, v] of Object.entries<number>(d[g])) c.add(`${g} ${k}`, e.selection![ix(k)]![g], v);
  for (const m of ['saturated', 'estimated'] as const) c.add(`fit ${m} chi-square`, e.fit![m].chiSquare, d.chiSquare[m]);
}

describe('WPLS vs replicated-data reference', () => {
  const W = ref.wpls;

  it('mean replacement (weighted means), path weighting', () => {
    const run = wrun(retailModel(), 'mean');
    expect(run.prepared.missingWeightRows).toBe(2);
    expect(run.estimates.pls.iterations).toBe(W.mean.iterations);
    const c = new DiffCollector(TOL);
    compareScaleFree(c, run, W.mean.rep);
    compareDirect(c, run, W.mean.direct);
    done(c, 300);
  });

  it('casewise deletion', () => {
    const run = wrun(retailModel(), 'casewise');
    const c = new DiffCollector(TOL);
    compareScaleFree(c, run, W.casewise.rep);
    compareDirect(c, run, W.casewise.direct);
    done(c, 300);
  });

  it('unstandardized results: weights, scores, weighted means and SDs, paths and intercepts (weighted OLS)', () => {
    const run = wrun(retailModel(), 'mean', { unstandardized: true });
    const u = run.unstandardized!;
    const core = run.estimates.core;
    const ix = (n: string) => core.names.indexOf(n);
    const U = W.mean.unstandardized;
    const c = new DiffCollector(TOL);
    for (const [k, v] of Object.entries<number>(U.weights)) {
      const [ind, con] = pair(k, ' -> ');
      const j = ix(con);
      c.add(`weight ${k}`, u.weights[j][core.blocks[j].indexOf(core.indicatorNames.indexOf(ind))], v);
    }
    for (const [k, v] of Object.entries<number>(U.paths)) {
      const [a, b] = pair(k, ' -> ');
      c.add(`path ${k}`, u.B[ix(a)][ix(b)], v);
    }
    for (const [k, v] of Object.entries<number>(U.intercepts)) c.add(`intercept ${k}`, u.intercepts[ix(k)], v);
    for (const [k, v] of Object.entries<number>(U.means)) c.add(`mean ${k}`, u.means[ix(k)], v);
    for (const [k, v] of Object.entries<number>(U.sds)) c.add(`sd ${k}`, u.sds[ix(k)], v);
    for (const [k, v] of Object.entries<number[]>(U.scoresHead)) v.forEach((x, i) => c.add(`score ${k}[${i}]`, u.scores[ix(k)][i], x));
    done(c, 40);
  });

  it('consistent PLS (PLSc) with weights', () => {
    const run = wrun(retailModel('A'), 'mean', { consistent: true });
    const e = run.estimates;
    const ix = (n: string) => e.core.names.indexOf(n);
    const ii = (n: string) => e.core.indicatorNames.indexOf(n);
    const P = W.plsc.plsc;
    const c = new DiffCollector(TOL);
    for (const [k, v] of Object.entries<number>(P.paths)) {
      const [a, b] = pair(k, ' -> ');
      c.add(`path ${k}`, e.structural.B[ix(a)][ix(b)], v);
    }
    for (const [k, v] of Object.entries<number>(P.totalEffects)) {
      const [a, b] = pair(k, ' -> ');
      c.add(`total ${k}`, e.structural.total[ix(a)][ix(b)], v);
    }
    for (const [k, v] of Object.entries<number>(P.f2)) {
      const [a, b] = pair(k, ' -> ');
      c.add(`f2 ${k}`, e.structural.f2[ix(a)][ix(b)], v);
    }
    for (const [k, v] of Object.entries<number>(P.r2)) c.add(`R2 ${k}`, e.structural.r2[ix(k)], v);
    for (const [k, v] of Object.entries<number>(P.loadings)) {
      const [ind, con] = pair(k, ' <- ');
      c.add(`loading ${k}`, e.lv.SW[ii(ind)][ix(con)], v);
    }
    for (const g of ['rhoA', 'rhoC', 'ave'] as const) for (const [k, v] of Object.entries<number>(P[g])) c.add(`${g} ${k}`, e.reliability[ix(k)][g], v);
    for (const [k, v] of Object.entries<number>(P.lvCorr)) {
      const [a, b] = pair(k, ' <-> ');
      c.add(`LV corr ${k}`, e.lv.C[ix(a)][ix(b)], v);
    }
    done(c, 40);
  });

  it('IPMA with weights (weighted performance, importance)', () => {
    const run = wrun(retailModel('A'), 'mean');
    const res = computeIpma(run, { target: 'LOY', scope: 'all' });
    const R = W.ipma;
    const c = new DiffCollector(TOL);
    expect(res.constructs.map((x) => x.name).sort()).toEqual(Object.keys(R.constructs).sort());
    for (const x of res.constructs) {
      c.add(`importance ${x.name}`, x.importance, R.constructs[x.name].importance);
      c.add(`performance ${x.name}`, x.performance, R.constructs[x.name].performance);
    }
    for (const x of res.indicators) {
      c.add(`ind importance ${x.name}`, x.importance, R.indicators[x.name].importance);
      c.add(`ind performance ${x.name}`, x.performance, R.indicators[x.name].performance);
    }
    done(c, 20);
  });

  it('bootstrap with weights (weights follow the resampled cases)', () => {
    const run = wrun(retailModel(), 'mean');
    const raw = runBootstrapSync(run, { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: W.bootstrap.B, seed: W.bootstrap.seed });
    const sum = summarizeBootstrap(raw, { alpha: 0.05, testType: 'twoTailed', ciMethod: 'percentile' });
    const c = new DiffCollector(5e-6);
    let matched = 0;
    raw.defs.forEach((d, q) => {
      const r = W.bootstrap.params[`${d.group === 'specificIndirect' ? 'specific' : d.group}|${d.label}`];
      if (!r) return;
      matched++;
      if (!(r.sd > 1e-9)) return expect(sum.params[q].sd).toBeLessThan(1e-9);
      for (const f of ['original', 'mean', 'sd', 't', 'p', 'ciLow', 'ciHigh'] as const) c.add(`${d.group}|${d.label} ${f}`, sum.params[q][f], r[f]);
    });
    expect(matched).toBe(Object.keys(W.bootstrap.params).length);
    done(c, 300);
  });

  it('unit weights reproduce the unweighted analysis exactly; checks and report', () => {
    const ones = { names: [...base.names, 'one'], columns: [...base.columns, new Float64Array(base.n).fill(2.5)] };
    const a = runPlsAlgorithm({ data: ones, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean', weightName: 'one' });
    const b = runPlsAlgorithm({ data: base, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
    expect(a.estimates.structural.B).toEqual(b.estimates.structural.B);
    expect(a.estimates.pls.weights).toEqual(b.estimates.pls.weights);
    const neg = { names: [...base.names, 'neg'], columns: [...base.columns, Float64Array.from({ length: base.n }, (_, i) => (i === 3 ? -1 : 1))] };
    expect(() => runPlsAlgorithm({ data: neg, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean', weightName: 'neg' })).toThrow(/negative/);
    expect(() => runPlsAlgorithm({ data, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'pairwise', weightName: 'wt' })).toThrow(/WPLS/);
    expect(() => runPlsAlgorithm({ data, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean', weightName: 'serv_1' })).toThrow(/indicator/);
    const rep = buildPlsReport(wrun(retailModel(), 'mean'), 'WPLS');
    const s = rep.tables.setting;
    expect(s.data[s.rows.indexOf('Weighting vector')][0]).toBe('wt');
    expect(rep.log.join('\n')).toMatch(/Weighted PLS \(WPLS\)/);
  });
});

describe('NCA vs reference', () => {
  const run = runPlsAlgorithm({ data: base, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
  const cases: [string, NcaSettings][] = [
    ['unstd_all', { ...DEFAULT_NCA_SETTINGS, target: 'LOY', conditions: 'all', scores: 'unstandardized', permutations: 200, seed: 3 }],
    ['rescaled_direct', { ...DEFAULT_NCA_SETTINGS, target: 'LOY', conditions: 'direct', scores: 'rescaled', steps: 5, bottleneckX: 'actual', bottleneckY: 'actual', permutations: 0 }],
    ['percentile', { ...DEFAULT_NCA_SETTINGS, target: 'SAT', conditions: 'all', scores: 'unstandardized', bottleneckX: 'percentile', bottleneckY: 'percentile', permutations: 0 }],
  ];
  const results: Record<string, ReturnType<typeof computeNca>> = {};
  const cells = (c: DiffCollector, key: string, ours: BottleneckCell[], ref: (number | string)[]) => {
    expect(ours.length).toBe(ref.length);
    ours.forEach((v, i) => {
      if (typeof ref[i] === 'string') expect(v, `${key}[${i}]`).toBe(ref[i]);
      else c.add(`${key}[${i}]`, typeof v === 'number' ? v : NaN, ref[i] as number);
    });
  };

  for (const [name, st] of cases)
    it(`${name}: scope, CE-FDH, CR-FDH, accuracy, fit, bottlenecks${st.permutations ? ', permutation p values' : ''}`, () => {
      let res = computeNca(run, st);
      if (st.permutations) {
        const ctx = createNcaTest(res);
        runNcaPermutations(ctx, st.seed, 0, 120);
        runNcaPermutations(ctx, st.seed, 120, st.permutations);
        res = finishNcaTest(res, ctx);
      }
      results[name] = res;
      const R = ref.nca[name];
      const c = new DiffCollector(1e-9);
      expect(res.conditions.map((x) => x.name)).toEqual(Object.keys(R.conditions));
      R.yHead.forEach((v: number, i: number) => c.add(`y[${i}]`, res.y[i], v));
      R.levels.forEach(([label, value]: [number, number], i: number) => {
        c.add(`level label ${i}`, res.levels[i].label, label);
        c.add(`level value ${i}`, res.levels[i].value, value);
      });
      for (const x of res.conditions) {
        const r = R.conditions[x.name];
        r.xHead.forEach((v: number, i: number) => c.add(`${x.name} x[${i}]`, x.x[i], v));
        c.add(`${x.name} scope`, x.scope.area, r.scope);
        for (const k of ['xLow', 'xHigh', 'yLow', 'yHigh'] as const) c.add(`${x.name} ${k}`, x.scope[k], r[k]);
        expect(x.peers.x.length).toBe(r.peers);
        c.add(`${x.name} CE zone`, x.ce.zone, r.ceZone);
        c.add(`${x.name} CE d`, x.ce.effect, r.ceEffect);
        c.add(`${x.name} CR zone`, x.cr.zone, r.cr.zone);
        c.add(`${x.name} CR d`, x.cr.effect, r.cr.effect);
        c.add(`${x.name} CR slope`, x.cr.slope, r.cr.slope);
        c.add(`${x.name} CR intercept`, x.cr.intercept, r.cr.intercept);
        c.add(`${x.name} CR accuracy`, x.cr.accuracy, r.cr.accuracy);
        c.add(`${x.name} CR fit`, x.cr.fit, r.fit);
        expect(x.cr.above).toBe(r.cr.above);
        expect(x.ce.accuracy).toBe(100);
        cells(c, `${x.name} bottleneck CE`, x.bottleneckCe, r.bottleneckCe);
        cells(c, `${x.name} bottleneck CR`, x.bottleneckCr, r.bottleneckCr);
        if (st.permutations) {
          c.add(`${x.name} p CE`, x.ce.p, r.pCe);
          c.add(`${x.name} p CR`, x.cr.p, r.pCr);
        } else expect(Number.isNaN(x.ce.p)).toBe(true);
      }
      done(c, 60);
    });

  it('effect sizes do not depend on the score metric; report', () => {
    const a = results.unstd_all.conditions.filter((x) => ['TRUST', 'SAT', 'VAL'].includes(x.name));
    const b = results.rescaled_direct.conditions;
    a.forEach((x, k) => {
      expect(x.ce.effect).toBeCloseTo(b[k].ce.effect, 10);
      expect(x.cr.effect).toBeCloseTo(b[k].cr.effect, 10);
      expect(x.cr.accuracy).toBe(b[k].cr.accuracy);
    });
    const rep = buildNcaReport(run, results.unstd_all, 'NCA');
    expect(rep.procedure).toBe('nca');
    expect(rep.tables.ncaEffectSizes.cols).toEqual(['CE-FDH d', 'CE-FDH p value', 'CR-FDH d', 'CR-FDH p value']);
    expect(rep.tables.bottleneckCeFdh.rows).toEqual(['0', '10', '20', '30', '40', '50', '60', '70', '80', '90', '100']);
    expect(rep.tables.bottleneckCeFdh.data[0].every((v) => v === 'NN')).toBe(true);
    expect(rep.nca?.plots).toHaveLength(6);
    expect(() => computeNca(run, { ...DEFAULT_NCA_SETTINGS, target: 'SERV' })).toThrow(/predecessors/);
  });
});

describe('CTA-PLS vs reference', () => {
  const R = ref.cta;
  const mixModel: ModelSpec = {
    constructs: [
      { name: 'MIX', mode: 'A', indicators: ['serv_1', 'serv_2', 'serv_3', 'serv_4', 'serv_5', 'img_1', 'img_2'] },
      { name: 'LOY', mode: 'A', indicators: ['loy_1', 'loy_2', 'loy_3'] },
    ],
    paths: [{ from: 'MIX', to: 'LOY' }],
  };
  for (const [name, model] of [
    ['retail', retailModel()],
    ['mix', mixModel],
  ] as const)
    it(`${name}: non-redundant tetrads, O, M, SD, t, p, Bonferroni-adjusted percentile and BC intervals`, () => {
      const run = runPlsAlgorithm({ data: base, model, settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
      const ctx = createCta(run);
      const values = new Float64Array(R.B * ctx.tetrads.length);
      runCtaSamples(ctx, R.seed, 0, 25, values);
      runCtaSamples(ctx, R.seed, 25, R.B, values);
      const bc = summarizeCta(ctx, values, R.B, { subsamples: R.B, seed: R.seed, alpha: R.alpha, ciMethod: 'bc' });
      const pc = summarizeCta(ctx, values, R.B, { subsamples: R.B, seed: R.seed, alpha: R.alpha, ciMethod: 'percentile' });
      const c = new DiffCollector(1e-10);
      expect(bc.constructs.map((x) => x.construct)).toEqual(Object.keys(R[name]));
      let q = 0;
      for (const [con, r] of Object.entries<any>(R[name])) {
        const cr = bc.constructs.find((x) => x.construct === con)!;
        c.add(`${con} adjusted alpha`, cr.alphaAdjusted, r.alphaAdjusted);
        expect(cr.tetrads).toBe(r.tetrads.length);
        for (const t of r.tetrads) {
          const a = bc.tetrads[q];
          const b = pc.tetrads[q++];
          expect(tetradLabel(a)).toBe(t.label);
          for (const f of ['original', 'mean', 'sd', 't', 'p', 'bias'] as const) c.add(`${t.label} ${f}`, a.summary[f], t[f]);
          c.add(`${t.label} BC low`, a.low, t.bcLow);
          c.add(`${t.label} BC high`, a.high, t.bcHigh);
          c.add(`${t.label} pct low`, b.low, t.pctLow);
          c.add(`${t.label} pct high`, b.high, t.pctHigh);
          expect(a.nonZero).toBe(t.bcLow > 0 || t.bcHigh < 0);
        }
      }
      done(c, 20);
      if (name === 'mix') {
        expect(bc.constructs[0].nonZero).toBe(1);
        const rep = buildCtaReport(run, bc, 'CTA');
        expect(rep.tables.ctaSummary.data[0][5]).toBe('Reflective rejected');
        expect(rep.log.join(' ')).toMatch(/"LOY" \(3 indicators\) is not tested/);
      }
    });
});

describe('FIMIX-PLS vs reference', () => {
  const run = runPlsAlgorithm({ data: base, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
  const core = run.estimates.core;
  const cases: [string, Partial<FimixSettings>][] = [
    ['k1', { segments: 1 }],
    ['k2', { segments: 2 }],
    ['k3', { segments: 3 }],
    ['std', { segments: 2, repetitions: 4, seed: 9, maxIterations: 300, stopExponent: 8, scores: 'standardized', intercepts: false }],
  ];
  for (const [name, st] of cases)
    it(`${name}: repetitions, best LnL, fit indices, segment-specific parameters, membership probabilities`, () => {
      const r = ref.fimix[name];
      const settings = { ...DEFAULT_FIMIX_SETTINGS, ...st };
      const ctx = createFimix(run, settings);
      for (let i = 0; i < (settings.segments === 1 ? 1 : settings.repetitions); i++) fimixRepetition(ctx, i);
      const fx = finishFimix(ctx);
      const c = new DiffCollector(1e-6);
      expect(fx.repetitions).toHaveLength(r.repetitions.length);
      fx.repetitions.forEach((x, i) => {
        c.add(`repetition ${i + 1} LnL`, x.lnL, r.repetitions[i].lnL);
        // the |ΔLnL| < 10^-X stop can be met one iteration apart in two implementations
        expect(Math.abs(x.iterations - r.repetitions[i].iterations)).toBeLessThanOrEqual(1);
        expect(x.converged).toBe(r.repetitions[i].converged);
      });
      expect(fx.best.repetition).toBe(r.best);
      expect(fx.best.iterations).toBe(r.iterations);
      for (const [k, v] of Object.entries<number>(r.fit)) c.add(`fit ${k}`, (fx.fit as any)[k], v);
      if (settings.segments === 1) expect(Number.isNaN(fx.fit.en)).toBe(true);
      c.add('LnL (one segment)', fx.single.lnL, r.singleLnL);
      fx.best.segments.forEach((g, k) => {
        const rg = r.segments[k];
        c.add(`segment ${k + 1} rho`, g.rho, rg.rho);
        fx.data.endogenous.forEach((m, e) => {
          const y = core.names[m];
          c.add(`segment ${k + 1} ${y} intercept`, g.intercept[e], rg.intercept[e]);
          c.add(`segment ${k + 1} ${y} residual variance`, g.psi[e], rg.psi[e]);
          c.add(`segment ${k + 1} ${y} R2`, g.r2[e], rg.r2[e]);
          fx.data.pred[e].forEach((p, q) => c.add(`segment ${k + 1} ${core.names[p]} -> ${y}`, g.coef[e][q], rg.coef[e][q]));
        });
      });
      let pmax = 0;
      fx.best.P.forEach((row, i) => row.forEach((v, k) => (pmax = Math.max(pmax, Math.abs(v - r.P[i][k])))));
      c.add('membership probabilities (max |diff|)', pmax, 0);
      expect(Array.from(fimixAssignment(fx.best.P))).toEqual(r.assign);
      done(c, 8);
    });

  it('report: fit indices, segment sizes, probabilities, repetitions; checks', () => {
    const fx = runFimixSync(run, { ...DEFAULT_FIMIX_SETTINGS, segments: 2 });
    const rep = buildFimixReport(run, fx, 'FIMIX');
    expect(rep.procedure).toBe('fimix');
    expect(rep.tables.fimixFit.rows).toHaveLength(11);
    expect(rep.tables.fimixPaths.cols).toEqual(['Original', 'Segment 1', 'Segment 2']);
    expect(rep.tables.fimixPaths.rows).toHaveLength(10);
    const sizes = rep.tables.fimixSegmentSizes.data;
    expect((sizes[0][1] as number) + (sizes[1][1] as number)).toBe(300);
    expect(sizes[0][1]).toBe(ref.fimix.k2.assign.filter((a: number) => a === 0).length);
    expect(rep.tables.fimixProbabilities.rows).toHaveLength(300);
    expect(rep.tables.fimixRepetitions.data.filter((r) => r[3] === 'Yes')).toHaveLength(1);
    // the full-sample regressions on the unstandardized scores are the unstandardized PLS path coefficients
    const un = run.unstandardized ?? null;
    if (un) expect(rep.tables.fimixPaths.data[0][0]).toBeCloseTo(un.B[core.names.indexOf('SERV')][core.names.indexOf('TRUST')], 10);
    expect(() => createFimix(run, { ...DEFAULT_FIMIX_SETTINGS, segments: 0 })).toThrow(/segments/);
  });
});

describe('PLS-POS vs reference', () => {
  const run = runPlsAlgorithm({ data: base, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
  const core = run.estimates.core;
  const N = run.prepared.n;
  const cases: [string, Partial<PosSettings>, () => Int32Array][] = [
    ['random', { segments: 2 }, () => posRandomStart(N, 2, 1)],
    ['target', { segments: 3, criterion: 'target', target: 'LOY', weighted: false, searchDepth: 30, maxIterations: 5, seed: 4 }, () => posRandomStart(N, 3, 4)],
    ['fimix', { segments: 2, start: 'fimix' }, () => fimixAssignment(runFimixSync(run, DEFAULT_FIMIX_SETTINGS).best.P)],
  ];
  for (const [name, st, initial] of cases)
    it(`${name}: hill-climbing path, objective, final partition, segment-specific PLS-SEM results`, () => {
      const r = ref.pos[name];
      const settings = { ...DEFAULT_POS_SETTINGS, ...st };
      const ctx = createPos(run, settings, initial());
      while (!ctx.converged && ctx.iterations < settings.maxIterations) posIteration(ctx);
      const pos = finishPos(ctx);
      const c = new DiffCollector(1e-8);
      expect(pos.minSize).toBe(r.minSize);
      c.add('initial objective', pos.initialObjective, r.initialObjective);
      c.add('final objective', pos.objective, r.objective);
      expect(pos.iterations).toBe(r.iterations);
      expect(pos.moves).toBe(r.moves);
      expect(pos.converged).toBe(r.converged);
      expect(pos.history.map((h) => h.moves)).toEqual(r.history.map((h: any) => h.moves));
      pos.history.forEach((h, t) => c.add(`objective after iteration ${t + 1}`, h.objective, r.history[t].objective));
      expect(Array.from(pos.assign)).toEqual(r.assign);
      pos.segments.forEach((g, k) => {
        const rg = r.segments[k];
        expect(g.n).toBe(rg.n);
        for (const [y, v] of Object.entries<number>(rg.r2)) c.add(`segment ${k + 1} R2 ${y}`, g.r2[core.names.indexOf(y)], v);
        for (const [key, v] of Object.entries<number>(rg.paths)) {
          const [a, b] = pair(key, ' -> ');
          c.add(`segment ${k + 1} ${key}`, g.B[core.names.indexOf(a)][core.names.indexOf(b)], v);
        }
        for (const [key, v] of Object.entries<number>(rg.loadings)) {
          const [ind, con] = pair(key, ' <- ');
          c.add(`segment ${k + 1} loading ${key}`, g.SW[core.indicatorNames.indexOf(ind)][core.names.indexOf(con)], v);
        }
      });
      done(c, 30);
      if (name === 'fimix') expect(pos.warnings.join(' ')).toMatch(/initial segment 2 has 47 cases, fewer than the minimum segment size \(50\)/);
    });

  it('report and checks', () => {
    const pos = runPosSync(run, DEFAULT_POS_SETTINGS, posRandomStart(N, 2, 1));
    const rep = buildPosReport(run, pos, 'POS');
    expect(rep.procedure).toBe('pos');
    expect(rep.tables.posSegmentSizes.data.map((d) => d[0])).toEqual(ref.pos.random.segments.map((g: any) => g.n));
    expect(rep.tables.posObjective.data[1][0]).toBeCloseTo(ref.pos.random.objective, 8);
    expect(rep.tables.posAssignment.rows).toHaveLength(300);
    expect(rep.tables.posHistory.rows).toHaveLength(ref.pos.random.iterations);
    expect(rep.tables.posLoadings.rows[0]).toBe('serv_1 <- SERV');
    expect(() => createPos(run, { ...DEFAULT_POS_SETTINGS, segments: 7 }, posRandomStart(N, 7, 1))).toThrow(/7 segments of at least 50 cases/);
    expect(() => createPos(run, { ...DEFAULT_POS_SETTINGS, criterion: 'target', target: 'SERV' }, posRandomStart(N, 2, 1))).toThrow(/endogenous target/);
    const one = new Int32Array(N);
    one[0] = 1;
    expect(() => createPos(run, DEFAULT_POS_SETTINGS, one)).toThrow(/at least 3 cases/);
  });
});

describe('NCA vs the R package NCA (optional: run tools/reference/nca_check.R first)', () => {
  const rFile = fixture('nca_r_results.csv');
  if (!existsSync(rFile)) {
    it.skip('nca_r_results.csv not found — run `Rscript tools/reference/nca_check.R` to enable', () => {});
    return;
  }
  it('effect sizes, ceiling zones, accuracy, fit, CR-FDH line and bottleneck tables', () => {
    const csv = (f: string) => readFileSync(fixture(f), 'utf8').trim().split(/\r?\n/).map((l) => l.split(',').map((v) => v.replace(/^"|"$/g, '')));
    const [head, ...lines] = csv('nca_scores.csv');
    const col = (name: string) => Float64Array.from(lines, (l) => Number(l[head.indexOf(name)]));
    const y = col('LOY');
    const st = { ...DEFAULT_NCA_SETTINGS, target: 'LOY' };
    const levels = bottleneckLevels(y, ncaScope(y, y), 10, 'percentRange');
    const conds = Object.fromEntries(head.slice(1).map((n) => [n, ncaPair(n, col(n), y, levels, st)]));
    const c = new DiffCollector(0.0005);
    const pct = new DiffCollector(0.05);
    for (const [cond, stat, value] of csv('nca_r_results.csv').slice(1)) {
      const v = Number(value);
      if (value === 'NA' || !Number.isFinite(v)) continue;
      const x = conds[cond];
      const ceil = stat.startsWith('ce_fdh') ? x.ce : x.cr;
      const f = stat.replace(/^c[er]_fdh_/, '');
      const ours = stat === 'scope' ? x.scope.area : (ceil as any)[{ zone: 'zone', effect: 'effect', above: 'above', accuracy: 'accuracy', fit: 'fit', slope: 'slope', intercept: 'intercept' }[f]!];
      (f === 'accuracy' || f === 'fit' ? pct : c).add(`${cond} ${stat}`, ours, v);
    }
    for (const ce of ['ce_fdh', 'cr_fdh'] as const) {
      const [h, ...rows] = csv(`nca_r_bottleneck_${ce}.csv`);
      rows.forEach((r, i) =>
        h.slice(1).forEach((name, k) => {
          const ours = conds[name][ce === 'ce_fdh' ? 'bottleneckCe' : 'bottleneckCr'][i];
          const theirs = r[k + 1];
          if (theirs === 'NN' || theirs === 'NA') expect(ours, `${ce} ${name} row ${i}`).toBe(theirs);
          else c.add(`${ce} bottleneck ${name}[${i}]`, typeof ours === 'number' ? ours : NaN, Number(theirs));
        }),
      );
    }
    done(c, 20);
    expect(pct.failures()).toHaveLength(0);
  });
});

describe('phase-5 comparison table', () => {
  it('writes the comparison CSV', () => {
    const lines = ['test | statistic,ours,reference,abs_diff', ...rows.map((r) => `"${r.key}",${r.ours},${r.ref},${r.diff}`)];
    writeFileSync(fixture('../../phase5-comparison.csv'), lines.join('\n'));
    expect(rows.length).toBeGreaterThan(1000);
  });
});
