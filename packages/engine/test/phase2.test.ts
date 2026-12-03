/**
 * Phase 2 vs. the independent NumPy reference (tools/reference/phase2_reference.py):
 * PLSc, moderation (two-stage, product indicator, orthogonalizing), quadratic effects,
 * higher-order constructs, Gaussian copulas, IPMA and bootstraps of staged / consistent models.
 */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  buildCopulaParamPlan,
  buildCopulaReport,
  buildIpmaReport,
  buildPlsReport,
  buildSampleSizeReport,
  checkModel,
  compilePlan,
  computeIpma,
  copulaTerm,
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  inverseSquareRootN,
  runBootstrapSync,
  runPlsAlgorithm,
  summarizeBootstrap,
  type ConstructSpec,
  type HocApproach,
  type InteractionMethod,
  type ModelSpec,
  type PlsEstimates,
  type PlsRun,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference_phase2.json'), 'utf8'));
const data = loadRetail();
const TOL = 2e-6;

const TRUST = ['trust_1', 'trust_2', 'trust_3', 'trust_4'];
const SAT = ['sat_1', 'sat_2', 'sat_3'];
const LOY = ['loy_1', 'loy_2', 'loy_3'];
const SERV = ['serv_1', 'serv_2', 'serv_3', 'serv_4', 'serv_5'];
const main = (): ConstructSpec[] => [
  { name: 'TRUST', mode: 'A', indicators: TRUST },
  { name: 'SAT', mode: 'A', indicators: SAT },
  { name: 'VAL', mode: 'A', indicators: ['val_1'] },
  { name: 'LOY', mode: 'A', indicators: LOY },
];
const mainPaths = [
  { from: 'TRUST', to: 'SAT' },
  { from: 'SAT', to: 'LOY' },
  { from: 'TRUST', to: 'LOY' },
  { from: 'VAL', to: 'LOY' },
];

function termModel(kind: 'interaction' | 'quadratic', method: InteractionMethod, termMetric?: 'standardized'): ModelSpec {
  const name = kind === 'interaction' ? 'SAT x TRUST' : 'SAT^2';
  return {
    constructs: [...main(), { name, mode: 'A', indicators: [], kind, factors: kind === 'interaction' ? ['SAT', 'TRUST'] : ['SAT'], method, termMetric }],
    paths: [...mainPaths, { from: name, to: 'LOY' }],
  };
}

function hocModel(approach: HocApproach, mode: 'A' | 'B'): ModelSpec {
  return {
    constructs: [
      { name: 'SERV', mode: 'A', indicators: SERV },
      { name: 'TRUST', mode: 'A', indicators: TRUST },
      { name: 'SAT', mode: 'A', indicators: SAT },
      { name: 'REL', mode, indicators: [], kind: 'hoc', factors: ['TRUST', 'SAT'], hocApproach: approach },
      { name: 'VAL', mode: 'A', indicators: ['val_1'] },
      { name: 'LOY', mode: 'A', indicators: LOY },
    ],
    paths: [
      { from: 'SERV', to: 'REL' },
      { from: 'REL', to: 'LOY' },
      { from: 'VAL', to: 'LOY' },
    ],
  };
}

const run = (model: ModelSpec, consistent = false) => runPlsAlgorithm({ data, model, settings: DEFAULT_PLS_SETTINGS, missing: 'mean', consistent });

/** Compare the common result groups of the reference `results()` output. */
function compareResults(c: DiffCollector, e: PlsEstimates, r: Record<string, Record<string, number>>, prefix = '', B = e.structural.B) {
  const core = e.core;
  const ix = (n: string) => {
    const j = core.names.indexOf(n);
    if (j < 0) throw new Error(`construct ${n} missing`);
    return j;
  };
  const ii = (n: string) => {
    const k = core.indicatorNames.indexOf(n);
    if (k < 0) throw new Error(`indicator ${n} missing`);
    return k;
  };
  const pair = (k: string, sep: string) => k.split(sep) as [string, string];
  for (const [k, v] of Object.entries(r.paths)) {
    const [a, b] = pair(k, ' -> ');
    c.add(`${prefix}path ${k}`, B[ix(a)][ix(b)], v);
  }
  // every engine path must exist in the reference
  let nPaths = 0;
  core.pred.forEach((p) => (nPaths += p.length));
  expect(nPaths).toBe(Object.keys(r.paths).length);
  for (const [k, v] of Object.entries(r.r2)) c.add(`${prefix}R2 ${k}`, e.structural.r2[ix(k)], v);
  for (const [k, v] of Object.entries(r.r2adj ?? {})) c.add(`${prefix}R2adj ${k}`, e.structural.r2adj[ix(k)], v);
  for (const [k, v] of Object.entries(r.f2 ?? {})) {
    const [a, b] = pair(k, ' -> ');
    c.add(`${prefix}f2 ${k}`, e.structural.f2[ix(a)][ix(b)], v);
  }
  for (const [k, v] of Object.entries(r.loadings)) {
    const [ind, con] = pair(k, ' <- ');
    c.add(`${prefix}loading ${k}`, e.lv.SW[ii(ind)][ix(con)], v);
  }
  for (const [k, v] of Object.entries(r.weights ?? {})) {
    const [ind, con] = pair(k, ' -> ');
    const j = ix(con);
    c.add(`${prefix}weight ${k}`, e.pls.weights[j][core.blocks[j].indexOf(ii(ind))], v);
  }
  for (const g of ['rhoA', 'rhoC', 'ave', 'alpha'] as const)
    for (const [k, v] of Object.entries(r[g] ?? {})) {
      if (e.core.blocks[ix(k)].length < 2) continue;
      c.add(`${prefix}${g} ${k}`, e.reliability[ix(k)][g], v);
    }
  for (const [k, v] of Object.entries(r.totalEffects ?? {})) {
    const [a, b] = pair(k, ' -> ');
    c.add(`${prefix}total ${k}`, e.structural.total[ix(a)][ix(b)], v);
  }
  for (const [k, v] of Object.entries(r.lvCorr ?? {})) {
    const [a, b] = pair(k, ' <-> ');
    c.add(`${prefix}LV corr ${k}`, e.lv.C[ix(a)][ix(b)], v);
  }
}

export const phase2Rows: { key: string; ours: number; ref: number; diff: number }[] = [];
function assertClean(c: DiffCollector) {
  if (process.env.PHASE2_DEBUG) console.log(expect.getState().currentTestName, c.rows.length, c.maxDiff());
  phase2Rows.push(...c.rows.map((r) => ({ ...r, key: `${expect.getState().currentTestName} | ${r.key}` })));
  expect(c.rows.length).toBeGreaterThan(5);
  expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
}

describe('Consistent PLS (PLSc) vs reference', () => {
  for (const [key, model] of [
    ['plsc_mixed', retailModel()],
    ['plsc_reflective', retailModel('A')],
  ] as const) {
    it(key, () => {
      const r = run(model, true);
      const c = new DiffCollector(TOL);
      compareResults(c, r.estimates, ref[key]);
      assertClean(c);
      // composite-based quantities are unchanged by the correction
      const plain = run(model, false);
      expect(r.estimates.pls.weights).toEqual(plain.estimates.pls.weights);
      expect(r.estimates.htmt).toEqual(plain.estimates.htmt);
      const rep = buildPlsReport(r, 'PLSc');
      expect(rep.procedure).toBe('plsc');
      expect(rep.tables.setting.data[rep.tables.setting.rows.indexOf('Consistent PLS (PLSc)')][0]).toBe('Yes');
    });
  }

  it('connect-all initial calculation changes only the weights', () => {
    const a = runPlsAlgorithm({ data, model: retailModel('A'), settings: { ...DEFAULT_PLS_SETTINGS, connectAll: true }, missing: 'mean', consistent: true });
    const b = run(retailModel('A'), true);
    expect(a.estimates.pls.converged).toBe(true);
    const d = Math.abs(a.estimates.structural.B[3][4] - b.estimates.structural.B[3][4]);
    expect(d).toBeGreaterThan(0);
    expect(d).toBeLessThan(0.05);
  });
});

describe('Moderation and quadratic effects vs reference', () => {
  it('two-stage interaction (unstandardized term)', () => {
    const r = run(termModel('interaction', 'twoStage'));
    expect(r.plan.stages.map((s) => s.label)).toEqual(['Stage 1: main effects model', 'Final model']);
    const c = new DiffCollector(TOL);
    const R = ref.mod_twostage;
    compareResults(c, r.estimates, R);
    const ix = (n: string) => r.estimates.core.names.indexOf(n);
    for (const [k, v] of Object.entries<number>(R.pathsStd)) {
      const [a, b] = k.split(' -> ');
      c.add(`std path ${k}`, r.estimates.standardizedB![ix(a)][ix(b)], v);
    }
    const k = r.estimates.core.indicatorNames.indexOf('SAT x TRUST');
    c.add('term mean', r.moments.means[k], R.termMean);
    c.add('term sd', r.moments.sds[k], R.termSd);
    assertClean(c);
    const rep = buildPlsReport(r, 'mod');
    expect(rep.slopes).toHaveLength(1);
    const s = rep.slopes![0];
    expect(s.predictor).toBe('SAT');
    expect(s.moderator).toBe('TRUST');
    expect(s.bXM).toBeCloseTo(R.paths['SAT x TRUST -> LOY'], 9);
    expect(rep.tables['stage1:pathCoefficients']).toBeTruthy();
    expect(rep.tables.effectTerms.data[0][2]).toBe('Two-stage');
  });

  it('two-stage interaction (standardized term) keeps the standardized coefficient', () => {
    const r = run(termModel('interaction', 'twoStage', 'standardized'));
    const ix = (n: string) => r.estimates.core.names.indexOf(n);
    expect(r.estimates.structural.B[ix('SAT x TRUST')][ix('LOY')]).toBeCloseTo(ref.mod_twostage.pathsStd['SAT x TRUST -> LOY'], 6);
    expect(r.estimates.standardizedB).toBeUndefined();
  });

  for (const [key, model] of [
    ['mod_pi', termModel('interaction', 'productIndicator')],
    ['mod_orth', termModel('interaction', 'orthogonalizing')],
    ['quad_twostage', termModel('quadratic', 'twoStage')],
    ['quad_pi', termModel('quadratic', 'productIndicator')],
  ] as const) {
    it(key, () => {
      const r = run(model);
      const c = new DiffCollector(TOL);
      compareResults(c, r.estimates, ref[key]);
      assertClean(c);
    });
  }
});

describe('Higher-order constructs vs reference', () => {
  const cases: [string, HocApproach, 'A' | 'B'][] = [
    ['hoc_repeatedIndicators', 'repeatedIndicators', 'A'],
    ['hoc_extendedRepeatedIndicators', 'extendedRepeatedIndicators', 'A'],
    ['hoc_embeddedTwoStage', 'embeddedTwoStage', 'A'],
    ['hoc_disjointTwoStage', 'disjointTwoStage', 'A'],
    ['hoc_formative_extendedRepeatedIndicators', 'extendedRepeatedIndicators', 'B'],
    ['hoc_formative_disjointTwoStage', 'disjointTwoStage', 'B'],
  ];
  for (const [key, approach, mode] of cases) {
    it(key, () => {
      const model = hocModel(approach, mode);
      expect(checkModel(model).filter((i) => i.level === 'error')).toEqual([]);
      const r = run(model);
      const c = new DiffCollector(TOL);
      compareResults(c, r.estimates, ref[key]);
      if (ref[key].stage1) compareResults(c, r.stages[0].estimates, ref[key].stage1, 'stage 1 ');
      assertClean(c);
      const rep = buildPlsReport(r, key);
      const rel = rep.tables.hocRelations;
      expect(rel.rows).toEqual(mode === 'A' ? ['REL -> TRUST', 'REL -> SAT'] : ['TRUST -> REL', 'SAT -> REL']);
      // the LOCs of two-stage approaches are shown on the diagram from stage 1
      expect(rep.overlay.constructs.TRUST).toBeTruthy();
      expect(rep.overlay.outer['TRUST|trust_1']).toBeTruthy();
    });
  }
});

describe('Gaussian copulas vs reference', () => {
  it('copula terms and all combinations', () => {
    const r = run(retailModel());
    const analysis = { kind: 'copula' as const, targets: ['LOY', 'SAT'] };
    const plan = buildCopulaParamPlan(r.estimates.core, analysis);
    const out = new Float64Array(plan.defs.length);
    plan.extract(r.estimates, out, 0, { scores: () => r.scores });
    const c = new DiffCollector(1e-9);
    const keys = Object.keys(ref.copula);
    expect(plan.defs.map((d) => d.label).sort()).toEqual([...keys].sort());
    plan.defs.forEach((d, q) => c.add(d.label, out[q], ref.copula[d.label]));
    assertClean(c);
  });

  it('copula term uses rank/(n+1) with the highest rank for ties', () => {
    const t = copulaTerm([3, 1, 2, 2]);
    // ranks (max for ties): 4, 1, 3, 3 -> Φ^-1(r/5)
    expect(t[0]).toBeCloseTo(0.8416212336, 8);
    expect(t[1]).toBeCloseTo(-0.8416212336, 8);
    expect(t[2]).toBeCloseTo(0.2533471031, 8);
    expect(t[3]).toBe(t[2]);
  });

  it('bootstrapped copula report', () => {
    const r = run(retailModel());
    const settings = { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: 30, seed: 5 };
    const analysis = { kind: 'copula' as const, targets: ['LOY'] };
    const raw = runBootstrapSync(r, settings, undefined, analysis);
    expect(raw.failed).toBe(0);
    const rep = buildCopulaReport(r, raw, settings, analysis, 'copula');
    const t = rep.tables['copula:LOY'];
    expect(t.rows.length).toBe(Object.keys(ref.copula).filter((k) => k.startsWith('LOY:')).length);
    expect(t.data.every((row) => typeof row[2] === 'number' && (row[2] as number) > 0)).toBe(true);
  });
});

describe('IPMA vs reference', () => {
  for (const scope of ['all', 'direct'] as const) {
    it(`scope ${scope}`, () => {
      const r = run(retailModel('A'));
      const res = computeIpma(r, { target: 'LOY', scope });
      const R = ref[`ipma_${scope}`];
      const c = new DiffCollector(TOL);
      expect(res.constructs.map((x) => x.name).sort()).toEqual(Object.keys(R.constructs).sort());
      for (const x of res.constructs) {
        c.add(`importance ${x.name}`, x.importance, R.constructs[x.name].importance);
        c.add(`performance ${x.name}`, x.performance, R.constructs[x.name].performance);
      }
      expect(res.indicators.length).toBe(Object.keys(R.indicators).length);
      for (const x of res.indicators) {
        c.add(`ind importance ${x.name}`, x.importance, R.indicators[x.name].importance);
        c.add(`ind performance ${x.name}`, x.performance, R.indicators[x.name].performance);
      }
      const core = r.estimates.core;
      for (const [k, v] of Object.entries<number>(R.performance)) c.add(`performance ${k}`, res.performance[core.names.indexOf(k)], v);
      for (const [k, v] of Object.entries<number>(R.weights)) {
        const [ind, con] = k.split(' -> ');
        const j = core.names.indexOf(con);
        c.add(`weight ${k}`, res.weights[j][core.blocks[j].indexOf(core.indicatorNames.indexOf(ind))], v);
      }
      assertClean(c);
      // rescaled scores average to the performance values
      res.scores.forEach((y, j) => expect(y.reduce((s, v) => s + v, 0) / y.length).toBeCloseTo(res.performance[j], 9));
      const rep = buildIpmaReport(r, res, 'ipma');
      expect(rep.ipma?.constructs.length).toBe(res.constructs.length);
    });
  }

  it('user scale ranges change performance but not importance ordering', () => {
    const r = run(retailModel('A'));
    const ranges: Record<string, { min: number; max: number }> = {};
    for (const n of r.estimates.core.indicatorNames) ranges[n] = { min: 1, max: 7 };
    const a = computeIpma(r, { target: 'LOY', scope: 'all', ranges });
    expect(a.ranges.every((x) => x.min === 1 && x.max === 7)).toBe(true);
    const b = computeIpma(r, { target: 'LOY', scope: 'all' });
    const order = (x: typeof a) => [...x.constructs].sort((p, q) => q.importance - p.importance).map((p) => p.name);
    expect(order(a)).toEqual(order(b));
  });

  it('leaves effect terms out of the map', () => {
    const r = run(termModel('interaction', 'twoStage'));
    const res = computeIpma(r, { target: 'LOY', scope: 'all' });
    expect(res.constructs.map((c) => c.name)).not.toContain('SAT x TRUST');
    expect(res.constructs.map((c) => c.name)).toContain('SAT');
    expect(res.indicators.every((i) => i.construct !== 'SAT x TRUST')).toBe(true);
    expect(res.warnings.some((w) => w.includes('SAT x TRUST'))).toBe(true);
  });
});

describe('Bootstrapping of staged and consistent models vs reference', () => {
  const cases: [string, () => PlsRun][] = [
    ['boot_mod', () => run(termModel('interaction', 'twoStage'))],
    ['boot_plsc', () => run(retailModel('A'), true)],
  ];
  for (const [key, make] of cases) {
    it(key, () => {
      const r = make();
      const R = ref[key];
      const settings = { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: R.B, seed: R.seed };
      const raw = runBootstrapSync(r, settings);
      expect(raw.failed).toBe(0);
      const sum = summarizeBootstrap(raw, { alpha: 0.05, testType: 'twoTailed', ciMethod: 'percentile' });
      const c = new DiffCollector(1e-5);
      let matched = 0;
      raw.defs.forEach((d, q) => {
        if (d.group !== 'paths' || !R.params[d.label]) return;
        matched++;
        c.add(`${d.label} mean`, sum.params[q].mean, R.params[d.label].mean);
        c.add(`${d.label} sd`, sum.params[q].sd, R.params[d.label].sd);
      });
      expect(matched).toBe(Object.keys(R.params).length);
      assertClean(c);
    });
  }
});

describe('Model compilation', () => {
  it('derived names keep construct names when no indicator clashes', () => {
    const plan = compilePlan(hocModel('disjointTwoStage', 'A'));
    expect(plan.hocs[0].scoreColumns).toEqual(['TRUST', 'SAT']);
    const final = plan.stages[plan.stages.length - 1].model;
    expect(final.constructs.map((c) => c.name)).toEqual(['SERV', 'REL', 'VAL', 'LOY']);
  });

  it('flags a term without a main effect of its moderator', () => {
    const m = termModel('interaction', 'twoStage');
    m.paths = m.paths.filter((p) => !(p.from === 'TRUST' && p.to === 'LOY'));
    expect(checkModel(m).some((i) => i.code === 'missing-main-effect')).toBe(true);
  });
});

describe('A priori sample size (inverse square root)', () => {
  it('matches Kock & Hadaya', () => {
    expect(inverseSquareRootN(0.2, 0.05, 0.8, 'one').zSum).toBe(2.486);
    expect(inverseSquareRootN(0.2, 0.05, 0.8, 'one').nMin).toBe(155);
    expect(inverseSquareRootN(0.1, 0.05, 0.8, 'one').nMin).toBe(619);
    expect(inverseSquareRootN(0.2, 0.05, 0.8, 'two').zSum).toBe(2.802);
    const rep = buildSampleSizeReport({ betaMin: 0.15, alpha: 0.05, power: 0.8, tails: 'one' }, 'n');
    expect(rep.tables.sampleSize.data.at(-1)?.[0]).toBe(Math.ceil((2.486 / 0.15) ** 2));
  });
});

describe('Comparison table', () => {
  it('writes the phase-2 comparison table', async () => {
    const { writeFileSync } = await import('node:fs');
    const lines = ['statistic,ours,reference,abs_diff', ...phase2Rows.map((r) => `"${r.key}",${r.ours},${r.ref},${r.diff}`)];
    writeFileSync(fixture('../../phase2-comparison.csv'), lines.join('\n'));
    expect(phase2Rows.length).toBeGreaterThan(1000);
  });
});
