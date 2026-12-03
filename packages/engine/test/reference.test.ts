/**
 * Engine vs. the independent NumPy/SciPy reference implementation (tools/reference/pls_reference.py).
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  describe as describeColumn,
  drawIndices,
  modelIndicators,
  pairwiseMoments,
  runBootstrapSync,
  runPlsAlgorithm,
  summarizeBootstrap,
  type MissingTreatment,
  type PlsAlgorithmSettings,
  type WeightingScheme,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference.json'), 'utf8'));
const data = loadRetail();
const TOL = 2e-6;

const scenarios: Record<string, { scheme: WeightingScheme; missing: MissingTreatment; maxIterations?: number; reflective?: boolean }> = {
  path_mean: { scheme: 'path', missing: 'mean' },
  factor_mean: { scheme: 'factor', missing: 'mean' },
  centroid_mean: { scheme: 'centroid', missing: 'mean' },
  pca_mean: { scheme: 'pca', missing: 'mean' },
  path_casewise: { scheme: 'path', missing: 'casewise' },
  sumscores_mean: { scheme: 'path', missing: 'mean', maxIterations: 0 },
  reflective_path_mean: { scheme: 'path', missing: 'mean', reflective: true },
};

export const comparisonRows: { scenario: string; key: string; ours: number; ref: number; diff: number }[] = [];

describe('PLS-SEM algorithm vs independent reference', () => {
  for (const [name, sc] of Object.entries(scenarios)) {
    it(`scenario ${name}`, () => {
      const settings: PlsAlgorithmSettings = { ...DEFAULT_PLS_SETTINGS, weightingScheme: sc.scheme, maxIterations: sc.maxIterations ?? 3000 };
      const model = retailModel(sc.reflective ? 'A' : undefined);
      const run = runPlsAlgorithm({ data, model, settings, missing: sc.missing });
      const r = ref.scenarios[name];
      const e = run.estimates;
      const core = e.core;
      const ix = (n: string) => core.names.indexOf(n);
      const ii = (n: string) => core.indicatorNames.indexOf(n);
      const c = new DiffCollector(TOL);
      expect(run.prepared.n).toBe(r.n);
      for (const [k, v] of Object.entries<number>(r.paths)) {
        const [a, b] = k.split(' -> ');
        c.add(`path ${k}`, e.structural.B[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.r2)) c.add(`R2 ${k}`, e.structural.r2[ix(k)], v);
      for (const [k, v] of Object.entries<number>(r.r2adj)) c.add(`R2adj ${k}`, e.structural.r2adj[ix(k)], v);
      for (const [k, v] of Object.entries<number>(r.f2)) {
        const [a, b] = k.split(' -> ');
        c.add(`f2 ${k}`, e.structural.f2[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.innerVif)) {
        const [a, b] = k.split(' -> ');
        c.add(`innerVIF ${k}`, e.structural.innerVif[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.totalEffects)) {
        const [a, b] = k.split(' -> ');
        c.add(`total ${k}`, e.structural.total[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.totalIndirect)) {
        const [a, b] = k.split(' -> ');
        c.add(`indirect ${k}`, e.structural.totalIndirect[ix(a)][ix(b)], v);
      }
      const spec = new Map(e.structural.specific.map((s) => [s.path.map((p) => core.names[p]).join(' -> '), s.value]));
      expect(spec.size).toBe(Object.keys(r.specific).length);
      for (const [k, v] of Object.entries<number>(r.specific)) c.add(`specific ${k}`, spec.get(k) ?? NaN, v);
      for (const [k, v] of Object.entries<number>(r.loadings)) {
        const [ind, con] = k.split(' <- ');
        c.add(`loading ${k}`, e.pls.SW[ii(ind)][ix(con)], v);
      }
      for (const [k, v] of Object.entries<number>(r.weights)) {
        const [ind, con] = k.split(' -> ');
        const j = ix(con);
        c.add(`weight ${k}`, e.pls.weights[j][core.blocks[j].indexOf(ii(ind))], v);
      }
      for (const [k, v] of Object.entries<number>(r.crossLoadings)) {
        const [ind, con] = k.split('|');
        c.add(`cross ${k}`, e.pls.SW[ii(ind)][ix(con)], v);
      }
      for (const [k, v] of Object.entries<number>(r.outerVif)) {
        const j = core.blocks.findIndex((b) => b.includes(ii(k)));
        c.add(`outerVIF ${k}`, e.outerVif[j][core.blocks[j].indexOf(ii(k))], v);
      }
      for (const g of ['alpha', 'rhoA', 'rhoC', 'ave'] as const)
        for (const [k, v] of Object.entries<number>(r[g])) c.add(`${g} ${k}`, e.reliability[ix(k)][g], v);
      for (const [k, v] of Object.entries<number>(r.htmt)) {
        const [a, b] = k.split(' <-> ');
        c.add(`HTMT ${k}`, e.htmt[ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.htmt2)) {
        const [a, b] = k.split(' <-> ');
        c.add(`HTMT2 ${k}`, e.htmt2![ix(a)][ix(b)], v);
      }
      for (const [k, v] of Object.entries<number>(r.lvCorr)) {
        const [a, b] = k.split(' <-> ');
        c.add(`LV corr ${k}`, e.pls.C[ix(a)][ix(b)], v);
      }
      for (const k of ['bic', 'aic', 'gm'] as const)
        for (const [name2, v] of Object.entries<number>(r[k])) c.add(`${k} ${name2}`, e.selection![ix(name2)]![k], v);
      for (const m of ['saturated', 'estimated'] as const)
        for (const k of ['srmr', 'dUls', 'dG', 'chiSquare', 'nfi'] as const) {
          // chi-square scales with N; compare relative
          const ours = e.fit![m][k];
          const rv = r.fit[m][k];
          c.add(`fit ${m} ${k}`, k === 'chiSquare' ? ours / rv : ours, k === 'chiSquare' ? 1 : rv);
        }
      c.add('rms_theta', e.fit!.rmsTheta, r.rmsTheta);
      c.add('beta_min', e.minSample.betaMin, r.minSample.betaMin);
      expect(e.minSample.nMin).toBe(r.minSample.nMin);
      for (const [k, v] of Object.entries<number[]>(r.scoresHead)) v.forEach((x, i) => c.add(`score ${k}[${i}]`, run.scores[ix(k)][i], x));
      if (sc.scheme !== 'pca' && sc.maxIterations !== 0) expect(Math.abs(e.pls.iterations - r.iterations)).toBeLessThanOrEqual(1);
      comparisonRows.push(...c.rows.map((row) => ({ scenario: name, ...row })));
      expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
    });
  }

  it('writes the comparison table', () => {
    const lines = ['scenario,statistic,ours,reference,abs_diff', ...comparisonRows.map((r) => `${r.scenario},"${r.key}",${r.ours},${r.ref},${r.diff}`)];
    writeFileSync(fixture('../../reference-comparison.csv'), lines.join('\n'));
    expect(comparisonRows.length).toBeGreaterThan(500);
  });
});

describe('Descriptives and pairwise correlations vs reference', () => {
  it('indicator descriptives', () => {
    const c = new DiffCollector(1e-9);
    for (const [name, r] of Object.entries<Record<string, number>>(ref.descriptives)) {
      const k = data.names.indexOf(name);
      const d = describeColumn(name, k, data.columns[k]);
      expect(d.missing).toBe(r.missing);
      c.add(`${name} mean`, d.mean, r.mean);
      c.add(`${name} median`, d.median, r.median);
      c.add(`${name} min`, d.observedMin, r.min);
      c.add(`${name} max`, d.observedMax, r.max);
      c.add(`${name} sd`, d.sd, r.sd);
      c.add(`${name} kurt`, d.excessKurtosis, r.excessKurtosis);
      c.add(`${name} skew`, d.skewness, r.skewness);
      c.add(`${name} cvm`, d.cvmStatistic, r.cvmStatistic);
      c.add(`${name} cvm p`, d.cvmPValue, r.cvmPValue);
    }
    expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
  });

  it('pairwise deletion correlations', () => {
    const ind = modelIndicators(retailModel());
    const m = pairwiseMoments(ind.map((n) => data.columns[data.names.indexOf(n)]));
    const c = new DiffCollector(1e-12);
    for (const [k, v] of Object.entries<number>(ref.pairwiseCorrelations)) {
      const [a, b] = k.split('|');
      c.add(k, m.S[ind.indexOf(a)][ind.indexOf(b)], v);
    }
    expect(c.failures()).toHaveLength(0);
  });
});

describe('Bootstrapping vs reference (identical subsamples)', () => {
  it('draws the same indices as the reference RNG', () => {
    const idx = new Int32Array(300);
    drawIndices(ref.bootstrap.seed, 0, 300, idx);
    expect(Array.from(idx.slice(0, 10))).toEqual(ref.bootstrap.firstIndices);
  });

  it('O, M, SD, t, p, percentile CI and bias-corrected CI', () => {
    const run = runPlsAlgorithm({ data, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
    const settings = { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: ref.bootstrap.B, seed: ref.bootstrap.seed };
    const raw = runBootstrapSync(run, settings);
    const sum = summarizeBootstrap(raw, { alpha: 0.05, testType: 'twoTailed', ciMethod: 'percentile' });
    const groupMap: Record<string, string> = { specificIndirect: 'specific' };
    const c = new DiffCollector(5e-6);
    let matched = 0;
    raw.defs.forEach((d, q) => {
      const key = `${groupMap[d.group] ?? d.group}|${d.label}`;
      const r = ref.bootstrap.params[key];
      if (!r) return;
      if (r.sd < 1e-9) {
        // degenerate (single-item loading/weight == 1): SD 0, t undefined
        matched++;
        expect(sum.params[q].sd).toBeLessThan(1e-9);
        return;
      }
      matched++;
      const s = sum.params[q];
      for (const f of ['original', 'mean', 'sd', 't', 'p', 'ciLow', 'ciHigh', 'bcLow', 'bcHigh'] as const) c.add(`${key} ${f}`, s[f], r[f]);
    });
    expect(matched).toBe(Object.keys(ref.bootstrap.params).length);
    expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
  });
});

describe('Distributions vs SciPy', () => {
  it('matches SciPy to ~1e-10', async () => {
    const d = await import('../src/stats/distributions');
    const D = ref.distributions;
    for (const [x, v] of D.normCdf) expect(Math.abs(d.normalCdf(x) - v)).toBeLessThan(1e-14 + 1e-10 * v);
    for (const [q, v] of D.normPpf) expect(Math.abs(d.normalQuantile(q) - v)).toBeLessThan(1e-9);
    for (const [t, df, v] of D.tTwoTailed) expect(Math.abs(d.studentTTwoTailedP(t, df) - v)).toBeLessThan(1e-12 + 1e-9 * v);
    for (const [q, df, v] of D.tPpf) expect(Math.abs(d.studentTQuantile(q, df) - v)).toBeLessThan(1e-9);
    for (const [x, df, v] of D.chi2Cdf) expect(Math.abs(d.chiSquareCdf(x, df) - v)).toBeLessThan(1e-10);
    for (const [f, d1, d2, v] of D.fSf) expect(Math.abs(d.fSf(f, d1, d2) - v)).toBeLessThan(1e-10);
  });
});
