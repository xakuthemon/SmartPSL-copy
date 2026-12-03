import { describe, expect, it } from 'vitest';
import {
  Xoshiro256,
  Xoshiro256Reference,
  checkModel,
  completeMoments,
  createBootstrapContext,
  createBootstrapJob,
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  matrixToList,
  parseDelimitedText,
  runPlsAlgorithm,
  runSubsamples,
  buildPlsReport,
  buildBootstrapReport,
  runBootstrapSync,
  summarizeParameter,
  totalEffects,
} from '../src';
import { loadRetail, retailModel } from './helpers';

describe('xoshiro256**', () => {
  it('fast 32-bit implementation equals the BigInt reference', () => {
    for (const seed of [0n, 1n, 42n, 123456789012345n, (1n << 63n) + 7n]) {
      const a = new Xoshiro256(seed);
      const b = new Xoshiro256Reference(seed);
      for (let i = 0; i < 2000; i++) expect(a.nextBigInt()).toBe(b.next());
    }
  });
  it('doubles are in [0,1) with mean ~0.5', () => {
    const r = new Xoshiro256(9);
    let s = 0;
    for (let i = 0; i < 100000; i++) {
      const u = r.nextDouble();
      expect(u >= 0 && u < 1).toBe(true);
      s += u;
    }
    expect(Math.abs(s / 100000 - 0.5)).toBeLessThan(0.005);
  });
});

describe('data import', () => {
  it('detects semicolons, decimal commas and missing markers', () => {
    const d = parseDelimitedText('a;b;c\n1,5;2;-99\n2,5;;3\n"3,0";4;5\n', { delimiter: 'auto', decimalSeparator: ',', missingMarker: '-99', hasHeader: true });
    expect(d.delimiter).toBe(';');
    expect(d.names).toEqual(['a', 'b', 'c']);
    expect(Array.from(d.columns[0])).toEqual([1.5, 2.5, 3]);
    expect(Number.isNaN(d.columns[1][1])).toBe(true);
    expect(Number.isNaN(d.columns[2][0])).toBe(true);
    expect(d.missing).toEqual([0, 1, 1]);
  });
  it('tab separated without header, duplicate names deduped', () => {
    const d = parseDelimitedText('1\t2\n3\t4\n', { delimiter: 'auto', decimalSeparator: '.', missingMarker: '', hasHeader: false });
    expect(d.names).toEqual(['Var1', 'Var2']);
    expect(d.n).toBe(2);
    const e = parseDelimitedText('x,x\n1,2\n', { delimiter: ',', decimalSeparator: '.', missingMarker: '', hasHeader: true });
    expect(e.names).toEqual(['x', 'x_2']);
  });
});

describe('model check', () => {
  it('reports constructs without indicators, unconnected constructs and cycles', () => {
    const issues = checkModel({
      constructs: [
        { name: 'A', mode: 'A', indicators: ['a1'] },
        { name: 'B', mode: 'A', indicators: [] },
        { name: 'C', mode: 'B', indicators: ['c1', 'c2'] },
        { name: 'D', mode: 'A', indicators: ['d1'] },
      ],
      paths: [
        { from: 'A', to: 'B' },
        { from: 'B', to: 'C' },
        { from: 'C', to: 'A' },
      ],
    }, { datasetColumns: ['a1', 'c1', 'c2', 'd1'] });
    const codes = issues.map((i) => i.code);
    expect(codes).toContain('no-indicators');
    expect(codes).toContain('unconnected');
    expect(codes).toContain('cycle');
  });
  it('accepts the example model', () => {
    const data = loadRetail();
    const issues = checkModel(retailModel(), { datasetColumns: data.names });
    expect(issues.filter((i) => i.level === 'error')).toHaveLength(0);
  });
});

describe('effects', () => {
  it('total effects equal (I - B)^-1 - I for a chain', () => {
    const B = [
      [0, 0.5, 0.2],
      [0, 0, 0.4],
      [0, 0, 0],
    ];
    const { total, totalIndirect } = totalEffects(B);
    expect(total[0][2]).toBeCloseTo(0.2 + 0.5 * 0.4, 12);
    expect(totalIndirect[0][2]).toBeCloseTo(0.2, 12);
  });
});

describe('report tables', () => {
  const data = loadRetail();
  const run = runPlsAlgorithm({ data, model: retailModel(), settings: { ...DEFAULT_PLS_SETTINGS, resultsMetric: 'unstandardized' }, missing: 'mean' });
  it('builds all PLS tables with SmartPLS-style labels', () => {
    const rep = buildPlsReport(run, 'test');
    const ids = Object.keys(rep.tables);
    for (const id of ['pathCoefficients', 'totalIndirectEffects', 'specificIndirectEffects', 'totalEffects', 'outerLoadings', 'outerWeights', 'rSquare', 'fSquare', 'constructReliability', 'htmt', 'htmt2', 'fornellLarcker', 'crossLoadings', 'outerVif', 'innerVif', 'modelFit', 'rmsTheta', 'modelSelection', 'minimumSampleSize', 'setting', 'stopCriterionChanges', 'pathCoefficientsUnstd', 'interceptsUnstd'])
      expect(ids).toContain(id);
    const list = matrixToList(rep.tables.pathCoefficients);
    expect(list.rows).toContain('SERV -> TRUST');
    expect(matrixToList(rep.tables.outerLoadings).rows).toContain('trust_1 <- TRUST');
    expect(matrixToList(rep.tables.htmt).rows).toContain('SAT <-> TRUST');
    expect(rep.tables.constructReliability.rows).toEqual(['TRUST', 'SAT', 'VAL', 'LOY']);
  });
  it('unstandardized slopes reproduce standardized betas after rescaling', () => {
    const u = run.unstandardized!;
    const core = run.estimates.core;
    const i = core.names.indexOf('SERV');
    const j = core.names.indexOf('TRUST');
    expect(u.B[i][j] * (u.sds[i] / u.sds[j])).toBeCloseTo(run.estimates.structural.B[i][j], 12);
  });
});

describe('bootstrap machinery', () => {
  const data = loadRetail();
  const run = runPlsAlgorithm({ data, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
  it('chunked execution equals one pass (worker independence)', () => {
    const job = createBootstrapJob(run, { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: 12 }, 99);
    const ctx = createBootstrapContext(job);
    const all = runSubsamples(ctx, 0, 12, null);
    const a = runSubsamples(ctx, 0, 5, null);
    const b = runSubsamples(ctx, 5, 7, null);
    const joined = new Float64Array([...a.values, ...b.values]);
    expect(Array.from(joined)).toEqual(Array.from(all.values));
    expect(Array.from(new Float64Array([...a.fit!, ...b.fit!]))).toEqual(Array.from(all.fit!));
  });
  it('Bollen–Stine data reproduce the implied correlation matrix', () => {
    const job = createBootstrapJob(run, DEFAULT_BOOTSTRAP_SETTINGS, 1);
    const m = completeMoments(job.bollenStine!.estimated);
    const implied = run.estimates.fit!.impliedEstimated;
    let maxd = 0;
    for (let i = 0; i < implied.length; i++) for (let j = 0; j < implied.length; j++) maxd = Math.max(maxd, Math.abs(m.S[i][j] - implied[i][j]));
    expect(maxd).toBeLessThan(1e-10);
  });
  it('BCa and bias-corrected intervals reduce to percentile for symmetric unbiased samples', () => {
    const samples = Array.from({ length: 2001 }, (_, i) => (i - 1000) / 1000);
    const s = summarizeParameter(samples, 0, { alpha: 0.05, testType: 'twoTailed', ciMethod: 'bca' }, { jack: [-0.1, 0, 0.1] });
    expect(s.ciLow).toBeCloseTo(s.bcLow, 2);
    expect(s.ciLow).toBeCloseTo(-0.95, 2);
    expect(s.ciHigh).toBeCloseTo(0.95, 2);
  });
  it('bootstrap report builds with BCa', () => {
    const settings = { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: 30, ciMethod: 'bca' as const };
    const raw = runBootstrapSync(run, settings);
    const rep = buildBootstrapReport(run, raw, settings, 'boot');
    expect(rep.tables['pathCoefficients:stats'].rows).toContain('SAT -> LOY');
    expect(rep.tables['pathCoefficients:ci'].cols).toEqual(['Original sample (O)', 'Sample mean (M)', '2.5%', '97.5%']);
    expect(rep.tables.fitSaturated.rows).toEqual(['SRMR', 'd_ULS', 'd_G']);
    expect(rep.histograms!.length).toBe(raw.P);
  });
});
