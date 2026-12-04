/**
 * Phase 4 vs. the independent NumPy reference (tools/reference/phase4_reference.py): bootstrap MGA
 * (group bootstraps, PLS-MGA, parametric and Welch–Satterthwaite tests), the permutation test with
 * MICOM, and the consistent permutation test. Both implementations draw identical bootstrap samples
 * and permutations, so the comparison is exact up to rounding.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  buildMgaReport,
  buildPermutationReport,
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PERMUTATION_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  groupWarnings,
  henselerP,
  permuteCases,
  runGroups,
  runMgaSync,
  runPermutationSync,
  type GroupDef,
  type MicomRow,
  type ParamDef,
} from '../src';
import { DiffCollector, fixture, loadRetail, retailModel } from './helpers';

const ref = JSON.parse(readFileSync(fixture('reference_phase4.json'), 'utf8'));
const data = loadRetail();
const TOL = 1e-9;
const S = ref.settings;
const rows: { key: string; ours: number; ref: number; diff: number }[] = [];

const gcol = data.columns[data.names.indexOf('group')];
const rowsOf = (v: number) => Array.from({ length: gcol.length }, (_, i) => i).filter((i) => gcol[i] === v);
const GROUPS: GroupDef[] = [
  { name: 'G1', rows: rowsOf(1) },
  { name: 'G2', rows: rowsOf(2) },
];
const input = (consistent = false, groups = GROUPS) => ({ data, model: retailModel(), settings: DEFAULT_PLS_SETTINGS, missing: 'mean' as const, consistent, groups });
const BS = { ...DEFAULT_BOOTSTRAP_SETTINGS, subsamples: S.subsamples, seed: S.seed, alpha: S.alpha };
const PS = { ...DEFAULT_PERMUTATION_SETTINGS, permutations: S.permutations, seed: S.seed, alpha: S.alpha, parallel: false };
const key = (d: ParamDef) => `${d.group === 'specificIndirect' ? 'specific' : d.group}|${d.label}`;

function done(c: DiffCollector, min = 5) {
  rows.push(...c.rows.map((r) => ({ ...r, key: `${expect.getState().currentTestName} | ${r.key}` })));
  expect(c.rows.length).toBeGreaterThan(min);
  expect(c.failures(), JSON.stringify(c.failures().slice(0, 5))).toHaveLength(0);
}

describe('Bootstrap MGA vs reference', () => {
  const { runs, result } = runMgaSync(input(), BS);

  it('group sizes and group-wise missing value treatment', () => {
    expect(result.groups.map((g) => g.n)).toEqual([ref.mga.nA, ref.mga.nB]);
    expect(result.groups.every((g) => g.failed === 0)).toBe(true);
    // mean replacement uses the group means: no case is lost and the group runs differ from a pooled run
    expect(runs.map((r) => r.run.prepared.n)).toEqual([GROUPS[0].rows.length, GROUPS[1].rows.length]);
  });

  it('PLS-MGA, parametric and Welch–Satterthwaite tests', () => {
    const c = new DiffCollector(TOL);
    let matched = 0;
    result.defs.forEach((d, q) => {
      const e = ref.mga.params[key(d)];
      if (!e) return;
      matched++;
      const r = result.pairs[0].rows[q];
      for (const k of ['diff', 'pMga', 'pMgaTwo', 'tParametric', 'pParametric', 'tWelch', 'dfWelch', 'pWelch'] as const) c.add(`${key(d)} ${k}`, r[k], e[k]);
    });
    expect(matched).toBe(Object.keys(ref.mga.params).length);
    done(c, 500);
  });

  it('bootstrap results per group', () => {
    const c = new DiffCollector(TOL);
    result.defs.forEach((d, q) => {
      const e = ref.mga.params[key(d)];
      if (!e) return;
      result.groups.forEach((g, gi) => {
        const s = g.summary[q];
        const r = gi === 0 ? e.A : e.B;
        for (const k of ['original', 'mean', 'sd', 't', 'p', 'ciLow', 'ciHigh', 'bcLow', 'bcHigh'] as const) c.add(`${g.name} ${key(d)} ${k}`, s[k], r[k]);
      });
    });
    done(c, 1000);
  });

  it('three groups: every pair, identical streams per group', () => {
    const all: GroupDef = { name: 'All', rows: Array.from({ length: gcol.length }, (_, i) => i) };
    const three = runMgaSync(input(false, [...GROUPS, all]), { ...BS, subsamples: 10 });
    const two = runMgaSync(input(), { ...BS, subsamples: 10 });
    expect(three.result.pairs.map((p) => [p.a, p.b])).toEqual([[0, 1], [0, 2], [1, 2]]);
    expect(three.result.pairs[0].rows).toEqual(two.result.pairs[0].rows);
    expect(three.result.warnings.filter((w) => /share/.test(w))).toHaveLength(2);
  });

  it('report', () => {
    const info = GROUPS.map((g) => ({ name: g.name, rows: g.rows.length }));
    const rep = buildMgaReport(result, runs, info, BS, DEFAULT_PLS_SETTINGS, 'mean', false, 'MGA', 'retail');
    expect(rep.procedure).toBe('mga');
    expect(Object.keys(rep.tables)).toEqual(expect.arrayContaining(['mga:pathCoefficients', 'par:pathCoefficients', 'welch:pathCoefficients', 'g0:pathCoefficients', 'g1:pathCoefficients', 'setting', 'groupSizes']));
    const t = rep.tables['mga:pathCoefficients'];
    const q = result.defs.findIndex((d) => d.group === 'paths' && d.label === 'SERV -> TRUST');
    expect(t.data[t.rows.indexOf('SERV -> TRUST')]).toContain(result.pairs[0].rows[q].pMga);
  });
});

describe('Henseler PLS-MGA p value', () => {
  it('matches the brute-force double sum (ties count one half)', () => {
    const brute = (a: number[], b: number[]) => {
      const ma = a.reduce((s, v) => s + v, 0) / a.length;
      const mb = b.reduce((s, v) => s + v, 0) / b.length;
      let s = 0;
      for (const x of a) for (const y of b) {
        const d = 2 * ma - x - 2 * mb + y;
        s += d > 0 ? 1 : d === 0 ? 0.5 : 0;
      }
      return s / (a.length * b.length);
    };
    expect(henselerP(Float64Array.from([1, 2, 3]), Float64Array.from([1, 2, 3]))).toBe(0.5);
    const a = [0.3, 0.1, 0.25, 0.4, 0.2, 0.35];
    const b = [0.2, 0.05, 0.15, 0.3, 0.1];
    expect(henselerP(Float64Array.from(a), Float64Array.from(b))).toBeCloseTo(brute(a, b), 15);
    expect(henselerP(Float64Array.from(a), Float64Array.from(b))).toBeGreaterThan(0.5); // group A larger
  });
});

function compareMicom(c: DiffCollector, tag: string, list: MicomRow[]) {
  for (const r of list) {
    const e = ref.permutation[`${tag}|${r.construct}`];
    if (!e) continue;
    c.add(`${tag} ${r.construct} original`, r.original, e.original);
    c.add(`${tag} ${r.construct} permutation mean`, r.permMean, e.permMean);
    c.add(`${tag} ${r.construct} low`, r.low, e.low);
    if (tag !== 'micom2') c.add(`${tag} ${r.construct} high`, r.high, e.high);
    c.add(`${tag} ${r.construct} p`, r.p, e.p);
    c.add(`${tag} ${r.construct} invariant`, Number(r.invariant), Number(e.invariant));
  }
}

describe('Permutation test and MICOM vs reference', () => {
  const res = runPermutationSync(input(), PS);
  const pair = res.pairs[0];

  it('permutations match the reference streams', () => {
    const perm = new Int32Array(300);
    permuteCases(S.seed, 0, 300, perm);
    expect(Array.from(perm.slice(0, 10))).toEqual(ref.permutation.first_permutation);
    expect(Array.from(perm).sort((x, y) => x - y)).toEqual(Array.from({ length: 300 }, (_, i) => i));
    expect([pair.nA, pair.nB, pair.failed]).toEqual([ref.mga.nA, ref.mga.nB, 0]);
  });

  it('parameter differences', () => {
    const c = new DiffCollector(TOL);
    let matched = 0;
    pair.defs.forEach((d, q) => {
      const e = ref.permutation[`param|${key(d)}`];
      if (!e) return;
      matched++;
      for (const k of ['originalA', 'originalB', 'diff', 'permMean', 'low', 'high', 'p'] as const) c.add(`${key(d)} ${k}`, pair.rows[q][k], e[k]);
    });
    expect(matched).toBe(Object.keys(ref.permutation).filter((k) => k.startsWith('param|')).length);
    done(c, 500);
  });

  it('MICOM steps 2 and 3', () => {
    const m = pair.micom!;
    const c = new DiffCollector(TOL);
    compareMicom(c, 'micom2', m.step2);
    compareMicom(c, 'micom3a', m.means);
    compareMicom(c, 'micom3b', m.variances);
    expect(c.rows.length).toBe(Object.keys(ref.permutation).filter((k) => k.startsWith('micom')).length * 6 - Object.keys(ref.permutation).filter((k) => k.startsWith('micom2')).length);
    done(c, 50);
    // single-item constructs: c = 1 in every split
    const val = m.step2.find((r) => r.construct === 'VAL')!;
    expect(val.original).toBeCloseTo(1, 12);
    expect(val.invariant).toBe(true);
  });

  it('report', () => {
    const info = GROUPS.map((g) => ({ name: g.name, rows: g.rows.length }));
    const rep = buildPermutationReport(res.pairs, res.runs, info, PS, DEFAULT_PLS_SETTINGS, 'mean', false, 'Permutation', 'retail', res.warnings);
    expect(rep.procedure).toBe('permutation');
    expect(Object.keys(rep.tables)).toEqual(expect.arrayContaining(['perm:pathCoefficients', 'micom2:0', 'micom3a:0', 'micom3b:0', 'micomSummary:0', 'setting', 'groupSizes']));
    expect(rep.nav.map((n) => n.label)).toEqual(expect.arrayContaining(['Permutation test', 'MICOM']));
  });
});

describe('Consistent permutation vs reference', () => {
  const res = runPermutationSync(input(true), PS);
  const plain = runPermutationSync(input(), PS);

  it('PLSc parameter differences', () => {
    const pair = res.pairs[0];
    const c = new DiffCollector(TOL);
    let matched = 0;
    pair.defs.forEach((d, q) => {
      const e = ref.cpermutation[`param|${key(d)}`];
      if (!e) return;
      matched++;
      for (const k of ['originalA', 'originalB', 'diff', 'permMean', 'low', 'high', 'p'] as const) c.add(`${key(d)} ${k}`, pair.rows[q][k], e[k]);
    });
    expect(matched).toBe(Object.keys(ref.cpermutation).filter((k) => k.startsWith('param|')).length);
    done(c, 300);
  });

  it('MICOM is unchanged by the correction (same composites)', () => {
    expect(res.pairs[0].micom).toEqual(plain.pairs[0].micom);
    const rep = buildPermutationReport(res.pairs, res.runs, GROUPS.map((g) => ({ name: g.name, rows: g.rows.length })), PS, DEFAULT_PLS_SETTINGS, 'mean', true, 'c', 'retail');
    expect(rep.procedure).toBe('cpermutation');
  });
});

describe('Group checks', () => {
  it('rejects invalid group selections', () => {
    expect(() => runGroups(input(false, [GROUPS[0]]))).toThrow(/two groups/);
    expect(() => runGroups(input(false, [GROUPS[0], GROUPS[0]]))).toThrow(/twice/);
    expect(() => runGroups(input(false, [GROUPS[0], { name: 'tiny', rows: [0, 1] }]))).toThrow(/tiny/);
    expect(groupWarnings(GROUPS)).toEqual([]);
  });
});

describe('Comparison table', () => {
  it('writes the phase-4 comparison table', () => {
    writeFileSync(fixture('../../phase4-comparison.csv'), ['statistic,ours,reference,abs_diff', ...rows.map((r) => `"${r.key}",${r.ours},${r.ref},${r.diff}`)].join('\n'));
    expect(rows.length).toBeGreaterThan(3000);
  });
});
