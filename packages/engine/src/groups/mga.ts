/**
 * Bootstrap multigroup analysis. Every group is bootstrapped on its own (independent random
 * streams per group); each pair of groups is then compared with
 *  - PLS-MGA (Henseler et al. 2009): p = Σ_j Σ_i Θ(2θ̄_A − θ*_Aj − 2θ̄_B + θ*_Bi) / B², significant
 *    if p < α or p > 1 − α; the two-tailed p is 2·min(p, 1 − p);
 *  - the parametric test (pooled standard errors, df = n_A + n_B − 2);
 *  - the Welch–Satterthwaite test (unequal variances).
 * Standard errors are the bootstrap standard deviations (divisor B − 1).
 */
import { createBootstrapContext, createBootstrapJob, originalParameters, runSubsamples, type BootstrapRaw, type BootstrapSettings, type ParamDef } from '../bootstrap/bootstrap';
import { summarizeBootstrap, type ParamSummary } from '../bootstrap/summary';
import { studentTTwoTailedP } from '../stats/distributions';
import { groupPairs, groupSeed, groupWarnings, runGroups, type GroupRun, type GroupsInput } from './groups';

export interface GroupBootstrap {
  name: string;
  /** Cases used in the group (after missing value treatment). */
  n: number;
  raw: BootstrapRaw;
}

export interface MgaParamRow {
  diff: number;
  /** PLS-MGA one-tailed p (Henseler) and its two-tailed counterpart. */
  pMga: number;
  pMgaTwo: number;
  tParametric: number;
  pParametric: number;
  tWelch: number;
  dfWelch: number;
  pWelch: number;
}

export interface MgaPair {
  a: number;
  b: number;
  rows: MgaParamRow[];
}

export interface MgaResult {
  defs: ParamDef[];
  groups: { name: string; n: number; B: number; failed: number; summary: ParamSummary[] }[];
  pairs: MgaPair[];
  alpha: number;
  warnings: string[];
}

/** Finite values of parameter q (column of a B x P matrix). */
function samples(values: Float64Array, B: number, P: number, q: number): Float64Array {
  const out: number[] = [];
  for (let b = 0; b < B; b++) {
    const v = values[b * P + q];
    if (Number.isFinite(v)) out.push(v);
  }
  return Float64Array.from(out);
}

/** Henseler's PLS-MGA p value; ties count one half. O(B log B). */
export function henselerP(a: Float64Array, b: Float64Array): number {
  if (!a.length || !b.length) return NaN;
  const ma = a.reduce((s, v) => s + v, 0) / a.length;
  const mb = b.reduce((s, v) => s + v, 0) / b.length;
  const v = Float64Array.from(b, (x) => 2 * mb - x).sort();
  let count = 0;
  for (let j = 0; j < a.length; j++) {
    const u = 2 * ma - a[j];
    // number of v < u and v == u
    let lo = 0;
    let hi = v.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (v[mid] < u) lo = mid + 1;
      else hi = mid;
    }
    let eq = lo;
    while (eq < v.length && v[eq] === u) eq++;
    count += lo + 0.5 * (eq - lo);
  }
  return count / (a.length * b.length);
}

/** Parametric test (Keil et al. 2000) with bootstrap standard errors. */
export function parametricTest(diff: number, seA: number, seB: number, nA: number, nB: number): { t: number; df: number; p: number } {
  const df = nA + nB - 2;
  const se = Math.sqrt(((nA - 1) ** 2 * seA * seA + (nB - 1) ** 2 * seB * seB) / df) * Math.sqrt(1 / nA + 1 / nB);
  const t = Math.abs(diff / se);
  return { t, df, p: studentTTwoTailedP(t, df) };
}

/** Welch–Satterthwaite test with bootstrap standard errors. */
export function welchTest(diff: number, seA: number, seB: number, nA: number, nB: number): { t: number; df: number; p: number } {
  const va = ((nA - 1) / nA) * seA * seA;
  const vb = ((nB - 1) / nB) * seB * seB;
  const t = Math.abs(diff / Math.sqrt(va + vb));
  const df = (va + vb) ** 2 / (((nA - 1) / (nA * nA)) * seA ** 4 + ((nB - 1) / (nB * nB)) * seB ** 4) - 2;
  return { t, df, p: studentTTwoTailedP(t, df) };
}

/** Group summaries and pairwise tests from the groups' bootstrap results. */
export function analyzeMga(groups: GroupBootstrap[], opts: { alpha: number; testType: BootstrapSettings['testType'] }, warnings: string[] = []): MgaResult {
  if (groups.length < 2) throw new Error('Select at least two groups.');
  const P = groups[0].raw.P;
  if (groups.some((g) => g.raw.P !== P)) throw new Error('The groups have different parameter layouts.');
  const summaries = groups.map((g) => summarizeBootstrap(g.raw, { alpha: opts.alpha, testType: opts.testType, ciMethod: 'percentile' }).params);
  const cols = groups.map((g) => Array.from({ length: P }, (_, q) => samples(g.raw.values, g.raw.B, P, q)));
  const pairs = groupPairs(groups.length).map(([a, b]) => {
    const A = groups[a];
    const Bg = groups[b];
    const rows = Array.from({ length: P }, (_, q): MgaParamRow => {
      const diff = A.raw.original[q] - Bg.raw.original[q];
      const pMga = henselerP(cols[a][q], cols[b][q]);
      const seA = summaries[a][q].sd;
      const seB = summaries[b][q].sd;
      const par = parametricTest(diff, seA, seB, A.n, Bg.n);
      const w = welchTest(diff, seA, seB, A.n, Bg.n);
      return { diff, pMga, pMgaTwo: 2 * Math.min(pMga, 1 - pMga), tParametric: par.t, pParametric: par.p, tWelch: w.t, dfWelch: w.df, pWelch: w.p };
    });
    return { a, b, rows };
  });
  return {
    defs: groups[0].raw.defs,
    groups: groups.map((g, i) => ({ name: g.name, n: g.n, B: g.raw.B, failed: g.raw.failed, summary: summaries[i] })),
    pairs,
    alpha: opts.alpha,
    warnings: [...warnings, ...groups.filter((g) => g.raw.failed > 0).map((g) => `Group "${g.name}": ${g.raw.failed} of ${g.raw.B} subsamples could not be estimated.`)],
  };
}

/** Bootstrap one group (no Bollen–Stine fit, percentile intervals). */
export function bootstrapGroup(r: GroupRun, g: number, settings: BootstrapSettings, onProgress?: (done: number) => void): GroupBootstrap {
  const job = createBootstrapJob(r.run, { ...settings, ciMethod: 'percentile' }, groupSeed(settings.seed, g), undefined, false);
  const ctx = createBootstrapContext(job);
  const original = originalParameters(ctx, r.run);
  const res = runSubsamples(ctx, 0, settings.subsamples, null, onProgress);
  return {
    name: r.name,
    n: r.run.prepared.n,
    raw: { B: settings.subsamples, P: ctx.P, defs: ctx.plan.defs, original, values: res.values, fit: null, originalFit: null, tStar: null, jackknife: null, failed: res.failed },
  };
}

/** Synchronous driver (tests, Node): estimate, bootstrap every group, compare all pairs. */
export function runMgaSync(input: GroupsInput, settings: BootstrapSettings): { runs: GroupRun[]; result: MgaResult } {
  const runs = runGroups(input);
  const boots = runs.map((r, g) => bootstrapGroup(r, g, settings));
  return { runs, result: analyzeMga(boots, { alpha: settings.alpha, testType: settings.testType }, groupWarnings(input.groups)) };
}
