/**
 * Permutation multigroup analysis (Chin & Dibbern 2010) and MICOM (Henseler et al. 2016), run on
 * the same permutations. The cases of two groups are pooled; every permutation p shuffles the
 * pooled cases (Fisher–Yates with the random stream (seed, p)) and assigns the first n_A to group A,
 * keeping both group sizes. Each permutation records
 *  - the differences θ_A − θ_B of all parameters (permutation test);
 *  - MICOM step 2: c = cor(X·w_A, X·w_B) of every composite on the pooled standardized data X;
 *  - MICOM step 3: differences in the means and in the log variances of the pooled composite
 *    scores (pooled weights) between the two groups.
 */
import { buildParamPlan, estimateRows, type ParamDef, type ParamPlan, type ResultsAmount, type RowEstimationContext } from '../bootstrap/bootstrap';
import type { Mat } from '../linalg';
import { isSimplePlan, type EstimationPlan } from '../model/compile';
import { modelIndicators } from '../model/model';
import { buildCoreModel, type CoreModel, type PlsAlgorithmSettings } from '../pls/core';
import type { PlsRun, RawData } from '../pls/pipeline';
import { quantile } from '../stats/descriptive';
import { Xoshiro256, streamSeed } from '../stats/rng';
import { groupPairs, groupWarnings, runGroups, type GroupDef, type GroupRun, type GroupsInput } from './groups';

export interface PermutationSettings {
  permutations: number;
  alpha: number;
  seedMode: 'fixed' | 'random';
  seed: number;
  parallel: boolean;
}

export const DEFAULT_PERMUTATION_SETTINGS: PermutationSettings = { permutations: 1000, alpha: 0.05, seedMode: 'fixed', seed: 1, parallel: true };

/** Everything a worker needs to run permutations of one pair of groups (structured-clone friendly). */
export interface PermutationJob {
  plan: EstimationPlan;
  /** Pooled data: rows [0, nA) are group A, rows [nA, n) group B (each treated for missing values within its group). */
  raw: RawData;
  nA: number;
  n: number;
  plsSettings: PlsAlgorithmSettings;
  consistent: boolean;
  amount: ResultsAmount;
  seed: number;
}

export interface PermutationContext extends RowEstimationContext {
  job: PermutationJob;
  core: CoreModel;
  plan: ParamPlan;
  P: number;
  J: number;
  /** Values per permutation: P differences, then (with MICOM) J correlations, J mean and J log-variance differences. */
  Q: number;
  micom: { R: Mat; scores: Float64Array[] } | null;
}

export function createPermutationJob(runA: PlsRun, runB: PlsRun, seed: number): PermutationJob {
  const a = runA.prepared;
  const b = runB.prepared;
  if (a.names.join('\u0001') !== b.names.join('\u0001')) throw new Error('The groups use different indicators.');
  const cat = (x: Float64Array, y: Float64Array) => {
    const out = new Float64Array(x.length + y.length);
    out.set(x);
    out.set(y, x.length);
    return out;
  };
  const columns = a.columns.map((c, k) => cat(c, b.columns[k]));
  const scoreColumns = a.treatment === 'pairwise' ? a.scoreColumns.map((c, k) => cat(c, b.scoreColumns[k])) : columns;
  return {
    plan: runA.plan,
    raw: { names: [...a.names], columns, scoreColumns, treatment: a.treatment },
    nA: a.n,
    n: a.n + b.n,
    plsSettings: runA.settings,
    consistent: runA.consistent,
    amount: 'basic',
    seed,
  };
}

export function createPermutationContext(job: PermutationJob): PermutationContext {
  const finalModel = job.plan.stages[job.plan.stages.length - 1].model;
  const core = buildCoreModel(finalModel, modelIndicators(finalModel));
  const plan = buildParamPlan(core, job.amount);
  const simple = isSimplePlan(job.plan);
  const base: PermutationContext = { job, core, simple, plan, P: plan.defs.length, J: core.J, Q: plan.defs.length, micom: null };
  if (simple) {
    const all = Int32Array.from({ length: job.n }, (_, i) => i);
    const { est, aux } = estimateRows(base, all);
    base.micom = { R: est.S, scores: aux.scores() };
    base.Q = base.P + 3 * core.J;
  }
  return base;
}

/** Pooled-case order of permutation p; the first nA cases form group A. */
export function permuteCases(seed: number, p: number, n: number, out: Int32Array): void {
  const rng = new Xoshiro256(streamSeed(seed, p));
  for (let i = 0; i < n; i++) out[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = rng.nextInt(i + 1);
    const t = out[i];
    out[i] = out[j];
    out[j] = t;
  }
}

function quadForm(R: Mat, idx: number[], u: ArrayLike<number>, v: ArrayLike<number>): number {
  let s = 0;
  for (let a = 0; a < idx.length; a++) for (let b = 0; b < idx.length; b++) s += u[a] * R[idx[a]][idx[b]] * v[b];
  return s;
}

function meanVar(x: Float64Array, rows: ArrayLike<number>): [number, number] {
  let s = 0;
  for (let i = 0; i < rows.length; i++) s += x[rows[i]];
  const m = s / rows.length;
  let ss = 0;
  for (let i = 0; i < rows.length; i++) ss += (x[rows[i]] - m) ** 2;
  return [m, ss / (rows.length - 1)];
}

/** Statistics of one split of the pooled cases into groups A and B (written to out[offset..offset+Q)). */
function splitStatistics(ctx: PermutationContext, rowsA: ArrayLike<number>, rowsB: ArrayLike<number>, out: Float64Array, offset: number, keep?: { a: Float64Array; b: Float64Array }): void {
  const { P, J, core } = ctx;
  const ta = keep?.a ?? new Float64Array(P);
  const tb = keep?.b ?? new Float64Array(P);
  const A = estimateRows(ctx, rowsA);
  ctx.plan.extract(A.est, ta, 0, A.aux);
  const B = estimateRows(ctx, rowsB);
  ctx.plan.extract(B.est, tb, 0, B.aux);
  for (let q = 0; q < P; q++) out[offset + q] = ta[q] - tb[q];
  if (!ctx.micom) return;
  const { R, scores } = ctx.micom;
  for (let j = 0; j < J; j++) {
    const blk = core.blocks[j];
    const wa = A.est.pls.weights[j];
    const wb = B.est.pls.weights[j];
    out[offset + P + j] = quadForm(R, blk, wa, wb) / Math.sqrt(quadForm(R, blk, wa, wa) * quadForm(R, blk, wb, wb));
    const [ma, va] = meanVar(scores[j], rowsA);
    const [mb, vb] = meanVar(scores[j], rowsB);
    out[offset + P + J + j] = ma - mb;
    out[offset + P + 2 * J + j] = Math.log(va) - Math.log(vb);
  }
}

export interface PermutationOriginal {
  thetaA: Float64Array;
  thetaB: Float64Array;
  /** Q statistics of the observed groups. */
  stats: Float64Array;
}

export function permutationOriginal(ctx: PermutationContext): PermutationOriginal {
  const { nA, n } = ctx.job;
  const rowsA = Int32Array.from({ length: nA }, (_, i) => i);
  const rowsB = Int32Array.from({ length: n - nA }, (_, i) => nA + i);
  const keep = { a: new Float64Array(ctx.P), b: new Float64Array(ctx.P) };
  const stats = new Float64Array(ctx.Q);
  splitStatistics(ctx, rowsA, rowsB, stats, 0, keep);
  return { thetaA: keep.a, thetaB: keep.b, stats };
}

export interface PermutationChunk {
  start: number;
  count: number;
  /** count x Q statistics (NaN for failed permutations). */
  values: Float64Array;
  failed: number;
}

/** Run permutations [start, start + count). */
export function runPermutations(ctx: PermutationContext, start: number, count: number, onProgress?: (done: number) => void): PermutationChunk {
  const { job, Q } = ctx;
  const values = new Float64Array(count * Q).fill(NaN);
  const perm = new Int32Array(job.n);
  let failed = 0;
  for (let c = 0; c < count; c++) {
    permuteCases(job.seed, start + c, job.n, perm);
    try {
      splitStatistics(ctx, perm.subarray(0, job.nA), perm.subarray(job.nA), values, c * Q);
    } catch {
      values.fill(NaN, c * Q, (c + 1) * Q);
      failed++;
    }
    if (onProgress && (c % 10 === 9 || c === count - 1)) onProgress(c + 1);
  }
  return { start, count, values, failed };
}

// ---------------------------------------------------------------- analysis

export interface PermutationRow {
  originalA: number;
  originalB: number;
  diff: number;
  permMean: number;
  low: number;
  high: number;
  p: number;
}

export interface MicomRow {
  construct: string;
  original: number;
  permMean: number;
  /** Step 2: the α quantile (high = NaN); step 3: the α/2 and 1 − α/2 quantiles. */
  low: number;
  high: number;
  p: number;
  invariant: boolean;
}

export interface PermutationPairResult {
  a: string;
  b: string;
  nA: number;
  nB: number;
  permutations: number;
  failed: number;
  defs: ParamDef[];
  rows: PermutationRow[];
  micom: { step2: MicomRow[]; means: MicomRow[]; variances: MicomRow[] } | null;
  alpha: number;
  seed: number;
}

function finiteColumn(values: Float64Array, count: number, Q: number, q: number): Float64Array {
  const out: number[] = [];
  for (let c = 0; c < count; c++) {
    const v = values[c * Q + q];
    if (Number.isFinite(v)) out.push(v);
  }
  return Float64Array.from(out).sort();
}

/** Share of permuted statistics at least as extreme as the original (two-sided: |d*| ≥ |d|). */
function twoSidedP(sorted: Float64Array, d: number): number {
  if (!sorted.length || !Number.isFinite(d)) return NaN;
  let k = 0;
  for (const v of sorted) if (Math.abs(v) >= Math.abs(d)) k++;
  return k / sorted.length;
}

export interface PermutationLayout {
  defs: ParamDef[];
  P: number;
  J: number;
  Q: number;
  constructs: string[];
  micom: boolean;
}

export function permutationLayout(ctx: PermutationContext): PermutationLayout {
  return { defs: ctx.plan.defs, P: ctx.P, J: ctx.J, Q: ctx.Q, constructs: ctx.core.names, micom: !!ctx.micom };
}

export function analyzePermutation(
  layout: PermutationLayout,
  original: PermutationOriginal,
  chunk: { values: Float64Array; count: number; failed: number },
  info: { a: string; b: string; nA: number; nB: number; alpha: number; seed: number },
): PermutationPairResult {
  const { P, J, Q } = layout;
  const lo = info.alpha / 2;
  const hi = 1 - info.alpha / 2;
  const stat = (q: number) => {
    const s = finiteColumn(chunk.values, chunk.count, Q, q);
    const mean = s.length ? s.reduce((a, b) => a + b, 0) / s.length : NaN;
    return { s, mean };
  };
  const rows = Array.from({ length: P }, (_, q): PermutationRow => {
    const { s, mean } = stat(q);
    const d = original.stats[q];
    return { originalA: original.thetaA[q], originalB: original.thetaB[q], diff: d, permMean: mean, low: quantile(s, lo, true), high: quantile(s, hi, true), p: twoSidedP(s, d) };
  });
  let micom: PermutationPairResult['micom'] = null;
  if (layout.micom) {
    const step2 = layout.constructs.map((construct, j): MicomRow => {
      const { s, mean } = stat(P + j);
      const c = original.stats[P + j];
      const q05 = quantile(s, info.alpha, true);
      let below = 0;
      for (const v of s) if (v <= c) below++;
      return { construct, original: c, permMean: mean, low: q05, high: NaN, p: s.length ? below / s.length : NaN, invariant: c >= q05 };
    });
    const step3 = (offset: number) =>
      layout.constructs.map((construct, j): MicomRow => {
        const { s, mean } = stat(P + offset + j);
        const d = original.stats[P + offset + j];
        const l = quantile(s, lo, true);
        const h = quantile(s, hi, true);
        return { construct, original: d, permMean: mean, low: l, high: h, p: twoSidedP(s, d), invariant: d >= l && d <= h };
      });
    micom = { step2, means: step3(J), variances: step3(2 * J) };
  }
  return { ...info, permutations: chunk.count, failed: chunk.failed, defs: layout.defs, rows, micom };
}

/** Warnings of a permutation run: groups sharing cases, failed permutations, MICOM not available. */
export function permutationWarnings(groups: GroupDef[], pairs: PermutationPairResult[]): string[] {
  const out = groupWarnings(groups);
  for (const p of pairs) if (p.failed) out.push(`${p.a} vs ${p.b}: ${p.failed} of ${p.permutations} permutations could not be estimated.`);
  if (pairs.some((p) => !p.micom)) out.push('MICOM is available for models without interaction / quadratic terms and higher-order constructs.');
  return out;
}

/** Synchronous driver (tests, Node): every pair of groups. */
export function runPermutationSync(input: GroupsInput, settings: PermutationSettings): { runs: GroupRun[]; pairs: PermutationPairResult[]; warnings: string[] } {
  const runs = runGroups(input);
  const pairs = groupPairs(runs.length).map(([a, b]) => {
    const job = createPermutationJob(runs[a].run, runs[b].run, settings.seed);
    const ctx = createPermutationContext(job);
    const original = permutationOriginal(ctx);
    const chunk = runPermutations(ctx, 0, settings.permutations);
    return analyzePermutation(permutationLayout(ctx), original, chunk, { a: runs[a].name, b: runs[b].name, nA: job.nA, nB: job.n - job.nA, alpha: settings.alpha, seed: settings.seed });
  });
  return { runs, pairs, warnings: permutationWarnings(input.groups, pairs) };
}
