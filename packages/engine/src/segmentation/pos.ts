/**
 * Prediction-oriented segmentation (PLS-POS; Becker et al. 2013). Starting from an initial partition
 * (balanced random, FIMIX-PLS or a pre-segmentation variable), PLS-SEM is estimated in every segment and
 * cases are reassigned by hill-climbing: in each iteration the cases closest to another segment's model
 * (distance = sum of squared structural residuals of the objective's endogenous constructs, the case
 * scored with that segment's outer weights and standardization) are tried in order of their gain, up to
 * the search depth; a move is kept only if it raises the objective (sum of the R² of all endogenous
 * constructs or of the target construct over the segments, optionally weighted by relative segment size).
 * The algorithm stops when an iteration keeps no move or after the maximum number of iterations.
 */
import { permuteCases } from '../groups/permutation';
import { completeMoments, pairwiseMoments } from '../data/prepare';
import type { Mat } from '../linalg';
import { isSimplePlan } from '../model/compile';
import type { CoreModel } from '../pls/core';
import { estimateFromCorrelation } from '../pls/estimate';
import type { PlsRun } from '../pls/pipeline';

export interface PosSettings {
  segments: number;
  maxIterations: number;
  /** Candidate cases examined per iteration (0 = number of cases). */
  searchDepth: number;
  start: 'random' | 'fimix' | 'variable';
  /** Pre-segmentation variable (start = 'variable'): each distinct value forms one initial segment. */
  variable?: string;
  /** Objective: R² of all endogenous constructs or of the target construct. */
  criterion: 'all' | 'target';
  target?: string;
  /** Weight every segment's R² by its relative size. */
  weighted: boolean;
  /** Minimum cases per segment (0 = ten times the largest number of arrows pointing at a construct). */
  minSize: number;
  seed: number;
}

export const DEFAULT_POS_SETTINGS: PosSettings = { segments: 2, maxIterations: 1000, searchDepth: 0, start: 'random', criterion: 'all', weighted: true, minSize: 0, seed: 1 };

export interface PosSegmentEstimate {
  n: number;
  means: Float64Array;
  sds: Float64Array;
  weights: number[][];
  /** Standardized path coefficients B[i][j]. */
  B: Mat;
  r2: number[];
  /** Outer loadings SW[k][j]. */
  SW: Mat;
}

export interface PosContext {
  run: PlsRun;
  core: CoreModel;
  settings: PosSettings;
  N: number;
  targets: number[];
  minSize: number;
  assign: Int32Array;
  initial: Int32Array;
  est: PosSegmentEstimate[];
  objective: number;
  initialObjective: number;
  iterations: number;
  moves: number;
  converged: boolean;
  history: { iteration: number; objective: number; moves: number }[];
  warnings: string[];
}

/** Ten-times rule: 10 × the largest number of arrows pointing at a construct (formative indicators or structural predictors). */
export function posAutoMinSize(core: CoreModel): number {
  let m = 0;
  core.blocks.forEach((b, j) => {
    if (core.modes[j] === 'B') m = Math.max(m, b.length);
    m = Math.max(m, core.pred[j].length);
  });
  return 10 * Math.max(1, m);
}

/** Balanced random partition: cases shuffled with the stream (seed, 0), then dealt to the segments in turn. */
export function posRandomStart(N: number, K: number, seed: number): Int32Array {
  const perm = new Int32Array(N);
  permuteCases(seed, 0, N, perm);
  const a = new Int32Array(N);
  for (let t = 0; t < N; t++) a[perm[t]] = t % K;
  return a;
}

/** Pre-segmentation: segment = rank of the case's value among the distinct values of the variable. */
export function posVariableStart(values: ArrayLike<number>, K: number, name: string): Int32Array {
  const distinct = [...new Set(Array.from(values).filter((v) => Number.isFinite(v)))].sort((a, b) => a - b);
  if (Array.from(values).some((v) => !Number.isFinite(v))) throw new Error(`The pre-segmentation variable "${name}" has missing values.`);
  if (distinct.length !== K) throw new Error(`The pre-segmentation variable "${name}" has ${distinct.length} distinct values; it must have one per segment (${K}).`);
  return Int32Array.from(values, (v) => distinct.indexOf(v));
}

function estimateSegment(run: PlsRun, core: CoreModel, rows: number[]): PosSegmentEstimate {
  const m = run.prepared.treatment === 'pairwise' ? pairwiseMoments(run.columns, rows) : completeMoments(run.columns, rows);
  const e = estimateFromCorrelation(m.S, rows.length, core, run.settings, {});
  if (!e.pls.converged && run.settings.maxIterations > 0) throw new Error('not converged');
  return { n: rows.length, means: m.means, sds: m.sds, weights: e.pls.weights, B: e.structural.B, r2: e.structural.r2, SW: e.pls.SW };
}

function rowsOf(assign: Int32Array, k: number): number[] {
  const r: number[] = [];
  for (let i = 0; i < assign.length; i++) if (assign[i] === k) r.push(i);
  return r;
}

function objective(ctx: Pick<PosContext, 'targets' | 'settings' | 'N'>, est: PosSegmentEstimate[]): number {
  let o = 0;
  for (const e of est) {
    let s = 0;
    for (const m of ctx.targets) s += e.r2[m];
    o += (ctx.settings.weighted ? e.n / ctx.N : 1) * s;
  }
  return o;
}

/** Squared structural residuals of every case under every segment's model. */
export function posDistances(ctx: PosContext): Float64Array[] {
  const { core, run } = ctx;
  const X = run.scoreColumns;
  const J = core.J;
  const y = new Float64Array(J);
  return Array.from({ length: ctx.N }, (_, i) =>
    Float64Array.from(ctx.est, (e) => {
      for (let j = 0; j < J; j++) {
        let s = 0;
        core.blocks[j].forEach((k, t) => (s += (e.weights[j][t] * (X[k][i] - e.means[k])) / e.sds[k]));
        y[j] = s;
      }
      let d = 0;
      for (const m of ctx.targets) {
        let r = y[m];
        for (const p of core.pred[m]) r -= e.B[p][m] * y[p];
        d += r * r;
      }
      return d;
    }),
  );
}

export function createPos(run: PlsRun, settings: PosSettings, initial: Int32Array): PosContext {
  if (run.prepared.weights) throw new Error('PLS-POS is not available with a weighting vector.');
  if (!isSimplePlan(run.plan)) throw new Error('PLS-POS is available for models without interaction / quadratic terms and two-stage higher-order constructs.');
  const core = run.estimates.core;
  const K = settings.segments;
  if (!Number.isInteger(K) || K < 2 || K > 10) throw new Error('PLS-POS needs a whole number of segments from 2 to 10.');
  const endo = core.names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  if (!endo.length) throw new Error('PLS-POS needs a structural model with at least one endogenous construct.');
  let targets = endo;
  if (settings.criterion === 'target') {
    const t = core.names.indexOf(settings.target ?? '');
    if (!endo.includes(t)) throw new Error('Select an endogenous target construct for the PLS-POS objective.');
    targets = [t];
  }
  const N = run.prepared.n;
  const minSize = settings.minSize > 0 ? settings.minSize : posAutoMinSize(core);
  if (K * minSize > N) throw new Error(`${K} segments of at least ${minSize} cases need ${K * minSize} cases; the data have ${N}.`);
  if (initial.length !== N || initial.some((k) => !(k >= 0 && k < K))) throw new Error(`The initial partition must assign every case to one of the ${K} segments.`);
  const assign = Int32Array.from(initial);
  const warnings: string[] = [];
  for (let k = 0; k < K; k++) {
    const nk = rowsOf(assign, k).length;
    if (nk < 3) throw new Error(`The initial segment ${k + 1} has ${nk} case(s); every segment needs at least 3 cases. Use fewer segments or another initial separation.`);
    // a balanced random start always meets the minimum; other starts may not, and such a segment can then only gain cases
    if (nk < minSize) warnings.push(`The initial segment ${k + 1} has ${nk} cases, fewer than the minimum segment size (${minSize}); it can gain but not lose cases.`);
  }
  const est = Array.from({ length: K }, (_, k) => {
    try {
      return estimateSegment(run, core, rowsOf(assign, k));
    } catch (e) {
      throw new Error(`The initial segment ${k + 1} cannot be estimated (${e instanceof Error ? e.message : String(e)}).`);
    }
  });
  const ctx: PosContext = { run, core, settings, N, targets, minSize, assign, initial: Int32Array.from(initial), est, objective: 0, initialObjective: 0, iterations: 0, moves: 0, converged: false, history: [], warnings };
  ctx.objective = ctx.initialObjective = objective(ctx, est);
  return ctx;
}

/** One hill-climbing iteration; returns the number of moves kept. */
export function posIteration(ctx: PosContext): number {
  const K = ctx.settings.segments;
  const d = posDistances(ctx);
  const cands: { i: number; to: number; gain: number }[] = [];
  for (let i = 0; i < ctx.N; i++) {
    const a = ctx.assign[i];
    let best = -1;
    for (let k = 0; k < K; k++) if (k !== a && (best < 0 || d[i][k] < d[i][best])) best = k;
    const gain = d[i][a] - d[i][best];
    if (gain > 0) cands.push({ i, to: best, gain });
  }
  cands.sort((x, y) => y.gain - x.gain || x.i - y.i);
  const depth = ctx.settings.searchDepth > 0 ? Math.min(ctx.settings.searchDepth, ctx.N) : ctx.N;
  const sizes = ctx.est.map((e) => e.n);
  let moved = 0;
  for (const c of cands.slice(0, depth)) {
    const from = ctx.assign[c.i];
    if (sizes[from] - 1 < ctx.minSize) continue;
    ctx.assign[c.i] = c.to;
    let eFrom: PosSegmentEstimate, eTo: PosSegmentEstimate;
    try {
      eFrom = estimateSegment(ctx.run, ctx.core, rowsOf(ctx.assign, from));
      eTo = estimateSegment(ctx.run, ctx.core, rowsOf(ctx.assign, c.to));
    } catch {
      ctx.assign[c.i] = from;
      continue;
    }
    const est = ctx.est.slice();
    est[from] = eFrom;
    est[c.to] = eTo;
    const o = objective(ctx, est);
    if (o > ctx.objective + 1e-10) {
      ctx.est = est;
      ctx.objective = o;
      sizes[from]--;
      sizes[c.to]++;
      moved++;
    } else ctx.assign[c.i] = from;
  }
  ctx.iterations++;
  ctx.moves += moved;
  ctx.history.push({ iteration: ctx.iterations, objective: ctx.objective, moves: moved });
  if (moved === 0) ctx.converged = true;
  return moved;
}

export interface PosResult {
  settings: PosSettings;
  minSize: number;
  /** Segments ordered by size (largest first). */
  segments: PosSegmentEstimate[];
  /** Final segment of every case (0-based, after ordering) and the initial one. */
  assign: Int32Array;
  initial: Int32Array;
  objective: number;
  initialObjective: number;
  iterations: number;
  moves: number;
  converged: boolean;
  targets: number[];
  history: PosContext['history'];
  warnings: string[];
}

export function finishPos(ctx: PosContext): PosResult {
  const order = ctx.est.map((e, k) => ({ n: e.n, k })).sort((a, b) => b.n - a.n || a.k - b.k).map((x) => x.k);
  const rank = new Int32Array(order.length);
  order.forEach((k, r) => (rank[k] = r));
  return {
    settings: ctx.settings,
    minSize: ctx.minSize,
    segments: order.map((k) => ctx.est[k]),
    assign: Int32Array.from(ctx.assign, (k) => rank[k]),
    initial: Int32Array.from(ctx.initial, (k) => rank[k]),
    objective: ctx.objective,
    initialObjective: ctx.initialObjective,
    iterations: ctx.iterations,
    moves: ctx.moves,
    converged: ctx.converged,
    targets: ctx.targets,
    history: ctx.history,
    warnings: ctx.warnings,
  };
}

export function runPosSync(run: PlsRun, settings: PosSettings, initial: Int32Array): PosResult {
  const ctx = createPos(run, settings, initial);
  while (!ctx.converged && ctx.iterations < settings.maxIterations) posIteration(ctx);
  return finishPos(ctx);
}
