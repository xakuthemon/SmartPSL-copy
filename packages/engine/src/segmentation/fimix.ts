/**
 * Finite mixture PLS (FIMIX-PLS; Hahn et al. 2002, Sarstedt et al. 2011). The construct scores of the
 * PLS-SEM estimation on the full sample enter a mixture of K segment-specific structural models:
 * every endogenous construct m is regressed on its predecessors (with an intercept unless switched off),
 * residuals are normal with segment-specific variances ψ_mk, and segments have mixing proportions ρ_k.
 * The EM algorithm starts from random membership probabilities (stream (seed, repetition)), stops when
 * the log-likelihood changes by less than 10^-X or after the maximum number of iterations, and the
 * repetition with the highest log-likelihood is kept. Segments are ordered by size.
 */
import { solve } from '../linalg';
import { isSimplePlan } from '../model/compile';
import { unstandardize, type PlsRun } from '../pls/pipeline';
import { streamSeed, Xoshiro256 } from '../stats/rng';

export interface FimixSettings {
  segments: number;
  maxIterations: number;
  /** Stop when |ΔLnL| < 10^-stopExponent. */
  stopExponent: number;
  repetitions: number;
  seed: number;
  /** Construct scores of the full-sample estimation entering the mixture regressions. */
  scores: 'unstandardized' | 'standardized';
  /** Segment-specific intercepts in the structural regressions. */
  intercepts: boolean;
}

export const DEFAULT_FIMIX_SETTINGS: FimixSettings = { segments: 2, maxIterations: 5000, stopExponent: 10, repetitions: 10, seed: 1, scores: 'unstandardized', intercepts: true };

/** The regression structure of the mixture (endogenous constructs and their predecessors). */
export interface FimixData {
  names: string[];
  /** Scores, one column per construct (core order). */
  Y: Float64Array[];
  N: number;
  endogenous: number[];
  pred: number[][];
  intercepts: boolean;
}

export interface FimixSegment {
  rho: number;
  /** Per endogenous construct (order of `endogenous`): intercept (0 without intercepts) and coefficients of its predecessors. */
  intercept: number[];
  coef: number[][];
  psi: number[];
  r2: number[];
}

export interface FimixFit {
  lnL: number;
  aic: number;
  aic3: number;
  aic4: number;
  bic: number;
  caic: number;
  hq: number;
  mdl5: number;
  en: number;
  nfi: number;
  nec: number;
  parameters: number;
}

export interface FimixRepetition {
  repetition: number;
  lnL: number;
  iterations: number;
  converged: boolean;
  failed?: string;
}

export interface FimixSolution {
  segments: FimixSegment[];
  /** Membership probabilities P[i][k]. */
  P: Float64Array[];
  lnL: number;
  iterations: number;
  converged: boolean;
}

export interface FimixResult {
  settings: FimixSettings;
  data: FimixData;
  /** Best repetition, segments ordered by size (largest first). */
  best: FimixSolution & { repetition: number };
  fit: FimixFit;
  /** One-segment solution (the full-sample regressions). */
  single: FimixSolution;
  repetitions: FimixRepetition[];
}

export function fimixData(run: PlsRun, settings: Pick<FimixSettings, 'scores' | 'intercepts'>): FimixData {
  const core = run.estimates.core;
  const Y = settings.scores === 'standardized' ? run.scores : (run.unstandardized?.metric === 'unstandardized' ? run.unstandardized : unstandardize(run, 'unstandardized')).scores;
  const endogenous = core.names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  if (!endogenous.length) throw new Error('FIMIX-PLS needs a structural model with at least one endogenous construct.');
  return { names: [...core.names], Y: Y.map((c) => Float64Array.from(c)), N: Y[0].length, endogenous, pred: endogenous.map((j) => [...core.pred[j]]), intercepts: settings.intercepts };
}

/** Number of free parameters: (K − 1) mixing proportions + K × (paths + intercepts + residual variances). */
export function fimixParameters(d: FimixData, K: number): number {
  const R = d.pred.reduce((s, p) => s + p.length, 0);
  const Q = d.endogenous.length;
  return K - 1 + K * (R + Q + (d.intercepts ? Q : 0));
}

const LOG2PI = Math.log(2 * Math.PI);

/** Design of every structural equation: predictor columns (with a column of ones for the intercept) and the outcome. */
interface Design {
  X: Float64Array[][];
  y: Float64Array[];
}

function design(d: FimixData): Design {
  const ones = new Float64Array(d.N).fill(1);
  return {
    X: d.pred.map((pr) => [...(d.intercepts ? [ones] : []), ...pr.map((j) => d.Y[j])]),
    y: d.endogenous.map((m) => d.Y[m]),
  };
}

/** M-step: proportions, weighted least squares per segment and endogenous construct, residual variances. P is column-major (P[k][i]). */
function mStep(d: FimixData, D: Design, P: Float64Array[]): FimixSegment[] | string {
  const N = d.N;
  const segs: FimixSegment[] = [];
  for (let k = 0; k < P.length; k++) {
    const w = P[k];
    let wsum = 0;
    for (let i = 0; i < N; i++) wsum += w[i];
    if (!(wsum > 1)) return `segment ${k + 1} became empty`;
    const seg: FimixSegment = { rho: wsum / N, intercept: [], coef: [], psi: [], r2: [] };
    for (let e = 0; e < D.y.length; e++) {
      const X = D.X[e];
      const y = D.y[e];
      const p = X.length;
      const G: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
      const h = new Array(p).fill(0);
      for (let a = 0; a < p; a++) {
        const xa = X[a];
        let s = 0;
        for (let i = 0; i < N; i++) s += w[i] * xa[i] * y[i];
        h[a] = s;
        for (let b = 0; b <= a; b++) {
          const xb = X[b];
          let t = 0;
          for (let i = 0; i < N; i++) t += w[i] * xa[i] * xb[i];
          G[a][b] = G[b][a] = t;
        }
      }
      let beta: number[];
      try {
        beta = solve(G, h);
      } catch {
        return `segment ${k + 1}: singular regression`;
      }
      let sy = 0;
      for (let i = 0; i < N; i++) sy += w[i] * y[i];
      const ybar = sy / wsum;
      let sse = 0, sst = 0;
      for (let i = 0; i < N; i++) {
        let f = 0;
        for (let a = 0; a < p; a++) f += beta[a] * X[a][i];
        const r = y[i] - f;
        sse += w[i] * r * r;
        sst += w[i] * (y[i] - ybar) ** 2;
      }
      seg.intercept.push(d.intercepts ? beta[0] : 0);
      seg.coef.push(d.intercepts ? beta.slice(1) : beta);
      seg.psi.push(sse / wsum);
      seg.r2.push(1 - sse / sst);
    }
    if (seg.psi.some((v) => !(v > 1e-300)) || seg.coef.some((c) => c.some((v) => !Number.isFinite(v)))) return `segment ${k + 1} is degenerate (zero residual variance)`;
    segs.push(seg);
  }
  return segs;
}

/** E-step: membership probabilities (P[k][i], in place) and the log-likelihood. */
function eStep(d: FimixData, D: Design, segs: FimixSegment[], P: Float64Array[], lf: Float64Array[]): number {
  const K = segs.length;
  const N = d.N;
  for (let k = 0; k < K; k++) {
    const s = segs[k];
    const out = lf[k];
    out.fill(Math.log(s.rho));
    for (let e = 0; e < D.y.length; e++) {
      const X = D.X[e];
      const y = D.y[e];
      const beta = d.intercepts ? [s.intercept[e], ...s.coef[e]] : s.coef[e];
      const c0 = -0.5 * (LOG2PI + Math.log(s.psi[e]));
      const c1 = 1 / (2 * s.psi[e]);
      for (let i = 0; i < N; i++) {
        let f = 0;
        for (let a = 0; a < beta.length; a++) f += beta[a] * X[a][i];
        const r = y[i] - f;
        out[i] += c0 - r * r * c1;
      }
    }
  }
  let lnL = 0;
  for (let i = 0; i < N; i++) {
    let mx = -Infinity;
    for (let k = 0; k < K; k++) if (lf[k][i] > mx) mx = lf[k][i];
    let sum = 0;
    for (let k = 0; k < K; k++) sum += Math.exp(lf[k][i] - mx);
    const lse = mx + Math.log(sum);
    lnL += lse;
    for (let k = 0; k < K; k++) P[k][i] = Math.exp(lf[k][i] - lse);
  }
  return lnL;
}

/** EM from given membership probabilities (rows = cases). */
export function fimixEm(d: FimixData, P0: Float64Array[], maxIterations: number, stop: number): FimixSolution | string {
  const K = P0[0].length;
  const D = design(d);
  const P = Array.from({ length: K }, (_, k) => Float64Array.from(P0, (row) => row[k]));
  const lf = Array.from({ length: K }, () => new Float64Array(d.N));
  let prev = -Infinity;
  let segs: FimixSegment[] = [];
  let lnL = NaN;
  let it = 0;
  let converged = false;
  while (it < Math.max(1, maxIterations)) {
    it++;
    const m = mStep(d, D, P);
    if (typeof m === 'string') return m;
    segs = m;
    lnL = eStep(d, D, segs, P, lf);
    if (!Number.isFinite(lnL)) return 'the log-likelihood is not finite';
    if (Math.abs(lnL - prev) < stop) {
      converged = true;
      break;
    }
    prev = lnL;
  }
  return { segments: segs, P: Array.from({ length: d.N }, (_, i) => Float64Array.from(P, (col) => col[i])), lnL, iterations: it, converged };
}

/** Random starting probabilities of repetition r: u_ik ~ U(0, 1) from the stream (seed, r), rows normalized. */
export function fimixStart(N: number, K: number, seed: number, r: number): Float64Array[] {
  const rng = new Xoshiro256(streamSeed(seed, r));
  return Array.from({ length: N }, () => {
    const row = new Float64Array(K);
    let s = 0;
    for (let k = 0; k < K; k++) s += row[k] = rng.nextDouble();
    for (let k = 0; k < K; k++) row[k] /= s;
    return row;
  });
}

/** Orders the segments by size (largest ρ first; ties keep their order). */
export function sortSegments(sol: FimixSolution): FimixSolution {
  const order = sol.segments.map((s, k) => ({ s, k })).sort((a, b) => b.s.rho - a.s.rho || a.k - b.k).map((x) => x.k);
  return { ...sol, segments: order.map((k) => sol.segments[k]), P: sol.P.map((row) => Float64Array.from(order, (k) => row[k])) };
}

export function fimixFit(d: FimixData, sol: FimixSolution, lnL1: number): FimixFit {
  const K = sol.segments.length;
  const N = d.N;
  const np = fimixParameters(d, K);
  let ent = 0, sq = 0;
  for (const row of sol.P)
    for (let k = 0; k < K; k++) {
      const p = row[k];
      if (p > 0) ent -= p * Math.log(p);
      sq += p * p;
    }
  const m2 = -2 * sol.lnL;
  return {
    lnL: sol.lnL,
    aic: m2 + 2 * np,
    aic3: m2 + 3 * np,
    aic4: m2 + 4 * np,
    bic: m2 + Math.log(N) * np,
    caic: m2 + (Math.log(N) + 1) * np,
    hq: m2 + 2 * Math.log(Math.log(N)) * np,
    mdl5: m2 + 5 * Math.log(N) * np,
    en: K > 1 ? 1 - ent / (N * Math.log(K)) : NaN,
    nfi: K > 1 ? (K * sq - N) / (N * (K - 1)) : NaN,
    nec: K > 1 ? ent / (sol.lnL - lnL1) : NaN,
    parameters: np,
  };
}

export interface FimixContext {
  settings: FimixSettings;
  data: FimixData;
  single: FimixSolution;
  repetitions: FimixRepetition[];
  best: (FimixSolution & { repetition: number }) | null;
}

export function createFimix(run: PlsRun, settings: FimixSettings): FimixContext {
  const K = settings.segments;
  if (!Number.isInteger(K) || K < 1 || K > 20) throw new Error('The number of segments must be a whole number from 1 to 20.');
  if (!Number.isInteger(settings.repetitions) || settings.repetitions < 1) throw new Error('Use at least one repetition.');
  if (run.prepared.weights) throw new Error('FIMIX-PLS is not available with a weighting vector.');
  if (!isSimplePlan(run.plan)) throw new Error('FIMIX-PLS is available for models without interaction / quadratic terms and two-stage higher-order constructs.');
  const data = fimixData(run, settings);
  const one = fimixEm(data, Array.from({ length: data.N }, () => Float64Array.of(1)), 1, Infinity);
  if (typeof one === 'string') throw new Error(`The one-segment model cannot be estimated: ${one}.`);
  return { settings, data, single: { ...one, converged: true }, repetitions: [], best: null };
}

/** Runs repetition r (0-based) and keeps it if its log-likelihood is the highest so far. */
export function fimixRepetition(ctx: FimixContext, r: number): void {
  const s = ctx.settings;
  const K = s.segments;
  const sol = K === 1 ? ctx.single : fimixEm(ctx.data, fimixStart(ctx.data.N, K, s.seed, r), s.maxIterations, Math.pow(10, -s.stopExponent));
  if (typeof sol === 'string') {
    ctx.repetitions.push({ repetition: r + 1, lnL: NaN, iterations: 0, converged: false, failed: sol });
    return;
  }
  ctx.repetitions.push({ repetition: r + 1, lnL: sol.lnL, iterations: sol.iterations, converged: sol.converged });
  if (!ctx.best || sol.lnL > ctx.best.lnL) ctx.best = { ...sol, repetition: r + 1 };
}

export function finishFimix(ctx: FimixContext): FimixResult {
  if (!ctx.best) throw new Error(`FIMIX-PLS failed in every repetition (${ctx.repetitions.map((r) => r.failed).filter(Boolean)[0] ?? 'no solution'}). Try fewer segments.`);
  const best = { ...sortSegments(ctx.best), repetition: ctx.best.repetition };
  return { settings: ctx.settings, data: ctx.data, best, fit: fimixFit(ctx.data, best, ctx.single.lnL), single: ctx.single, repetitions: ctx.repetitions };
}

export function runFimixSync(run: PlsRun, settings: FimixSettings): FimixResult {
  const ctx = createFimix(run, settings);
  for (let r = 0; r < (settings.segments === 1 ? 1 : settings.repetitions); r++) fimixRepetition(ctx, r);
  return finishFimix(ctx);
}

/** Segment of each case by the highest membership probability (0-based; ties go to the first segment). */
export function fimixAssignment(P: Float64Array[]): Int32Array {
  return Int32Array.from(P, (row) => {
    let b = 0;
    for (let k = 1; k < row.length; k++) if (row[k] > row[b]) b = k;
    return b;
  });
}
