/**
 * Bootstrapping for PLS-SEM. Each subsample draws n rows with replacement and re-runs the
 * complete estimation with identical settings. Random streams are derived per subsample
 * (xoshiro256** seeded through splitmix64), so results do not depend on how subsamples are
 * distributed across workers.
 */
import { completeMoments, pairwiseMoments, standardize } from '../data/prepare';
import { symPower, type Mat } from '../linalg';
import { isSimplePlan, type EstimationPlan } from '../model/compile';
import { modelIndicators } from '../model/model';
import { buildCoreModel, plsCore, type CoreModel, type PlsAlgorithmSettings } from '../pls/core';
import { consistentCorrection } from '../pls/consistent';
import { estimateFromCorrelation, type PlsEstimates } from '../pls/estimate';
import { compositeScores, rawDataOf, runPipeline, type PlsRun, type RawData } from '../pls/pipeline';
import { fitIndices, impliedIndicatorCorrelation } from '../pls/quality';
import { impliedConstructCorrelations, structuralModel } from '../pls/structural';
import { hasIndirect, outerPairs, pathLabel, reachability } from '../report/plsReport';
import { Xoshiro256, streamSeed } from '../stats/rng';
import { buildCopulaParamPlan, type CopulaAnalysis } from '../copula/copula';

export type CiMethod = 'percentile' | 'studentized' | 'bca';
export type TestType = 'twoTailed' | 'oneTailed';
export type ResultsAmount = 'basic' | 'complete';

export interface BootstrapSettings {
  subsamples: number;
  amount: ResultsAmount;
  ciMethod: CiMethod;
  testType: TestType;
  alpha: number;
  seedMode: 'fixed' | 'random';
  seed: number;
  parallel: boolean;
  /** Inner resamples per subsample for the studentized (bootstrap-t) interval. */
  studentizedInner: number;
}

export const DEFAULT_BOOTSTRAP_SETTINGS: BootstrapSettings = {
  subsamples: 10000,
  amount: 'basic',
  ciMethod: 'percentile',
  testType: 'twoTailed',
  alpha: 0.05,
  seedMode: 'fixed',
  seed: 1,
  parallel: true,
  studentizedInner: 100,
};

export type ParamGroup =
  | 'paths'
  | 'totalIndirect'
  | 'specificIndirect'
  | 'totalEffects'
  | 'loadings'
  | 'weights'
  | 'r2'
  | 'r2adj'
  | 'f2'
  | 'alpha'
  | 'rhoA'
  | 'rhoC'
  | 'ave'
  | 'htmt'
  | 'htmt2'
  | 'lvCorr'
  | 'copula';

export interface ParamDef {
  group: ParamGroup;
  label: string;
}

/** Extra inputs for statistics that need construct scores of the (re)sample. */
export interface ExtractAux {
  scores: () => Float64Array[];
}

export interface ParamPlan {
  defs: ParamDef[];
  extract: (est: PlsEstimates, out: Float64Array, offset: number, aux?: ExtractAux) => void;
}

/** Deterministic parameter layout (depends only on model structure and amount). */
export function buildParamPlan(core: CoreModel, amount: ResultsAmount): ParamPlan {
  const defs: ParamDef[] = [];
  const getters: ((e: PlsEstimates) => number)[] = [];
  const push = (group: ParamGroup, label: string, g: (e: PlsEstimates) => number) => {
    defs.push({ group, label });
    getters.push(g);
  };
  const names = core.names;
  const J = core.J;
  const ind = hasIndirect(core);
  const reach = reachability(core);
  for (let i = 0; i < J; i++) for (let j = 0; j < J; j++) if (core.pred[j].includes(i)) push('paths', `${names[i]} -> ${names[j]}`, (e) => e.structural.B[i][j]);
  for (let i = 0; i < J; i++) for (let j = 0; j < J; j++) if (ind[i][j]) push('totalIndirect', `${names[i]} -> ${names[j]}`, (e) => e.structural.totalIndirect[i][j]);
  // specific indirect effects: enumerate with a dummy B of ones to get the stable order
  const spec = enumerateSpecific(core);
  spec.forEach((path, idx) => push('specificIndirect', pathLabel(core, path), (e) => e.structural.specific[idx].value));
  for (let i = 0; i < J; i++) for (let j = 0; j < J; j++) if (reach[i][j]) push('totalEffects', `${names[i]} -> ${names[j]}`, (e) => e.structural.total[i][j]);
  const rows = uniqueRows(core);
  for (const k of rows)
    for (let j = 0; j < J; j++) {
      const t = core.blocks[j].indexOf(k);
      if (t >= 0) push('loadings', `${core.indicatorNames[k]} <- ${names[j]}`, (e) => e.lv.SW[k][j]);
    }
  for (const k of rows)
    for (let j = 0; j < J; j++) {
      const t = core.blocks[j].indexOf(k);
      if (t >= 0) push('weights', `${core.indicatorNames[k]} -> ${names[j]}`, (e) => e.pls.weights[j][t]);
    }
  const endo = names.map((_, j) => j).filter((j) => core.pred[j].length > 0);
  for (const j of endo) push('r2', names[j], (e) => e.structural.r2[j]);
  for (const j of endo) push('r2adj', names[j], (e) => e.structural.r2adj[j]);
  for (let i = 0; i < J; i++) for (let j = 0; j < J; j++) if (core.pred[j].includes(i)) push('f2', `${names[i]} -> ${names[j]}`, (e) => e.structural.f2[i][j]);
  const refl = names.map((_, j) => j).filter((j) => core.modes[j] === 'A' && core.blocks[j].length > 1);
  for (const j of refl) push('alpha', names[j], (e) => e.reliability[j].alpha);
  for (const j of refl) push('rhoA', names[j], (e) => e.reliability[j].rhoA);
  for (const j of refl) push('rhoC', names[j], (e) => e.reliability[j].rhoC);
  for (const j of refl) push('ave', names[j], (e) => e.reliability[j].ave);
  const reflAll = names.map((_, j) => j).filter((j) => core.modes[j] === 'A');
  for (let a = 0; a < reflAll.length; a++)
    for (let b = 0; b < a; b++) {
      const i = reflAll[a];
      const j = reflAll[b];
      push('htmt', `${names[i]} <-> ${names[j]}`, (e) => e.htmt[i][j]);
    }
  if (amount === 'complete') {
    for (let a = 0; a < reflAll.length; a++)
      for (let b = 0; b < a; b++) {
        const i = reflAll[a];
        const j = reflAll[b];
        push('htmt2', `${names[i]} <-> ${names[j]}`, (e) => (e.htmt2 ? e.htmt2[i][j] : NaN));
      }
    for (let i = 0; i < J; i++) for (let j = 0; j < i; j++) push('lvCorr', `${names[i]} <-> ${names[j]}`, (e) => e.lv.C[i][j]);
  }
  return {
    defs,
    extract: (est, out, offset) => {
      for (let q = 0; q < getters.length; q++) out[offset + q] = getters[q](est);
    },
  };
}

function enumerateSpecific(core: CoreModel): number[][] {
  const out: number[][] = [];
  const walk = (path: number[]) => {
    const last = path[path.length - 1];
    for (const next of core.succ[last]) {
      const np = [...path, next];
      if (np.length >= 3) out.push(np);
      walk(np);
    }
  };
  for (let s = 0; s < core.J; s++) walk([s]);
  out.sort((a, b) => a[0] - b[0] || a[a.length - 1] - b[b.length - 1] || a.length - b.length);
  return out;
}

function uniqueRows(core: CoreModel): number[] {
  const seen: number[] = [];
  core.blocks.forEach((b) => b.forEach((k) => (seen.includes(k) ? 0 : seen.push(k))));
  return seen;
}

export const FIT_LABELS = ['SRMR', 'd_ULS', 'd_G'] as const;

/** Analyses other than the standard PLS-SEM results. */
export type BootstrapAnalysis = CopulaAnalysis;

/** Everything a worker needs to run subsamples (structured-clone friendly). */
export interface BootstrapJob {
  plan: EstimationPlan;
  raw: RawData;
  n: number;
  plsSettings: PlsAlgorithmSettings;
  consistent: boolean;
  amount: ResultsAmount;
  seed: number;
  /** Bollen–Stine transformed standardized data for the saturated / estimated model. */
  bollenStine: { saturated: Float64Array[]; estimated: Float64Array[] } | null;
  studentizedInner: number;
  analysis?: BootstrapAnalysis;
}

export interface BootstrapContext {
  job: BootstrapJob;
  core: CoreModel;
  plan: ParamPlan;
  P: number;
  simple: boolean;
}

export function createBootstrapContext(job: BootstrapJob): BootstrapContext {
  const finalModel = job.plan.stages[job.plan.stages.length - 1].model;
  const core = buildCoreModel(finalModel, modelIndicators(finalModel));
  const plan = job.analysis?.kind === 'copula' ? buildCopulaParamPlan(core, job.analysis) : buildParamPlan(core, job.amount);
  return { job, core, plan, P: plan.defs.length, simple: isSimplePlan(job.plan) };
}

export function drawIndices(seed: number, b: number, n: number, out: Int32Array): void {
  const rng = new Xoshiro256(streamSeed(seed, b));
  for (let i = 0; i < n; i++) out[i] = rng.nextInt(n);
}

/** What a row-subset estimation needs (bootstrap and permutation contexts). */
export interface RowEstimationContext {
  job: { plan: EstimationPlan; raw: RawData; plsSettings: PlsAlgorithmSettings; consistent: boolean; amount: ResultsAmount; analysis?: BootstrapAnalysis };
  core: CoreModel;
  simple: boolean;
}

/** Estimate the model on the given rows (with repetitions allowed); scores are computed on demand. */
export function estimateRows(ctx: RowEstimationContext, rows: ArrayLike<number>): { est: PlsEstimates; aux: ExtractAux } {
  const { job } = ctx;
  const n = rows.length;
  const htmt2 = job.amount === 'complete';
  if (ctx.simple) {
    const m = job.raw.treatment === 'pairwise' ? pairwiseMoments(job.raw.columns, rows) : completeMoments(job.raw.columns, rows, job.raw.weights);
    for (let k = 0; k < m.sds.length; k++) if (!(m.sds[k] > 0)) throw new Error('zero variance');
    const est = estimateFromCorrelation(m.S, n, ctx.core, job.plsSettings, { htmt2, consistent: job.consistent });
    let cache: Float64Array[] | null = null;
    const scores = () => (cache ??= compositeScores(ctx.core, est.pls.weights, standardize(job.raw.scoreColumns, m.means, m.sds, rows), n));
    return { est, aux: { scores } };
  }
  const needScores = job.analysis !== undefined;
  const r = runPipeline(job.plan, job.raw, rows, { settings: job.plsSettings, consistent: job.consistent, finalOptions: { htmt2 }, finalScores: needScores });
  const est = r.final.estimates;
  return { est, aux: { scores: () => r.final.scores ?? [] } };
}

function fitOfRows(ctx: BootstrapContext, columns: Float64Array[], rows: ArrayLike<number>, kind: 'saturated' | 'estimated', out: Float64Array, offset: number): void {
  const m = completeMoments(columns, rows, ctx.job.raw.weights);
  const pls = plsCore(m.S, ctx.core, ctx.job.plsSettings);
  let C = pls.C;
  let SW = pls.SW;
  if (ctx.job.consistent) {
    const cc = consistentCorrection(m.S, pls, ctx.core);
    C = cc.C;
    SW = cc.SW;
  }
  let constructCorr = C;
  if (kind === 'estimated') {
    const st = structuralModel(C, ctx.core, rows.length);
    constructCorr = impliedConstructCorrelations(C, st.B, st.r2, ctx.core);
  }
  const implied = impliedIndicatorCorrelation(m.S, SW, constructCorr, ctx.core);
  const f = fitIndices(m.S, implied, rows.length);
  out[offset] = f.srmr;
  out[offset + 1] = f.dUls;
  out[offset + 2] = f.dG;
}

export interface ChunkResult {
  start: number;
  count: number;
  /** count x P parameter estimates (NaN for failed subsamples). */
  values: Float64Array;
  /** count x 6 fit values (saturated SRMR, d_ULS, d_G, estimated SRMR, d_ULS, d_G). */
  fit: Float64Array | null;
  /** count x P studentized statistics t* = (θ*_b - O) / SE*_b. */
  tStar: Float64Array | null;
  failed: number;
}

/** Run subsamples [start, start + count). */
export function runSubsamples(ctx: BootstrapContext, start: number, count: number, original: Float64Array | null, onProgress?: (done: number) => void): ChunkResult {
  const { job, P } = ctx;
  const n = job.n;
  const values = new Float64Array(count * P).fill(NaN);
  const fit = job.bollenStine ? new Float64Array(count * 6).fill(NaN) : null;
  const tStar = job.studentizedInner > 0 && original ? new Float64Array(count * P).fill(NaN) : null;
  const idx = new Int32Array(n);
  const inner = new Int32Array(n);
  let failed = 0;
  for (let c = 0; c < count; c++) {
    const b = start + c;
    drawIndices(job.seed, b, n, idx);
    try {
      const { est, aux } = estimateRows(ctx, idx);
      ctx.plan.extract(est, values, c * P, aux);
    } catch {
      failed++;
    }
    if (fit && job.bollenStine) {
      try {
        fitOfRows(ctx, job.bollenStine.saturated, idx, 'saturated', fit, c * 6);
        fitOfRows(ctx, job.bollenStine.estimated, idx, 'estimated', fit, c * 6 + 3);
      } catch {
        /* keep NaN */
      }
    }
    if (tStar && original) {
      // nested bootstrap for SE*_b
      const B2 = job.studentizedInner;
      const s1 = new Float64Array(P);
      const s2 = new Float64Array(P);
      const cnt = new Float64Array(P);
      const tmp = new Float64Array(P);
      const rows = new Int32Array(n);
      for (let r = 0; r < B2; r++) {
        drawIndices(job.seed + 0x5bd1e995, b * B2 + r, n, inner);
        for (let i = 0; i < n; i++) rows[i] = idx[inner[i]];
        try {
          const { est, aux } = estimateRows(ctx, rows);
          ctx.plan.extract(est, tmp, 0, aux);
          for (let q = 0; q < P; q++)
            if (Number.isFinite(tmp[q])) {
              s1[q] += tmp[q];
              s2[q] += tmp[q] * tmp[q];
              cnt[q]++;
            }
        } catch {
          /* skip */
        }
      }
      for (let q = 0; q < P; q++) {
        const m = s1[q] / cnt[q];
        const se = Math.sqrt((s2[q] - cnt[q] * m * m) / (cnt[q] - 1));
        tStar[c * P + q] = (values[c * P + q] - original[q]) / se;
      }
    }
    if (onProgress && (c % 10 === 9 || c === count - 1)) onProgress(c + 1);
  }
  return { start, count, values, fit, tStar, failed };
}

/** Jackknife (leave-one-out) estimates for BCa acceleration: rows [start, start + count). */
export function runJackknife(ctx: BootstrapContext, start: number, count: number): Float64Array {
  const { job, P } = ctx;
  const n = job.n;
  const out = new Float64Array(count * P).fill(NaN);
  const rows = new Int32Array(n - 1);
  for (let c = 0; c < count; c++) {
    const leave = start + c;
    let t = 0;
    for (let i = 0; i < n; i++) if (i !== leave) rows[t++] = i;
    try {
      const { est, aux } = estimateRows(ctx, rows);
      ctx.plan.extract(est, out, c * P, aux);
    } catch {
      /* NaN */
    }
  }
  return out;
}

/** Build the job (incl. Bollen–Stine transformed data unless `withFit` is false) from an original PLS run. */
export function createBootstrapJob(run: PlsRun, settings: BootstrapSettings, seed: number, analysis?: BootstrapAnalysis, withFit = true): BootstrapJob {
  if (analysis && run.prepared.weights) throw new Error('The Gaussian copula approach is not available with weighted PLS (WPLS).');
  let bollenStine: BootstrapJob['bollenStine'] = null;
  if (withFit && run.estimates.fit && run.prepared.treatment !== 'pairwise' && isSimplePlan(run.plan) && !analysis) {
    const S = run.estimates.S;
    const Sm = symPower(S, -0.5);
    const tr = (Sigma: Mat) => {
      const A = matMul(Sm, symPower(Sigma, 0.5));
      return transformColumns(run.zData, A);
    };
    bollenStine = { saturated: tr(run.estimates.fit.impliedSaturated), estimated: tr(run.estimates.fit.impliedEstimated) };
  }
  return {
    plan: run.plan,
    raw: rawDataOf(run.prepared),
    n: run.prepared.n,
    plsSettings: run.settings,
    consistent: run.consistent,
    amount: settings.amount,
    seed,
    bollenStine,
    studentizedInner: settings.ciMethod === 'studentized' ? settings.studentizedInner : 0,
    analysis,
  };
}

function matMul(a: Mat, b: Mat): Mat {
  return a.map((row) => b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)));
}

/** Z = X A for column-stored X (n x p) and p x p matrix A. */
function transformColumns(cols: Float64Array[], A: Mat): Float64Array[] {
  const p = cols.length;
  const n = cols[0]?.length ?? 0;
  return Array.from({ length: p }, (_, j) => {
    const out = new Float64Array(n);
    for (let k = 0; k < p; k++) {
      const a = A[k][j];
      if (a === 0) continue;
      const c = cols[k];
      for (let i = 0; i < n; i++) out[i] += c[i] * a;
    }
    return out;
  });
}

/** Original-sample parameter vector (the run's estimates and scores). */
export function originalParameters(ctx: BootstrapContext, run: PlsRun): Float64Array {
  const out = new Float64Array(ctx.P);
  ctx.plan.extract(run.estimates, out, 0, { scores: () => run.scores });
  return out;
}

export interface BootstrapRaw {
  B: number;
  P: number;
  defs: ParamDef[];
  original: Float64Array;
  values: Float64Array;
  fit: Float64Array | null;
  originalFit: number[] | null;
  tStar: Float64Array | null;
  jackknife: Float64Array | null;
  failed: number;
}

/** Single-threaded driver (tests, Node). The web app runs the same chunks in a worker pool. */
export function runBootstrapSync(run: PlsRun, settings: BootstrapSettings, onProgress?: (done: number, total: number) => void, analysis?: BootstrapAnalysis): BootstrapRaw {
  const seed = settings.seed;
  const job = createBootstrapJob(run, settings, seed, analysis);
  const ctx = createBootstrapContext(job);
  const original = originalParameters(ctx, run);
  const res = runSubsamples(ctx, 0, settings.subsamples, original, (d) => onProgress?.(d, settings.subsamples));
  const jackknife = settings.ciMethod === 'bca' ? runJackknife(ctx, 0, job.n) : null;
  const f = run.estimates.fit;
  return {
    B: settings.subsamples,
    P: ctx.P,
    defs: ctx.plan.defs,
    original,
    values: res.values,
    fit: res.fit,
    originalFit: f ? [f.saturated.srmr, f.saturated.dUls, f.saturated.dG, f.estimated.srmr, f.estimated.dUls, f.estimated.dG] : null,
    tStar: res.tStar,
    jackknife,
    failed: res.failed,
  };
}

/** Pairs of outer relations used by the report overlay. */
export { outerPairs };
