/**
 * Out-of-sample prediction: PLSpredict (Shmueli et al. 2016, 2019) and CVPAT
 * (Liengaard et al. 2021; Sharma et al. 2023).
 *
 * Every repetition draws a random partition of the cases into k folds (xoshiro256** stream of the
 * repetition, Fisher–Yates shuffle, consecutive blocks). For each fold the model is estimated on
 * the other folds; the holdout cases are standardized with the training means and SDs, their
 * construct scores computed with the training weights, endogenous scores predicted through the
 * structural model and endogenous indicators through the training loadings, then rescaled to the
 * original metric.
 */
import { completeMoments, prepareData, type DataSource, type MissingTreatment } from '../data/prepare';
import { solve } from '../linalg';
import { compilePlan, isSimplePlan } from '../model/compile';
import { kindOf, modelIndicators, type ModelSpec } from '../model/model';
import { buildCoreModel, type CoreModel, type PlsAlgorithmSettings } from '../pls/core';
import { estimateFromCorrelation } from '../pls/estimate';
import { studentTCdf, studentTTwoTailedP } from '../stats/distributions';
import { streamSeed, Xoshiro256 } from '../stats/rng';

/** EA: endogenous scores from the exogenous constructs (total effects); DA: from the direct antecedents' scores. */
export type PredictionApproach = 'earliestAntecedents' | 'directAntecedents';
/** How the repetitions are combined: average the case predictions, or average the error metrics. */
export type RepetitionAggregation = 'predictions' | 'metrics';

export interface PredictSettings {
  folds: number;
  repetitions: number;
  seed: number;
  approach: PredictionApproach;
  aggregation: RepetitionAggregation;
}

export const DEFAULT_PREDICT_SETTINGS: PredictSettings = { folds: 10, repetitions: 10, seed: 1, approach: 'earliestAntecedents', aggregation: 'predictions' };

export interface CvInput {
  data: DataSource;
  settings: PlsAlgorithmSettings;
  missing: MissingTreatment;
}

/** Fold index of every case in repetition `rep` (sizes differ by at most one). */
export function foldAssignment(n: number, k: number, seed: number, rep: number): Int32Array {
  const rng = new Xoshiro256(streamSeed(seed, rep));
  const perm = Int32Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.nextInt(i + 1);
    const t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  const fold = new Int32Array(n);
  for (let t = 0; t < n; t++) fold[perm[t]] = Math.floor((t * k) / n);
  return fold;
}

export interface CvModel {
  label: string;
  core: CoreModel;
  /** Data column of every core indicator. */
  cols: number[];
  exo: number[];
  endo: number[];
  /** Endogenous (construct, indicator) pairs, in model order. */
  endoInd: { k: number; j: number; name: string; construct: string }[];
  /** Core indices of the indicators of exogenous constructs (LM regressors). */
  exoInd: number[];
}

export interface CvContext {
  n: number;
  /** Original row (0-based) of every case after missing-value treatment. */
  rowIndex: ArrayLike<number>;
  names: string[];
  columns: Float64Array[];
  models: CvModel[];
  settings: PlsAlgorithmSettings;
  ps: PredictSettings;
  warnings: string[];
}

function checkSettings(ps: PredictSettings, n: number): void {
  if (!Number.isInteger(ps.folds) || ps.folds < 2) throw new Error('Use at least 2 folds.');
  if (ps.folds > n) throw new Error(`The number of folds (${ps.folds}) exceeds the number of cases (${n}).`);
  if (!Number.isInteger(ps.repetitions) || ps.repetitions < 1) throw new Error('Use at least 1 repetition.');
}

function cvModel(spec: ModelSpec, label: string, names: string[]): CvModel {
  if (spec.constructs.some((c) => kindOf(c) !== 'standard'))
    throw new Error(`Model "${label}": out-of-sample prediction is available for models without interaction / quadratic terms and higher-order constructs.`);
  const plan = compilePlan(spec);
  if (!isSimplePlan(plan)) throw new Error(`Model "${label}" is estimated in stages; out-of-sample prediction needs a single-stage model.`);
  const model = plan.stages[0].model;
  const core = buildCoreModel(model, modelIndicators(model));
  const cols = core.indicatorNames.map((nm) => names.indexOf(nm));
  const exo = core.pred.map((p, j) => (p.length === 0 ? j : -1)).filter((j) => j >= 0);
  const endo = core.pred.map((p, j) => (p.length > 0 ? j : -1)).filter((j) => j >= 0);
  if (!endo.length) throw new Error(`Model "${label}" has no endogenous construct.`);
  const endoInd = endo.flatMap((j) => core.blocks[j].map((k) => ({ k, j, name: core.indicatorNames[k], construct: core.names[j] })));
  const exoInd = [...new Set(exo.flatMap((j) => core.blocks[j]))];
  const shared = endoInd.filter((e) => exoInd.includes(e.k));
  if (shared.length) throw new Error(`Indicator "${shared[0].name}" belongs to an exogenous and an endogenous construct; it cannot be predicted out of sample.`);
  return { label, core, cols, exo, endo, endoInd, exoInd };
}

/** Prepare the data once for all models (same cases for every model). */
export function prepareCv(input: CvInput, models: { spec: ModelSpec; label: string }[], ps: PredictSettings): CvContext {
  if (input.missing === 'pairwise') throw new Error('Out-of-sample prediction needs complete data: use mean replacement or casewise deletion.');
  const names = [...new Set(models.flatMap((m) => modelIndicators(m.spec)))];
  const prepared = prepareData(input.data, names, input.missing);
  checkSettings(ps, prepared.n);
  const ctx: CvContext = {
    n: prepared.n,
    rowIndex: prepared.rowIndex,
    names: prepared.names,
    columns: prepared.columns,
    models: models.map((m) => cvModel(m.spec, m.label, prepared.names)),
    settings: input.settings,
    ps,
    warnings: [],
  };
  return ctx;
}

/** Predictions of one repetition (every case is a holdout case exactly once). */
export interface RepPrediction {
  /** Per endogenous indicator: PLS-SEM, LM and naive (training mean) predictions, original metric. */
  pls: Float64Array[];
  lm: Float64Array[];
  naive: Float64Array[];
  /** Per endogenous construct: predicted and holdout ("actual") scores in the training metric. */
  lv: Float64Array[];
  lvActual: Float64Array[];
}

/** OLS with intercept on the training rows; returns [intercept, slopes...] for each target column. */
function lmCoefficients(X: Float64Array[], targets: Float64Array[], rows: Int32Array): number[][] {
  const q = X.length + 1;
  const A: number[][] = Array.from({ length: q }, () => new Array(q).fill(0));
  const b: number[][] = targets.map(() => new Array(q).fill(0));
  const xi = new Array(q).fill(1);
  for (const i of rows) {
    for (let a = 1; a < q; a++) xi[a] = X[a - 1][i];
    for (let a = 0; a < q; a++) {
      const va = xi[a];
      for (let c = a; c < q; c++) A[a][c] += va * xi[c];
      for (let t = 0; t < targets.length; t++) b[t][a] += va * targets[t][i];
    }
  }
  for (let a = 0; a < q; a++) for (let c = 0; c < a; c++) A[a][c] = A[c][a];
  return b.map((rhs) => {
    const beta = solve(A, rhs);
    if (beta.some((v) => !Number.isFinite(v))) throw new Error('LM benchmark: the indicators of the exogenous constructs are perfectly collinear in a training fold.');
    return beta;
  });
}

function predictModel(ctx: CvContext, m: CvModel, fold: Int32Array): RepPrediction {
  const { n, ps } = ctx;
  const { core } = m;
  const X = m.cols.map((c) => ctx.columns[c]);
  const out: RepPrediction = {
    pls: m.endoInd.map(() => new Float64Array(n)),
    lm: m.endoInd.map(() => new Float64Array(n)),
    naive: m.endoInd.map(() => new Float64Array(n)),
    lv: m.endo.map(() => new Float64Array(n)),
    lvActual: m.endo.map(() => new Float64Array(n)),
  };
  for (let f = 0; f < ps.folds; f++) {
    const train: number[] = [];
    const hold: number[] = [];
    for (let i = 0; i < n; i++) (fold[i] === f ? hold : train).push(i);
    const trainRows = Int32Array.from(train);
    const mo = completeMoments(X, trainRows);
    mo.sds.forEach((s, k) => {
      if (!(s > 0)) throw new Error(`Indicator "${core.indicatorNames[k]}" has zero variance in a training fold.`);
    });
    const est = estimateFromCorrelation(mo.S, train.length, core, ctx.settings);
    const W = est.pls.weights;
    const SW = est.lv.SW;
    const { B, total } = est.structural;
    // holdout construct scores with training standardization and weights
    const eta = core.blocks.map((blk, j) => {
      const y = new Float64Array(hold.length);
      blk.forEach((k, pos) => {
        const w = W[j][pos] / mo.sds[k];
        const mk = mo.means[k];
        const col = X[k];
        for (let h = 0; h < hold.length; h++) y[h] += w * (col[hold[h]] - mk);
      });
      return y;
    });
    const etaHat = m.endo.map((j) => {
      const y = new Float64Array(hold.length);
      const src = ps.approach === 'earliestAntecedents' ? m.exo.map((e) => [e, total[e][j]] as const) : core.pred[j].map((p) => [p, B[p][j]] as const);
      for (const [i, c] of src) if (c !== 0) for (let h = 0; h < hold.length; h++) y[h] += c * eta[i][h];
      return y;
    });
    m.endo.forEach((j, e) => {
      for (let h = 0; h < hold.length; h++) {
        out.lv[e][hold[h]] = etaHat[e][h];
        out.lvActual[e][hold[h]] = eta[j][h];
      }
    });
    const lmBeta = lmCoefficients(
      m.exoInd.map((k) => X[k]),
      m.endoInd.map((ei) => X[ei.k]),
      trainRows,
    );
    m.endoInd.forEach((ei, t) => {
      const e = m.endo.indexOf(ei.j);
      const lam = SW[ei.k][ei.j];
      const sd = mo.sds[ei.k];
      const mean = mo.means[ei.k];
      const beta = lmBeta[t];
      for (let h = 0; h < hold.length; h++) {
        const i = hold[h];
        out.pls[t][i] = lam * etaHat[e][h] * sd + mean;
        out.naive[t][i] = mean;
        let v = beta[0];
        m.exoInd.forEach((k, a) => (v += beta[a + 1] * X[k][i]));
        out.lm[t][i] = v;
      }
    });
  }
  return out;
}

/** Predictions of all models in repetition r (the same folds for every model). */
export function cvRepetition(ctx: CvContext, r: number): RepPrediction[] {
  const fold = foldAssignment(ctx.n, ctx.ps.folds, ctx.ps.seed, r);
  return ctx.models.map((m) => predictModel(ctx, m, fold));
}

// ---------------------------------------------------------------- PLSpredict

export interface ErrorMetrics {
  rmse: number;
  mae: number;
  /** Mean absolute percentage error (cases with a non-zero actual value). */
  mape: number;
}

export interface PredictIndicatorSummary {
  name: string;
  construct: string;
  q2: number;
  pls: ErrorMetrics;
  lm: ErrorMetrics;
}

export interface PredictConstructSummary {
  name: string;
  q2: number;
  rmse: number;
  mae: number;
}

export interface PredictResult {
  settings: PredictSettings;
  n: number;
  /** Case labels (original row numbers, 1-based). */
  cases: string[];
  model: string;
  indicators: PredictIndicatorSummary[];
  constructs: PredictConstructSummary[];
  /** Per endogenous indicator: actual values and predictions averaged over the repetitions. */
  actual: Float64Array[];
  plsPredictions: Float64Array[];
  lmPredictions: Float64Array[];
  /** Per endogenous construct: holdout scores and predicted scores averaged over the repetitions. */
  lvActual: Float64Array[];
  lvPredictions: Float64Array[];
  warnings: string[];
}

function errorMetrics(y: ArrayLike<number>, yhat: ArrayLike<number>): ErrorMetrics & { sse: number } {
  let sse = 0;
  let sae = 0;
  let sape = 0;
  let nPct = 0;
  for (let i = 0; i < y.length; i++) {
    const e = y[i] - yhat[i];
    sse += e * e;
    sae += Math.abs(e);
    if (y[i] !== 0) {
      sape += Math.abs(e / y[i]);
      nPct++;
    }
  }
  return { sse, rmse: Math.sqrt(sse / y.length), mae: sae / y.length, mape: nPct ? (100 * sape) / nPct : NaN };
}

function sse(y: ArrayLike<number>, yhat: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += (y[i] - yhat[i]) ** 2;
  return s;
}

/** Collects the repetitions of one model and summarizes them. */
export class PredictAccumulator {
  private reps = 0;
  private sums: { pls: Float64Array[]; lm: Float64Array[]; naive: Float64Array[]; lv: Float64Array[]; lvActual: Float64Array[] };
  private metricSums: { q2: number[]; pls: ErrorMetrics[]; lm: ErrorMetrics[]; lvQ2: number[]; lvRmse: number[]; lvMae: number[] };

  constructor(
    private ctx: CvContext,
    private modelIndex = 0,
  ) {
    const m = ctx.models[modelIndex];
    const z = (k: number) => Array.from({ length: k }, () => new Float64Array(ctx.n));
    this.sums = { pls: z(m.endoInd.length), lm: z(m.endoInd.length), naive: z(m.endoInd.length), lv: z(m.endo.length), lvActual: z(m.endo.length) };
    const zm = () => ({ rmse: 0, mae: 0, mape: 0 });
    this.metricSums = {
      q2: new Array(m.endoInd.length).fill(0),
      pls: m.endoInd.map(zm),
      lm: m.endoInd.map(zm),
      lvQ2: new Array(m.endo.length).fill(0),
      lvRmse: new Array(m.endo.length).fill(0),
      lvMae: new Array(m.endo.length).fill(0),
    };
  }

  add(rep: RepPrediction): void {
    const m = this.ctx.models[this.modelIndex];
    const X = m.cols.map((c) => this.ctx.columns[c]);
    const addTo = (dst: Float64Array[], src: Float64Array[]) => dst.forEach((d, t) => src[t].forEach((v, i) => (d[i] += v)));
    addTo(this.sums.pls, rep.pls);
    addTo(this.sums.lm, rep.lm);
    addTo(this.sums.naive, rep.naive);
    addTo(this.sums.lv, rep.lv);
    addTo(this.sums.lvActual, rep.lvActual);
    // per-repetition metrics (used by the 'metrics' aggregation)
    const ms = this.metricSums;
    m.endoInd.forEach((ei, t) => {
      const y = X[ei.k];
      const p = errorMetrics(y, rep.pls[t]);
      const l = errorMetrics(y, rep.lm[t]);
      ms.q2[t] += 1 - p.sse / sse(y, rep.naive[t]);
      ms.pls[t].rmse += p.rmse;
      ms.pls[t].mae += p.mae;
      ms.pls[t].mape += p.mape;
      ms.lm[t].rmse += l.rmse;
      ms.lm[t].mae += l.mae;
      ms.lm[t].mape += l.mape;
    });
    m.endo.forEach((_, e) => {
      const em = errorMetrics(rep.lvActual[e], rep.lv[e]);
      ms.lvQ2[e] += 1 - em.sse / sse(rep.lvActual[e], new Float64Array(this.ctx.n));
      ms.lvRmse[e] += em.rmse;
      ms.lvMae[e] += em.mae;
    });
    this.reps++;
  }

  result(): PredictResult {
    const { ctx } = this;
    const m = ctx.models[this.modelIndex];
    const R = this.reps;
    const X = m.cols.map((c) => ctx.columns[c]);
    const avg = (a: Float64Array[]) => a.map((v) => Float64Array.from(v, (x) => x / R));
    const pls = avg(this.sums.pls);
    const lm = avg(this.sums.lm);
    const naive = avg(this.sums.naive);
    const lv = avg(this.sums.lv);
    const lvActual = avg(this.sums.lvActual);
    const byPred = ctx.ps.aggregation === 'predictions';
    const ms = this.metricSums;
    const indicators = m.endoInd.map((ei, t) => {
      const y = X[ei.k];
      if (byPred) {
        const p = errorMetrics(y, pls[t]);
        const l = errorMetrics(y, lm[t]);
        return { name: ei.name, construct: ei.construct, q2: 1 - p.sse / sse(y, naive[t]), pls: { rmse: p.rmse, mae: p.mae, mape: p.mape }, lm: { rmse: l.rmse, mae: l.mae, mape: l.mape } };
      }
      const d = (x: ErrorMetrics) => ({ rmse: x.rmse / R, mae: x.mae / R, mape: x.mape / R });
      return { name: ei.name, construct: ei.construct, q2: ms.q2[t] / R, pls: d(ms.pls[t]), lm: d(ms.lm[t]) };
    });
    const constructs = m.endo.map((j, e) => {
      if (byPred) {
        const em = errorMetrics(lvActual[e], lv[e]);
        return { name: m.core.names[j], q2: 1 - em.sse / sse(lvActual[e], new Float64Array(ctx.n)), rmse: em.rmse, mae: em.mae };
      }
      return { name: m.core.names[j], q2: ms.lvQ2[e] / R, rmse: ms.lvRmse[e] / R, mae: ms.lvMae[e] / R };
    });
    const warnings = [...ctx.warnings];
    const neg = indicators.filter((x) => !(x.q2 > 0)).map((x) => x.name);
    if (neg.length) warnings.push(`Q²predict ≤ 0 for ${neg.join(', ')}: the PLS-SEM predictions do not beat the training-sample mean.`);
    return {
      settings: ctx.ps,
      n: ctx.n,
      cases: Array.from(ctx.rowIndex, (i) => String(i + 1)),
      model: m.label,
      indicators,
      constructs,
      actual: m.endoInd.map((ei) => Float64Array.from(X[ei.k])),
      plsPredictions: pls,
      lmPredictions: lm,
      lvActual,
      lvPredictions: lv,
      warnings,
    };
  }
}

/** PLSpredict for one model (synchronous driver; the app runs the repetitions with progress updates). */
export function runPlsPredict(input: CvInput & { model: ModelSpec; label?: string }, ps: PredictSettings = DEFAULT_PREDICT_SETTINGS): PredictResult {
  const ctx = prepareCv(input, [{ spec: input.model, label: input.label ?? 'Model' }], ps);
  const acc = new PredictAccumulator(ctx);
  for (let r = 0; r < ps.repetitions; r++) acc.add(cvRepetition(ctx, r)[0]);
  return acc.result();
}

// ---------------------------------------------------------------- CVPAT

export interface CvpatRow {
  label: string;
  /** Average loss of the first and the second model / benchmark. */
  lossA: number;
  lossB: number;
  /** Mean of D_i = loss_A,i − loss_B,i. */
  diff: number;
  t: number;
  /** One-sided p value for H1: the first model has the smaller loss. */
  p: number;
  /** Two-sided p value. */
  pTwo: number;
}

export interface CvpatComparison {
  a: string;
  b: string;
  rows: CvpatRow[];
}

export interface CvpatResult {
  settings: PredictSettings;
  n: number;
  model: string;
  ia: CvpatComparison;
  lm: CvpatComparison;
  models?: CvpatComparison;
  warnings: string[];
}

/** Paired t test on case-wise loss differences (df = n − 1). */
export function lossTest(label: string, a: ArrayLike<number>, b: ArrayLike<number>): CvpatRow {
  const n = a.length;
  let ma = 0;
  let mb = 0;
  let md = 0;
  for (let i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
    md += a[i] - b[i];
  }
  ma /= n;
  mb /= n;
  md /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (a[i] - b[i] - md) ** 2;
  const sd = Math.sqrt(ss / (n - 1));
  const t = sd > 0 ? md / (sd / Math.sqrt(n)) : md === 0 ? 0 : md > 0 ? Infinity : -Infinity;
  return { label, lossA: ma, lossB: mb, diff: md, t, p: studentTCdf(t, n - 1), pTwo: Number.isFinite(t) ? studentTTwoTailedP(t, n - 1) : 0 };
}

interface LossGroup {
  label: string;
  /** Column indices into the model's endoInd. */
  members: number[];
}

function lossGroups(m: CvModel): LossGroup[] {
  return [
    { label: 'Overall', members: m.endoInd.map((_, t) => t) },
    ...m.endo.map((j) => ({ label: m.core.names[j], members: m.endoInd.map((ei, t) => (ei.j === j ? t : -1)).filter((t) => t >= 0) })),
  ];
}

/** Case-wise losses (mean squared error over the group's indicators), summed over repetitions. */
class LossSums {
  readonly sums: Float64Array[];
  constructor(
    readonly groups: LossGroup[],
    n: number,
  ) {
    this.sums = groups.map(() => new Float64Array(n));
  }
  add(actual: Float64Array[], pred: Float64Array[], indexOf: (member: number) => number): void {
    this.groups.forEach((g, gi) => {
      const s = this.sums[gi];
      for (const t of g.members) {
        const y = actual[t];
        const p = pred[indexOf(t)];
        for (let i = 0; i < s.length; i++) s[i] += (y[i] - p[i]) ** 2 / g.members.length;
      }
    });
  }
  mean(reps: number): Float64Array[] {
    return this.sums.map((s) => Float64Array.from(s, (v) => v / reps));
  }
}

/** CVPAT accumulator: PLS-SEM vs IA and LM; with two models also model A vs model B. */
export class CvpatAccumulator {
  private reps = 0;
  private pls: LossSums;
  private ia: LossSums;
  private lm: LossSums;
  private actual: Float64Array[];
  /** Model comparison: groups over the endogenous indicators both models predict. */
  private pairA?: LossSums;
  private pairB?: LossSums;
  private mapB?: number[];

  constructor(private ctx: CvContext) {
    const m = ctx.models[0];
    const groups = lossGroups(m);
    this.pls = new LossSums(groups, ctx.n);
    this.ia = new LossSums(groups, ctx.n);
    this.lm = new LossSums(groups, ctx.n);
    this.actual = m.endoInd.map((ei) => ctx.columns[m.cols[ei.k]]);
    const mb = ctx.models[1];
    if (mb) {
      // common endogenous indicators (same construct and indicator name)
      const key = (e: { construct: string; name: string }) => `${e.construct}|${e.name}`;
      const keysB = mb.endoInd.map(key);
      const common = m.endoInd.map((ei, t) => (keysB.includes(key(ei)) ? t : -1)).filter((t) => t >= 0);
      if (!common.length) throw new Error(`Models "${m.label}" and "${mb.label}" have no endogenous indicator in common.`);
      const constructs = [...new Set(common.map((t) => m.endoInd[t].construct))];
      const pg: LossGroup[] = [
        { label: 'Overall', members: common },
        ...constructs.map((c) => ({ label: c, members: common.filter((t) => m.endoInd[t].construct === c) })),
      ];
      this.pairA = new LossSums(pg, ctx.n);
      this.pairB = new LossSums(pg, ctx.n);
      this.mapB = m.endoInd.map((ei) => keysB.indexOf(key(ei)));
      const onlyA = m.endoInd.filter((ei) => !keysB.includes(key(ei))).map((ei) => ei.name);
      const onlyB = mb.endoInd.filter((ei) => !m.endoInd.some((x) => key(x) === key(ei))).map((ei) => ei.name);
      if (onlyA.length || onlyB.length)
        ctx.warnings.push(`The model comparison uses the ${common.length} endogenous indicators both models predict${onlyA.length ? `; only in "${m.label}": ${onlyA.join(', ')}` : ''}${onlyB.length ? `; only in "${mb.label}": ${onlyB.join(', ')}` : ''}.`);
    }
  }

  add(reps: RepPrediction[]): void {
    const a = reps[0];
    const id = (t: number) => t;
    this.pls.add(this.actual, a.pls, id);
    this.ia.add(this.actual, a.naive, id);
    this.lm.add(this.actual, a.lm, id);
    if (this.pairA && this.pairB && reps[1]) {
      this.pairA.add(this.actual, a.pls, id);
      const mapB = this.mapB!;
      this.pairB.add(this.actual, reps[1].pls, (t) => mapB[t]);
    }
    this.reps++;
  }

  result(): CvpatResult {
    const { ctx } = this;
    const m = ctx.models[0];
    const R = this.reps;
    const L = this.pls.mean(R);
    const compare = (b: LossSums, name: string): CvpatComparison => {
      const LB = b.mean(R);
      return { a: 'PLS-SEM', b: name, rows: this.pls.groups.map((g, gi) => lossTest(g.label, L[gi], LB[gi])) };
    };
    const out: CvpatResult = { settings: ctx.ps, n: ctx.n, model: m.label, ia: compare(this.ia, 'IA'), lm: compare(this.lm, 'LM'), warnings: [...ctx.warnings] };
    if (this.pairA && this.pairB) {
      const LA = this.pairA.mean(R);
      const LB = this.pairB.mean(R);
      out.models = { a: m.label, b: ctx.models[1].label, rows: this.pairA.groups.map((g, gi) => lossTest(g.label, LA[gi], LB[gi])) };
    }
    return out;
  }
}

/** CVPAT (synchronous driver). With `other`, model A (`model`) is also tested against model B. */
export function runCvpat(
  input: CvInput & { model: ModelSpec; label?: string; other?: ModelSpec; otherLabel?: string },
  ps: PredictSettings = DEFAULT_PREDICT_SETTINGS,
): CvpatResult {
  const models = [{ spec: input.model, label: input.label ?? 'Model A' }];
  if (input.other) models.push({ spec: input.other, label: input.otherLabel ?? 'Model B' });
  const ctx = prepareCv(input, models, ps);
  const acc = new CvpatAccumulator(ctx);
  for (let r = 0; r < ps.repetitions; r++) acc.add(cvRepetition(ctx, r));
  return acc.result();
}
