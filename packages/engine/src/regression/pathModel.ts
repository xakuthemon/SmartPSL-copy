/**
 * Observed-variable path models for regression and PROCESS models: every construct is scored with
 * equal weights (mean of its indicators), the scores are optionally mean-centered or standardized,
 * effect terms are products (squares) of the transformed scores, and every endogenous construct is
 * regressed on its predecessors by OLS.
 */
import { prepareData, type DataSource, type MissingTreatment, type PreparedData } from '../data/prepare';
import { isTerm, kindOf, topologicalOrder, type ModelSpec } from '../model/model';
import { olsFit, type HcType, type OlsResult } from './ols';

export type ScoreMetric = 'unstandardized' | 'meanCentered' | 'standardized';
export type CompositeScore = 'mean' | 'sum';

export interface PathVar {
  name: string;
  kind: 'standard' | 'interaction' | 'quadratic';
  /** Effect terms: indices of the constituent variables (focal predictor first). */
  factors: number[];
  indicators: string[];
  /** Created automatically (lower-order product of a three-way interaction). */
  auto?: boolean;
}

export interface PathModel {
  vars: PathVar[];
  /** Predecessors of every variable. */
  pred: number[][];
  /** Endogenous variables in topological order. */
  endogenous: number[];
  /** Score columns used in the regressions (transformed; terms built from the transformed scores). */
  columns: Float64Array[];
  /** Untransformed composite scores of the standard constructs (terms: the product of the untransformed scores). */
  rawScores: Float64Array[];
  n: number;
  prepared: PreparedData;
  metric: ScoreMetric;
  composite: CompositeScore;
  notes: string[];
}

export interface PathModelInput {
  data: DataSource;
  model: ModelSpec;
  missing: MissingTreatment;
  metric?: ScoreMetric;
  composite?: CompositeScore;
}

function meanSd(c: Float64Array): { mean: number; sd: number } {
  const n = c.length;
  let s = 0;
  for (let i = 0; i < n; i++) s += c[i];
  const m = s / n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (c[i] - m) ** 2;
  return { mean: m, sd: Math.sqrt(ss / (n - 1)) };
}

export function buildPathModel(input: PathModelInput): PathModel {
  const { model } = input;
  const metric = input.metric ?? 'unstandardized';
  const composite = input.composite ?? 'mean';
  if (input.missing === 'pairwise') throw new Error('Pairwise deletion is not available for regression models; use mean replacement or casewise deletion.');
  for (const c of model.constructs) if (kindOf(c) === 'hoc') throw new Error(`Higher-order construct "${c.name}": higher-order constructs are only available in PLS-SEM models.`);
  const notes: string[] = [];
  const order = topologicalOrder(model);
  const byName = new Map(model.constructs.map((c) => [c.name, c]));
  const vars: PathVar[] = [];
  const index = new Map<string, number>();
  const addVar = (v: PathVar) => {
    index.set(v.name, vars.length);
    vars.push(v);
    return vars.length - 1;
  };
  // standard constructs first (model order), then terms
  for (const c of model.constructs) if (kindOf(c) === 'standard') addVar({ name: c.name, kind: 'standard', factors: [], indicators: [...c.indicators] });
  for (const c of model.constructs)
    if (isTerm(c)) {
      const factors = (c.factors ?? []).map((f) => {
        const k = index.get(f);
        if (k === undefined) throw new Error(`"${c.name}" refers to the unknown construct "${f}".`);
        return k;
      });
      addVar({ name: c.name, kind: c.kind === 'quadratic' ? 'quadratic' : 'interaction', factors: c.kind === 'quadratic' ? [factors[0], factors[0]] : factors, indicators: [] });
    }
  const edges = new Set<string>();
  const pred: number[][] = vars.map(() => []);
  const addEdge = (a: number, b: number) => {
    const key = `${a},${b}`;
    if (a === b || edges.has(key)) return false;
    edges.add(key);
    pred[b].push(a);
    return true;
  };
  for (const p of model.paths) {
    const a = index.get(p.from);
    const b = index.get(p.to);
    if (a === undefined || b === undefined) continue;
    addEdge(a, b);
  }
  // lower-order terms required by product terms
  const termTargets = (t: number) => vars.map((_, b) => b).filter((b) => pred[b].includes(t));
  const nTerms = vars.length;
  for (let t = 0; t < nTerms; t++) {
    const v = vars[t];
    if (v.kind === 'standard') continue;
    for (const y of termTargets(t)) {
      const distinct = [...new Set(v.factors)];
      for (const f of distinct)
        if (addEdge(f, y)) notes.push(`The main effect ${vars[f].name} -> ${vars[y].name} of "${v.name}" was added to the regression of ${vars[y].name}.`);
      if (v.kind === 'interaction' && v.factors.length === 3) {
        const [a, b, c] = v.factors;
        for (const pair of [
          [a, b],
          [a, c],
          [b, c],
        ]) {
          const existing = vars.findIndex((w) => w.kind === 'interaction' && w.factors.length === 2 && w.factors.includes(pair[0]) && w.factors.includes(pair[1]));
          let k = existing;
          if (k < 0) {
            k = addVar({ name: `${vars[pair[0]].name} x ${vars[pair[1]].name}`, kind: 'interaction', factors: pair, indicators: [], auto: true });
            pred.push([]);
          }
          if (addEdge(k, y)) notes.push(`The lower-order interaction ${vars[k].name} -> ${vars[y].name} of the three-way interaction "${v.name}" was added.`);
        }
      }
    }
  }
  // order the predecessors as in the model's variable order for stable output
  for (const p of pred) p.sort((a, b) => a - b);
  const standardIdx = vars.map((v, i) => (v.kind === 'standard' ? i : -1)).filter((i) => i >= 0);
  for (const i of standardIdx) if (vars[i].indicators.length === 0) throw new Error(`Construct "${vars[i].name}" has no indicators.`);
  const indicators: string[] = [];
  for (const i of standardIdx) for (const x of vars[i].indicators) if (!indicators.includes(x)) indicators.push(x);
  const prepared = prepareData(input.data, indicators, input.missing);
  const n = prepared.n;
  const rawScores: Float64Array[] = vars.map(() => new Float64Array(0));
  const columns: Float64Array[] = vars.map(() => new Float64Array(0));
  for (const i of standardIdx) {
    const cols = vars[i].indicators.map((x) => prepared.columns[prepared.names.indexOf(x)]);
    const s = new Float64Array(n);
    for (const c of cols) for (let r = 0; r < n; r++) s[r] += c[r];
    if (composite === 'mean') for (let r = 0; r < n; r++) s[r] /= cols.length;
    rawScores[i] = s;
    const { mean, sd } = meanSd(s);
    columns[i] = metric === 'unstandardized' ? s : metric === 'meanCentered' ? Float64Array.from(s, (v) => v - mean) : Float64Array.from(s, (v) => (v - mean) / sd);
    if (metric === 'standardized' && !(sd > 0)) throw new Error(`Construct "${vars[i].name}" has zero variance.`);
  }
  vars.forEach((v, i) => {
    if (v.kind === 'standard') return;
    const prod = (src: Float64Array[]) => {
      const out = new Float64Array(n).fill(1);
      for (const f of v.factors) for (let r = 0; r < n; r++) out[r] *= src[f][r];
      return out;
    };
    columns[i] = prod(columns);
    rawScores[i] = prod(rawScores);
  });
  // topological order of all variables (auto terms are exogenous)
  const names = vars.map((v) => v.name);
  const topo = topologicalOrder({
    constructs: names.map((nm) => ({ name: nm, mode: 'A' as const, indicators: [] })),
    paths: pred.flatMap((ps, b) => ps.map((a) => ({ from: names[a], to: names[b] }))),
  }).map((nm) => names.indexOf(nm));
  void order;
  void byName;
  const endogenous = topo.filter((i) => pred[i].length > 0);
  for (const y of endogenous) if (vars[y].kind !== 'standard') throw new Error(`Effect term "${vars[y].name}" cannot have incoming paths.`);
  return { vars, pred, endogenous, columns, rawScores, n, prepared, metric, composite, notes };
}

export interface PathEquation {
  target: number;
  preds: number[];
  fit: OlsResult;
}

export interface PathEstimates {
  equations: PathEquation[];
  /** Unstandardized coefficients B[from][to] (0 when no path). */
  B: number[][];
  /** Standardized coefficients. */
  Bstd: number[][];
  r2: number[];
  r2adj: number[];
}

export interface PathEstimateOptions {
  rows?: ArrayLike<number>;
  hc?: HcType;
  alpha?: number;
  coefOnly?: boolean;
}

export function estimatePathModel(pm: PathModel, o: PathEstimateOptions = {}): PathEstimates {
  const V = pm.vars.length;
  const B = Array.from({ length: V }, () => new Array(V).fill(0));
  const Bstd = Array.from({ length: V }, () => new Array(V).fill(0));
  const r2 = new Array(V).fill(NaN);
  const r2adj = new Array(V).fill(NaN);
  const equations: PathEquation[] = pm.endogenous.map((y) => {
    const preds = pm.pred[y];
    const fit = olsFit(
      pm.columns[y],
      preds.map((a) => pm.columns[a]),
      { rows: o.rows, hc: o.hc, alpha: o.alpha, coefOnly: o.coefOnly },
    );
    preds.forEach((a, t) => {
      B[a][y] = fit.coef[t + 1];
      Bstd[a][y] = fit.beta[t];
    });
    r2[y] = fit.r2;
    r2adj[y] = fit.r2adj;
    return { target: y, preds, fit };
  });
  return { equations, B, Bstd, r2, r2adj };
}

/** All simple directed paths (≥ 2 edges) between variables, standard variables only in the middle. */
export function indirectPaths(pm: PathModel): number[][] {
  const V = pm.vars.length;
  const succ: number[][] = Array.from({ length: V }, () => []);
  pm.pred.forEach((ps, b) => ps.forEach((a) => succ[a].push(b)));
  const out: number[][] = [];
  const walk = (path: number[]) => {
    const last = path[path.length - 1];
    for (const nx of succ[last]) {
      if (path.includes(nx)) continue;
      const np = [...path, nx];
      if (np.length >= 3) out.push(np);
      if (pm.vars[nx].kind === 'standard') walk(np);
    }
  };
  for (let s = 0; s < V; s++) if (pm.vars[s].kind === 'standard') walk([s]);
  return out;
}

/** Total effects T = (I − B)^-1 − I for a recursive coefficient matrix (computed by path sums). */
export function totalEffectsOf(B: number[][], order: number[]): number[][] {
  const V = B.length;
  const T = Array.from({ length: V }, () => new Array(V).fill(0));
  // process targets in topological order: T[a][y] = B[a][y] + Σ_m T[a][m]·B[m][y]
  for (const y of order)
    for (let a = 0; a < V; a++) {
      let s = B[a][y];
      for (let m = 0; m < V; m++) if (m !== a && B[m][y] !== 0 && T[a][m] !== 0) s += T[a][m] * B[m][y];
      T[a][y] = s;
    }
  return T;
}

/** Topological order of all variables of a path model. */
export function pathOrder(pm: PathModel): number[] {
  const V = pm.vars.length;
  const indeg = pm.pred.map((p) => p.length);
  const succ: number[][] = Array.from({ length: V }, () => []);
  pm.pred.forEach((ps, b) => ps.forEach((a) => succ[a].push(b)));
  const ready = indeg.map((d, i) => (d === 0 ? i : -1)).filter((i) => i >= 0);
  const out: number[] = [];
  while (ready.length) {
    const x = ready.shift()!;
    out.push(x);
    for (const y of succ[x]) if (--indeg[y] === 0) ready.push(y);
  }
  return out;
}
