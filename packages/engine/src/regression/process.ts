/**
 * PROCESS-style path analysis (Hayes 2022, PROCESS v4): OLS regressions of every outcome,
 * tests of the highest-order interactions, conditional effects of focal predictors at moderator
 * values (16th/50th/84th percentiles or mean ± 1 SD; both values of a dichotomous moderator),
 * direct and indirect effects, conditional indirect effects, indices of (partial, moderated)
 * moderated mediation, completely standardized indirect effects and percentile / bias-corrected
 * bootstrap confidence intervals.
 *
 * Effects along a path are polynomials in the moderators: the effect of u on v is ∂ŷ_v/∂u, so a
 * product term X·W adds b·W to the effect of X, and a quadratic term X² adds 2b·X.
 */
import { quantile } from '../stats/descriptive';
import { normalCdf, normalQuantile, studentTQuantile, studentTTwoTailedP, fSf } from '../stats/distributions';
import { drawIndices } from '../bootstrap/bootstrap';
import { olsFit, type HcType } from './ols';
import { estimatePathModel, indirectPaths, pathOrder, totalEffectsOf, type PathEstimates, type PathModel } from './pathModel';

export type ModeratorValueRule = 'percentiles' | 'meanSd';
export type ProcessCi = 'percentile' | 'bc';

export interface ProcessSettings {
  moderatorValues: ModeratorValueRule;
  hc: HcType;
  /** 1 − confidence level. */
  alpha: number;
  bootstrap: number;
  ciMethod: ProcessCi;
  seed: number;
}

export const DEFAULT_PROCESS_SETTINGS: ProcessSettings = { moderatorValues: 'percentiles', hc: 'none', alpha: 0.05, bootstrap: 5000, ciMethod: 'percentile', seed: 1 };

/** Polynomial in moderator variables: key = sorted variable indices joined by ',' ('' = constant). */
export type Poly = Map<string, number>;

const keyOf = (idx: number[]) => [...idx].sort((a, b) => a - b).join(',');
const idxOf = (key: string) => (key === '' ? [] : key.split(',').map(Number));

function polyMul(p: Poly, q: Poly): Poly {
  const out: Poly = new Map();
  for (const [ka, va] of p)
    for (const [kb, vb] of q) {
      const k = keyOf([...idxOf(ka), ...idxOf(kb)]);
      out.set(k, (out.get(k) ?? 0) + va * vb);
    }
  return out;
}

export function polyEval(p: Poly, values: Map<number, number>): number {
  let s = 0;
  for (const [k, v] of p) {
    let term = v;
    for (const i of idxOf(k)) term *= values.get(i) ?? NaN;
    s += term;
  }
  return s;
}

/** Effect of u on v (derivative of the regression of v with respect to u). */
export function edgePoly(pm: PathModel, B: number[][], u: number, v: number): Poly {
  const p: Poly = new Map([['', pm.pred[v].includes(u) ? B[u][v] : 0]]);
  for (const t of pm.pred[v]) {
    const tv = pm.vars[t];
    if (tv.kind === 'standard') continue;
    const mult = tv.factors.filter((f) => f === u).length;
    if (!mult) continue;
    const rest = [...tv.factors];
    rest.splice(rest.indexOf(u), 1);
    const k = keyOf(rest);
    p.set(k, (p.get(k) ?? 0) + mult * B[t][v]);
  }
  return p;
}

export function pathPoly(pm: PathModel, B: number[][], path: number[]): Poly {
  let p: Poly = new Map([['', 1]]);
  for (let s = 0; s + 1 < path.length; s++) p = polyMul(p, edgePoly(pm, B, path[s], path[s + 1]));
  return p;
}

/** Structure of a polynomial (which monomials can be non-zero), from the model only. */
function polyShape(pm: PathModel, path: number[]): string[] {
  const ones = pm.vars.map(() => pm.vars.map(() => 1));
  return [...pathPoly(pm, ones, path).keys()].sort();
}

export interface ModeratorProbe {
  variable: number;
  values: number[];
  /** "16th percentile", "Mean", … */
  labels: string[];
  dichotomous: boolean;
}

export function moderatorProbe(pm: PathModel, v: number, rule: ModeratorValueRule): ModeratorProbe {
  const col = pm.columns[v];
  const distinct = [...new Set(Array.from(col))].sort((a, b) => a - b);
  if (distinct.length === 2) return { variable: v, values: distinct, labels: distinct.map((x) => `Value ${fmt(x)}`), dichotomous: true };
  if (rule === 'percentiles') {
    const s = Float64Array.from(col).sort();
    return { variable: v, values: [0.16, 0.5, 0.84].map((q) => quantile(s, q, true)), labels: ['16th percentile', '50th percentile', '84th percentile'], dichotomous: false };
  }
  const n = col.length;
  const m = col.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  return { variable: v, values: [m - sd, m, m + sd], labels: ['Mean − 1 SD', 'Mean', 'Mean + 1 SD'], dichotomous: false };
}

const fmt = (x: number) => (Math.abs(x - Math.round(x)) < 1e-9 ? String(Math.round(x)) : x.toFixed(3));

export type ProcessGroup = 'coef' | 'indirect' | 'totalIndirect' | 'total' | 'stdIndirect' | 'condIndirect' | 'index' | 'condIndex';

export interface ProcessQuantity {
  group: ProcessGroup;
  label: string;
  /** Outcome (for coefficients) or start/end of an effect. */
  from?: number;
  to?: number;
  path?: number[];
  /** Moderator values of a conditional quantity. */
  at?: { variable: number; value: number; label: string }[];
  value: (est: PathEstimates, sd: number[]) => number;
}

export interface InteractionTest {
  term: number;
  target: number;
  r2change: number;
  F: number;
  df1: number;
  df2: number;
  p: number;
}

export interface ConditionalEffectRow {
  at: { variable: number; value: number; label: string }[];
  effect: number;
  se: number;
  t: number;
  p: number;
  llci: number;
  ulci: number;
}

export interface ConditionalEffect {
  from: number;
  to: number;
  moderators: number[];
  rows: ConditionalEffectRow[];
}

export interface ProcessModelInfo {
  quantities: ProcessQuantity[];
  probes: Map<number, ModeratorProbe>;
  interactionTests: InteractionTest[];
  conditionalEffects: ConditionalEffect[];
  /** Unmoderated direct effects X -> Y of variables that also have indirect effects on Y. */
  directEffects: { from: number; to: number }[];
}

function combos(probes: ModeratorProbe[]): { variable: number; value: number; label: string }[][] {
  let out: { variable: number; value: number; label: string }[][] = [[]];
  for (const pr of probes) {
    const next: typeof out = [];
    for (const c of out) pr.values.forEach((v, i) => next.push([...c, { variable: pr.variable, value: v, label: pr.labels[i] }]));
    out = next;
  }
  return out;
}

const atLabel = (pm: PathModel, at: { variable: number; value: number }[]) => at.map((a) => `${pm.vars[a.variable].name} = ${a.value.toFixed(3)}`).join(', ');

/** Columns' standard deviations on a row subset. */
export function columnSds(pm: PathModel, rows?: ArrayLike<number>): number[] {
  return pm.columns.map((c) => {
    const n = rows ? rows.length : c.length;
    let s = 0;
    for (let i = 0; i < n; i++) s += c[rows ? rows[i] : i];
    const m = s / n;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += (c[rows ? rows[i] : i] - m) ** 2;
    return Math.sqrt(ss / (n - 1));
  });
}

/** Everything PROCESS reports besides the regression tables, with the bootstrap plan. */
export function processModel(pm: PathModel, est: PathEstimates, s: ProcessSettings): ProcessModelInfo {
  const names = pm.vars.map((v) => v.name);
  const quantities: ProcessQuantity[] = [];
  const probes = new Map<number, ModeratorProbe>();
  const probeOf = (v: number) => {
    let p = probes.get(v);
    if (!p) {
      p = moderatorProbe(pm, v, s.moderatorValues);
      probes.set(v, p);
    }
    return p;
  };
  // regression coefficients
  for (const eq of est.equations) {
    const y = eq.target;
    quantities.push({ group: 'coef', label: `${names[y]}: constant`, to: y, value: (e) => e.equations.find((q) => q.target === y)!.fit.coef[0] });
    eq.preds.forEach((a) => quantities.push({ group: 'coef', label: `${names[y]}: ${names[a]}`, from: a, to: y, value: (e) => e.B[a][y] }));
  }
  // tests of the highest-order interactions
  const interactionTests: InteractionTest[] = [];
  for (const eq of est.equations) {
    const terms = eq.preds.filter((a) => pm.vars[a].kind !== 'standard');
    // highest order: terms not contained in another term of the same equation
    const highest = terms.filter((t) => !terms.some((u) => u !== t && pm.vars[u].factors.length > pm.vars[t].factors.length && pm.vars[t].factors.every((f) => pm.vars[u].factors.includes(f))));
    for (const t of highest) {
      const reduced = eq.preds.filter((a) => a !== t);
      const r = olsFit(
        pm.columns[eq.target],
        reduced.map((a) => pm.columns[a]),
        { coefOnly: true },
      );
      const full = eq.fit;
      const dR2 = full.r2 - r.r2;
      const tIdx = eq.preds.indexOf(t) + 1;
      const F = s.hc === 'none' ? (dR2 * full.df2) / (1 - full.r2) : full.t[tIdx] ** 2;
      interactionTests.push({ term: t, target: eq.target, r2change: dR2, F, df1: 1, df2: full.df2, p: fSf(F, 1, full.df2) });
    }
  }
  // u is the focal predictor of v's moderation when it is the first factor of the highest-order term of v that contains it
  const isFocal = (u: number, v: number) => {
    const terms = pm.pred[v].filter((t) => pm.vars[t].kind !== 'standard' && pm.vars[t].factors.includes(u));
    if (!terms.length) return false;
    const top = Math.max(...terms.map((t) => pm.vars[t].factors.length));
    return terms.some((t) => pm.vars[t].factors.length === top && pm.vars[t].factors[0] === u);
  };
  // an edge u -> v is a moderator edge when u enters product terms of v only as a moderator
  const moderatorEdge = (u: number, v: number) => pm.pred[v].some((t) => pm.vars[t].kind !== 'standard' && pm.vars[t].factors.includes(u)) && !isFocal(u, v);
  // conditional (direct) effects of moderated edges
  const conditionalEffects: ConditionalEffect[] = [];
  for (const eq of est.equations) {
    const y = eq.target;
    for (const u of eq.preds) {
      if (pm.vars[u].kind !== 'standard') continue;
      const poly = edgePoly(pm, est.B, u, y);
      const mods = [...new Set([...poly.keys()].flatMap(idxOf))].sort((a, b) => a - b);
      if (!mods.length) continue;
      // only report effects of focal predictors (first factor) or quadratic terms
      if (!isFocal(u, y)) continue;
      const pr = mods.map(probeOf);
      const rows: ConditionalEffectRow[] = combos(pr).map((at) => {
        const vals = new Map(at.map((a) => [a.variable, a.value]));
        // gradient of the effect with respect to the equation's coefficients
        const g = new Array(eq.preds.length + 1).fill(0);
        g[eq.preds.indexOf(u) + 1] = 1;
        eq.preds.forEach((t, ti) => {
          const tv = pm.vars[t];
          if (tv.kind === 'standard') return;
          const mult = tv.factors.filter((f) => f === u).length;
          if (!mult) return;
          const rest = [...tv.factors];
          rest.splice(rest.indexOf(u), 1);
          g[ti + 1] += mult * rest.reduce((acc, f) => acc * (vals.get(f) ?? NaN), 1);
        });
        const C = eq.fit.cov;
        let effect = 0;
        eq.fit.coef.forEach((b, i) => (effect += g[i] * b));
        let v = 0;
        for (let i = 0; i < g.length; i++) for (let j = 0; j < g.length; j++) v += g[i] * C[i][j] * g[j];
        const se = Math.sqrt(v);
        const t = effect / se;
        const tq = studentTQuantile(1 - s.alpha / 2, eq.fit.df2);
        return { at, effect, se, t, p: studentTTwoTailedP(Math.abs(t), eq.fit.df2), llci: effect - tq * se, ulci: effect + tq * se };
      });
      conditionalEffects.push({ from: u, to: y, moderators: mods, rows });
    }
  }
  // indirect effects
  const paths = indirectPaths(pm).filter((p) => pm.vars[p[0]].kind === 'standard' && !p.slice(1).some((v, i) => moderatorEdge(p[i], v)));
  const byPair = new Map<string, number[][]>();
  for (const p of paths) {
    const k = `${p[0]},${p[p.length - 1]}`;
    byPair.set(k, [...(byPair.get(k) ?? []), p]);
  }
  const order = pathOrder(pm);
  const directEffects: { from: number; to: number }[] = [];
  for (const [k, list] of byPair) {
    const [x, y] = k.split(',').map(Number);
    const shapes = list.map((p) => polyShape(pm, p));
    const allUnconditional = shapes.every((sh) => sh.length === 1 && sh[0] === '');
    const directShape = [...edgePoly(pm, pm.vars.map(() => pm.vars.map(() => 1)), x, y).keys()];
    const directUnconditional = directShape.length === 1;
    if (pm.pred[y].includes(x) && directUnconditional) directEffects.push({ from: x, to: y });
    list.forEach((path, pi) => {
      const label = path.map((i) => names[i]).join(' -> ');
      const shape = shapes[pi];
      if (shape.length === 1 && shape[0] === '') {
        quantities.push({ group: 'indirect', label, from: x, to: y, path, value: (e) => pathPoly(pm, e.B, path).get('') ?? 0 });
        quantities.push({ group: 'stdIndirect', label, from: x, to: y, path, value: (e, sd) => ((pathPoly(pm, e.B, path).get('') ?? 0) * sd[x]) / sd[y] });
        return;
      }
      const mods = [...new Set(shape.flatMap(idxOf))].sort((a, b) => a - b);
      for (const at of combos(mods.map(probeOf))) {
        const vals = new Map(at.map((a) => [a.variable, a.value]));
        quantities.push({ group: 'condIndirect', label: `${label} | ${atLabel(pm, at)}`, from: x, to: y, path, at, value: (e) => polyEval(pathPoly(pm, e.B, path), vals) });
      }
      // indices of moderated mediation
      const degrees = shape.map((k2) => idxOf(k2));
      const linear = degrees.every((d) => d.length <= 1);
      if (linear) {
        const ms = shape.filter((k2) => k2 !== '').map(Number);
        for (const m of ms)
          quantities.push({
            group: 'index',
            label: `${ms.length === 1 ? 'Index of moderated mediation' : 'Index of partial moderated mediation'} (${names[m]}): ${label}`,
            from: x,
            to: y,
            path,
            at: [{ variable: m, value: NaN, label: names[m] }],
            value: (e) => pathPoly(pm, e.B, path).get(String(m)) ?? 0,
          });
      } else {
        const squares = degrees.some((d) => d.length >= 2 && new Set(d).size < d.length);
        const cubic = degrees.some((d) => d.length > 2);
        const pair = degrees.find((d) => d.length === 2);
        if (!squares && !cubic && pair && degrees.filter((d) => d.length === 2).length === 1) {
          const [w, z] = pair;
          const key = keyOf(pair);
          quantities.push({ group: 'index', label: `Index of moderated moderated mediation (${names[w]} × ${names[z]}): ${label}`, from: x, to: y, path, value: (e) => pathPoly(pm, e.B, path).get(key) ?? 0 });
          // conditional indices of moderated mediation by w at values of z
          for (const [m, other] of [
            [w, z],
            [z, w],
          ] as [number, number][]) {
            const pr = probeOf(other);
            pr.values.forEach((val, vi) =>
              quantities.push({
                group: 'condIndex',
                label: `Index of conditional moderated mediation by ${names[m]} | ${names[other]} = ${val.toFixed(3)}: ${label}`,
                from: x,
                to: y,
                path,
                at: [{ variable: other, value: val, label: pr.labels[vi] }],
                value: (e) => {
                  const pp = pathPoly(pm, e.B, path);
                  return (pp.get(String(m)) ?? 0) + (pp.get(key) ?? 0) * val;
                },
              }),
            );
          }
        }
      }
    });
    if (allUnconditional) {
      if (list.length > 1)
        quantities.push({ group: 'totalIndirect', label: `${names[x]} -> ${names[y]}`, from: x, to: y, value: (e) => list.reduce((acc, p) => acc + (pathPoly(pm, e.B, p).get('') ?? 0), 0) });
      if (directUnconditional)
        quantities.push({ group: 'total', label: `${names[x]} -> ${names[y]}`, from: x, to: y, value: (e) => totalEffectsOf(e.B, order)[x][y] });
    }
  }
  return { quantities, probes, interactionTests, conditionalEffects, directEffects };
}

export interface ProcessBootstrap {
  B: number;
  Q: number;
  values: Float64Array;
  failed: number;
}

/** Bootstrap samples [from, to) of all quantities (row-major B × Q). */
export function runProcessSamples(pm: PathModel, info: ProcessModelInfo, seed: number, from: number, to: number, values: Float64Array): number {
  const Q = info.quantities.length;
  const n = pm.n;
  const idx = new Int32Array(n);
  let failed = 0;
  for (let b = from; b < to; b++) {
    drawIndices(seed, b, n, idx);
    try {
      const e = estimatePathModel(pm, { rows: idx, coefOnly: true });
      const sd = columnSds(pm, idx);
      for (let q = 0; q < Q; q++) values[b * Q + q] = info.quantities[q].value(e, sd);
    } catch {
      failed++;
      for (let q = 0; q < Q; q++) values[b * Q + q] = NaN;
    }
  }
  return failed;
}

export interface BootInterval {
  original: number;
  mean: number;
  se: number;
  low: number;
  high: number;
  valid: number;
}

/**
 * PROCESS bootstrap interval. Percentile: the sorted estimates at positions trunc(B·α/2) and
 * trunc(B·(1 − α/2)) + 1 (1-based); bias-corrected: the same positions at the adjusted levels.
 */
export function processInterval(samples: number[], original: number, alpha: number, method: ProcessCi): BootInterval {
  const v = Float64Array.from(samples.filter(Number.isFinite)).sort();
  const B = v.length;
  if (B < 2) return { original, mean: NaN, se: NaN, low: NaN, high: NaN, valid: B };
  let m = 0;
  for (const x of v) m += x;
  m /= B;
  let ss = 0;
  for (const x of v) ss += (x - m) ** 2;
  let lo = alpha / 2;
  let hi = 1 - alpha / 2;
  if (method === 'bc') {
    let below = 0;
    for (const x of v) if (x < original) below++;
    const z0 = normalQuantile(below / B);
    if (Number.isFinite(z0)) {
      lo = normalCdf(2 * z0 + normalQuantile(alpha / 2));
      hi = normalCdf(2 * z0 + normalQuantile(1 - alpha / 2));
    }
  }
  const at = (pos: number) => v[Math.min(B, Math.max(1, pos)) - 1];
  return { original, mean: m, se: Math.sqrt(ss / (B - 1)), low: at(Math.trunc(B * lo)), high: at(Math.trunc(B * hi) + 1), valid: B };
}
