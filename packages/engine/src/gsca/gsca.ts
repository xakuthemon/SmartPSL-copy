/**
 * Generalized structured component analysis (Hwang & Takane 2004).
 *
 * Model: ZV = ZWA + E with V = [I_R | W] (identity columns of the reflective indicators, then the
 * component weights) and A = [C | B] (loadings, path coefficients). The alternating least squares
 * algorithm minimizes SS(ZV − ZWA) subject to unit-variance components, alternating
 *   (1) A given W: least squares regressions of every output column on its free components;
 *   (2) W given A: one block at a time, w_p = S_pp⁻¹ S_p·(V⁽⁻ᵖ⁾ − W⁽⁻ᵖ⁾A)β / β'β with β = a_p − e_p,
 *       rescaled to unit variance.
 * Everything is computed on the indicator correlation matrix S, so results do not depend on n.
 */
import { completeMoments, prepareData, type DataSource, type MissingTreatment, type PreparedData } from '../data/prepare';
import { solve, type Mat } from '../linalg';
import { isTerm, kindOf, modelIndicators, type ModelSpec } from '../model/model';
import { buildCoreModel, type CoreModel } from '../pls/core';
import { fitIndices, impliedIndicatorCorrelation } from '../pls/quality';
import { impliedConstructCorrelations, specificIndirectEffects, totalEffects, type SpecificIndirectEffect } from '../pls/structural';

export interface GscaSettings {
  maxIterations: number;
  /** Stop when the sum of absolute weight changes is below 10^-x. */
  stopExponent: number;
}

export const DEFAULT_GSCA_SETTINGS: GscaSettings = { maxIterations: 3000, stopExponent: 7 };

export interface GscaEstimates {
  core: CoreModel;
  S: Mat;
  n: number;
  /** Weights per block (unit-variance components). */
  weights: number[][];
  /** Loadings per block (NaN for formative indicators). */
  loadings: number[][];
  /** Indicator–component correlations (cross-loadings), p × J. */
  SW: Mat;
  /** Path coefficients B[from][to]. */
  B: Mat;
  /** Component correlation matrix. */
  Phi: Mat;
  r2: number[];
  r2adj: number[];
  total: Mat;
  totalIndirect: Mat;
  specific: SpecificIndirectEffect[];
  fit: number;
  afit: number;
  fitM: number;
  fitS: number;
  gfi: number;
  srmr: number;
  /** Free parameters (weights + loadings + paths). */
  parameters: number;
  iterations: number;
  converged: boolean;
  history: number[];
}

interface Layout {
  /** Reflective (indicator, block) output columns: indicator index and predicting components. */
  meas: { k: number; comps: number[] }[];
  endo: number[];
}

function layout(core: CoreModel): Layout {
  const meas: { k: number; comps: number[] }[] = [];
  core.blocks.forEach((b, j) => {
    if (core.modes[j] !== 'A') return;
    for (const k of b) {
      const m = meas.find((x) => x.k === k);
      if (m) m.comps.push(j);
      else meas.push({ k, comps: [j] });
    }
  });
  return { meas, endo: core.names.map((_, j) => j).filter((j) => core.pred[j].length > 0) };
}

/** S·W for block weights (p × J). */
function sw(S: Mat, core: CoreModel, W: number[][]): Mat {
  return S.map((row) => core.blocks.map((b, j) => b.reduce((s, k, t) => s + row[k] * W[j][t], 0)));
}

export function gscaFromCorrelation(S: Mat, n: number, core: CoreModel, settings: GscaSettings = DEFAULT_GSCA_SETTINGS, recordHistory = false): GscaEstimates {
  const J = core.J;
  const p = core.p;
  const L = layout(core);
  const R = L.meas.length;
  const Tcols = R + J;
  // weights: +1, normalized
  const normalize = (j: number, w: number[]) => {
    const b = core.blocks[j];
    let v = 0;
    for (let a = 0; a < b.length; a++) for (let c = 0; c < b.length; c++) v += w[a] * S[b[a]][b[c]] * w[c];
    const f = 1 / Math.sqrt(v);
    return w.map((x) => x * f);
  };
  let W: number[][] = core.blocks.map((b, j) => normalize(j, b.map(() => 1)));
  // A: J × Tcols, free pattern
  const free: boolean[][] = Array.from({ length: J }, () => new Array(Tcols).fill(false));
  L.meas.forEach((m, t) => m.comps.forEach((j) => (free[j][t] = true)));
  for (const q of L.endo) for (const a of core.pred[q]) free[a][R + q] = true;
  let A: Mat = Array.from({ length: J }, () => new Array(Tcols).fill(0));
  /** Full p-vector of block weights of component j. */
  const wFull = (Wb: number[][], j: number) => {
    const v = new Array(p).fill(0);
    core.blocks[j].forEach((k, t) => (v[k] += Wb[j][t]));
    return v;
  };
  const stepA = () => {
    const SWm = sw(S, core, W); // p × J
    const Phi = core.blocks.map((_, a) => core.blocks.map((__, c) => wFull(W, a).reduce((s, x, k) => s + x * SWm[k][c], 0)));
    const out: Mat = Array.from({ length: J }, () => new Array(Tcols).fill(0));
    for (let t = 0; t < Tcols; t++) {
      const F = core.names.map((_, j) => j).filter((j) => free[j][t]);
      if (!F.length) continue;
      // covariance of the output column with the components: W' S v_t
      const rhs = F.map((j) => (t < R ? SWm[L.meas[t].k][j] : Phi[j][t - R]));
      const sol = solve(
        F.map((a) => F.map((c) => Phi[a][c])),
        rhs,
      );
      F.forEach((j, i) => (out[j][t] = sol[i]));
    }
    return { out, Phi };
  };
  const objective = () => {
    // tr[(V − WA)' S (V − WA)]
    let s = 0;
    for (let t = 0; t < Tcols; t++) {
      const col = new Array(p).fill(0);
      if (t < R) col[L.meas[t].k] += 1;
      else core.blocks[t - R].forEach((k, i) => (col[k] += W[t - R][i]));
      for (let j = 0; j < J; j++) if (A[j][t] !== 0) core.blocks[j].forEach((k, i) => (col[k] -= W[j][i] * A[j][t]));
      for (let a = 0; a < p; a++) {
        if (col[a] === 0) continue;
        let r = 0;
        for (let c = 0; c < p; c++) r += S[a][c] * col[c];
        s += col[a] * r;
      }
    }
    return s;
  };
  const tol = Math.pow(10, -settings.stopExponent);
  const history: number[] = [];
  let it = 0;
  let converged = false;
  A = stepA().out;
  while (it < settings.maxIterations) {
    it++;
    let change = 0;
    for (let q = 0; q < J; q++) {
      const b = core.blocks[q];
      // M = V⁽⁻q⁾ − W⁽⁻q⁾ A (p × Tcols), β = a_q − e_q
      const beta = A[q].map((v, t) => (t === R + q ? v - 1 : v));
      let bb = 0;
      for (const x of beta) bb += x * x;
      const Mb = new Array(p).fill(0); // M β
      for (let t = 0; t < Tcols; t++) {
        if (beta[t] === 0) continue;
        if (t < R) Mb[L.meas[t].k] += beta[t];
        else if (t - R !== q) core.blocks[t - R].forEach((k, i) => (Mb[k] += W[t - R][i] * beta[t]));
        for (let j = 0; j < J; j++) if (j !== q && A[j][t] !== 0) core.blocks[j].forEach((k, i) => (Mb[k] -= W[j][i] * A[j][t] * beta[t]));
      }
      const rhs = b.map((k) => S[k].reduce((s, v, c) => s + v * Mb[c], 0) / bb);
      const Spp = b.map((k) => b.map((l) => S[k][l]));
      const wNew = normalize(q, b.length === 1 ? [1] : solve(Spp, rhs));
      wNew.forEach((v, i) => (change += Math.abs(v - W[q][i])));
      W[q] = wNew;
    }
    A = stepA().out;
    if (recordHistory) history.push(objective());
    if (change < tol) {
      converged = true;
      break;
    }
  }
  W = W.map((w, j) => {
    // orient each component so that the sum of its indicator correlations is positive
    const SWm = sw(S, core, W);
    const s = core.blocks[j].reduce((acc, k) => acc + SWm[k][j], 0);
    return s < 0 ? w.map((v) => -v) : w;
  });
  const fin = stepA();
  A = fin.out;
  const Phi = fin.Phi;
  const SWm = sw(S, core, W);
  const phi = objective();
  // SS(ZV): measurement columns 1 each, component columns 1 each (unit variance)
  const total = Tcols;
  const fit = 1 - phi / total;
  // measurement / structural parts
  let phiM = 0;
  L.meas.forEach((m, t) => {
    // residual variance of z_k after its components: 1 − 2 a'Sw + a'Φa
    let r = 1;
    for (const j of m.comps) r -= 2 * A[j][t] * SWm[m.k][j];
    for (const a of m.comps) for (const c of m.comps) r += A[a][t] * Phi[a][c] * A[c][t];
    phiM += r;
  });
  const B: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
  const r2 = new Array(J).fill(NaN);
  const r2adj = new Array(J).fill(NaN);
  let phiS = 0;
  for (const q of L.endo) {
    const F = core.pred[q];
    let s = 0;
    for (const a of F) {
      B[a][q] = A[a][R + q];
      s += A[a][R + q] * Phi[a][q];
    }
    r2[q] = s;
    r2adj[q] = 1 - ((1 - s) * (n - 1)) / (n - F.length - 1);
    phiS += 1 - s;
  }
  const loadings = core.blocks.map((b, j) => b.map((k) => (core.modes[j] === 'A' ? (() => {
    const t = L.meas.findIndex((m) => m.k === k);
    return t >= 0 ? A[j][t] : NaN;
  })() : NaN)));
  const nW = core.blocks.reduce((s, b) => s + b.length, 0);
  const nC = L.meas.reduce((s, m) => s + m.comps.length, 0);
  const nB = L.endo.reduce((s, q) => s + core.pred[q].length, 0);
  const G = nW + nC + nB;
  const d0 = n * p;
  const afit = 1 - (1 - fit) * (d0 / (d0 - G));
  const eff = totalEffects(B);
  // implied indicator correlations (composite model, as for PLS-SEM) for GFI and SRMR
  const implied = impliedIndicatorCorrelation(S, loadingsMatrix(core, SWm, loadings), impliedConstructCorrelations(Phi, B, r2, core), core);
  const fi = fitIndices(S, implied, n);
  let ssS = 0;
  let ssD = 0;
  for (let a = 0; a < p; a++)
    for (let c = 0; c < p; c++) {
      ssS += S[a][c] ** 2;
      ssD += (S[a][c] - implied[a][c]) ** 2;
    }
  return {
    core,
    S,
    n,
    weights: W,
    loadings,
    SW: SWm,
    B,
    Phi,
    r2,
    r2adj,
    total: eff.total,
    totalIndirect: eff.totalIndirect,
    specific: specificIndirectEffects(B, core),
    fit,
    afit,
    fitM: R ? 1 - phiM / R : NaN,
    fitS: L.endo.length ? 1 - phiS / L.endo.length : NaN,
    gfi: 1 - ssD / ssS,
    srmr: fi.srmr,
    parameters: G,
    iterations: it,
    converged,
    history,
  };
}

/** Indicator × component matrix holding each indicator's loading on its own component (cross-loadings elsewhere). */
function loadingsMatrix(core: CoreModel, SW: Mat, loadings: number[][]): Mat {
  const M = SW.map((r) => [...r]);
  core.blocks.forEach((b, j) => b.forEach((k, t) => (M[k][j] = Number.isFinite(loadings[j][t]) ? loadings[j][t] : SW[k][j])));
  return M;
}

export interface GscaRun {
  model: ModelSpec;
  core: CoreModel;
  prepared: PreparedData;
  settings: GscaSettings;
  est: GscaEstimates;
}

export function runGsca(input: { data: DataSource; model: ModelSpec; missing: MissingTreatment; settings?: GscaSettings }): GscaRun {
  const { model } = input;
  for (const c of model.constructs)
    if (isTerm(c) || kindOf(c) === 'hoc') throw new Error(`"${c.name}": GSCA is available for models without effect terms and higher-order constructs.`);
  if (input.missing === 'pairwise') throw new Error('GSCA needs mean replacement or casewise deletion of missing values.');
  const settings = input.settings ?? DEFAULT_GSCA_SETTINGS;
  const names = modelIndicators(model);
  const prepared = prepareData(input.data, names, input.missing);
  const core = buildCoreModel(model, names);
  const mom = completeMoments(prepared.columns);
  return { model, core, prepared, settings, est: gscaFromCorrelation(mom.S, prepared.n, core, settings, true) };
}

/** GSCA on a row subset (bootstrap). */
export function gscaRows(run: GscaRun, rows: ArrayLike<number>): GscaEstimates {
  const mom = completeMoments(run.prepared.columns, rows);
  return gscaFromCorrelation(mom.S, rows.length, run.core, run.settings);
}

