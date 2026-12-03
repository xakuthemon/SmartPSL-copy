/**
 * Quality criteria: reliability & convergent validity, discriminant validity
 * (HTMT, HTMT2, Fornell–Larcker), outer VIF, model fit (SRMR, d_ULS, d_G, χ², NFI, rms_theta),
 * model selection criteria and post-hoc minimum sample size.
 */
import { eigSym, inverseSPD, logDetSPD, sub, symPower, type Mat } from '../linalg';
import { normalQuantile } from '../stats/distributions';
import type { CoreModel } from './core';
import { sseFromCorrelations } from './structural';

export interface Reliability {
  alpha: number;
  rhoA: number;
  rhoC: number;
  ave: number;
}

/** Loadings of block j (correlations of its indicators with the construct score). */
export function blockLoadings(SW: Mat, core: CoreModel, j: number): number[] {
  return core.blocks[j].map((k) => SW[k][j]);
}

export function reliability(S: Mat, weights: number[][], SW: Mat, core: CoreModel): Reliability[] {
  return core.blocks.map((b, j) => {
    if (core.modes[j] !== 'A') return { alpha: NaN, rhoA: NaN, rhoC: NaN, ave: NaN };
    const K = b.length;
    if (K === 1) return { alpha: 1, rhoA: 1, rhoC: 1, ave: 1 };
    // Cronbach's alpha (standardized)
    let rs = 0;
    for (let a = 0; a < K; a++) for (let c = a + 1; c < K; c++) rs += S[b[a]][b[c]];
    const rbar = rs / ((K * (K - 1)) / 2);
    const alpha = (K * rbar) / (1 + (K - 1) * rbar);
    // rho_A (Dijkstra & Henseler 2015) with w scaled so that w'Sw = 1
    const w = weights[j];
    let wtw = 0;
    let w4 = 0;
    let wSoff = 0;
    for (let a = 0; a < K; a++) {
      wtw += w[a] * w[a];
      w4 += w[a] ** 4;
      for (let c = 0; c < K; c++) if (a !== c) wSoff += w[a] * S[b[a]][b[c]] * w[c];
    }
    const rhoA = (wtw * wtw * wSoff) / (wtw * wtw - w4);
    const lam = blockLoadings(SW, core, j);
    const sl = lam.reduce((s, x) => s + x, 0);
    const err = lam.reduce((s, x) => s + (1 - x * x), 0);
    const rhoC = (sl * sl) / (sl * sl + err);
    const ave = lam.reduce((s, x) => s + x * x, 0) / K;
    return { alpha, rhoA, rhoC, ave };
  });
}

/** HTMT (arithmetic means) or HTMT2 (geometric means) of absolute indicator correlations. */
export function htmtMatrix(S: Mat, core: CoreModel, variant: 'htmt' | 'htmt2' = 'htmt'): Mat {
  const J = core.J;
  const agg = (vals: number[]) => {
    if (vals.length === 0) return 1;
    if (variant === 'htmt') return vals.reduce((s, x) => s + Math.abs(x), 0) / vals.length;
    return Math.exp(vals.reduce((s, x) => s + Math.log(Math.abs(x)), 0) / vals.length);
  };
  const mono = core.blocks.map((b) => {
    const v: number[] = [];
    for (let a = 0; a < b.length; a++) for (let c = a + 1; c < b.length; c++) v.push(S[b[a]][b[c]]);
    return agg(v);
  });
  const H: Mat = Array.from({ length: J }, () => new Array(J).fill(NaN));
  for (let i = 0; i < J; i++)
    for (let j = 0; j < i; j++) {
      const v: number[] = [];
      for (const a of core.blocks[i]) for (const c of core.blocks[j]) v.push(S[a][c]);
      const h = agg(v) / Math.sqrt(mono[i] * mono[j]);
      H[i][j] = h;
      H[j][i] = h;
    }
  return H;
}

/** Outer VIF: diagonal of the inverse block correlation matrix. vif[j][t] for indicator t of block j. */
export function outerVif(S: Mat, core: CoreModel): number[][] {
  return core.blocks.map((b) => {
    if (b.length === 1) return [1];
    const inv = inverseSPD(sub(S, b));
    return b.map((_, t) => inv[t][t]);
  });
}

/**
 * Model-implied indicator correlation matrix (over the unique model indicators):
 * between blocks λ_i ρ_ij λ_j'; within reflective blocks λλ' (diag 1); within formative blocks = S.
 */
export function impliedIndicatorCorrelation(S: Mat, SW: Mat, constructCorr: Mat, core: CoreModel): Mat {
  const p = S.length;
  const blockOf = new Array(p).fill(-1);
  core.blocks.forEach((b, j) => b.forEach((k) => (blockOf[k] < 0 ? (blockOf[k] = j) : 0)));
  const lam = (k: number) => SW[k][blockOf[k]];
  const out: Mat = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let k = 0; k < p; k++)
    for (let l = 0; l < p; l++) {
      const a = blockOf[k];
      const b = blockOf[l];
      if (k === l) out[k][l] = 1;
      else if (a < 0 || b < 0) out[k][l] = S[k][l];
      else if (a !== b) out[k][l] = lam(k) * constructCorr[a][b] * lam(l);
      else out[k][l] = core.modes[a] === 'A' ? lam(k) * lam(l) : S[k][l];
    }
  return out;
}

export interface FitIndices {
  srmr: number;
  dUls: number;
  dG: number;
  chiSquare: number;
  nfi: number;
}

export function fitIndices(S: Mat, Sigma: Mat, n: number): FitIndices {
  const p = S.length;
  let ss = 0;
  let ssUnique = 0;
  for (let i = 0; i < p; i++)
    for (let j = 0; j < p; j++) {
      const d = S[i][j] - Sigma[i][j];
      ss += d * d;
      if (j <= i) ssUnique += d * d;
    }
  const srmr = Math.sqrt(ssUnique / ((p * (p + 1)) / 2));
  const dUls = 0.5 * ss;
  // d_G: eigenvalues of S^-1 Sigma via the symmetric form S^-1/2 Sigma S^-1/2
  let dG = NaN;
  const Sm = symPower(S, -0.5);
  const M = mul3(Sm, Sigma, Sm);
  const { values } = eigSym(M);
  if (values.every((v) => v > 0)) dG = 0.5 * values.reduce((s, v) => s + Math.log(v) ** 2, 0);
  // chi-square = (N - 1) F_ML
  const ldSigma = logDetSPD(Sigma);
  const ldS = logDetSPD(S);
  let chiSquare = NaN;
  let nfi = NaN;
  if (Number.isFinite(ldSigma) && Number.isFinite(ldS)) {
    const inv = inverseSPD(Sigma);
    let tr = 0;
    for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) tr += S[i][j] * inv[j][i];
    const fml = ldSigma + tr - ldS - p;
    chiSquare = (n - 1) * fml;
    const chiNull = (n - 1) * -ldS;
    nfi = 1 - chiSquare / chiNull;
  }
  return { srmr, dUls, dG, chiSquare, nfi };
}

function mul3(a: Mat, b: Mat, c: Mat): Mat {
  const n = a.length;
  const ab: Mat = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => a[i].reduce((s, x, k) => s + x * b[k][j], 0)));
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => ab[i].reduce((s, x, k) => s + x * c[k][j], 0)));
}

/**
 * rms_theta (Lohmöller 1989): root mean square of the off-diagonal elements of the covariance
 * matrix of the outer-model residuals of reflective indicators.
 */
export function rmsTheta(S: Mat, SW: Mat, C: Mat, core: CoreModel): number {
  const items: { k: number; j: number }[] = [];
  core.blocks.forEach((b, j) => {
    if (core.modes[j] === 'A') for (const k of b) items.push({ k, j });
  });
  const q = items.length;
  if (q < 2) return NaN;
  let ss = 0;
  let cnt = 0;
  for (let u = 0; u < q; u++)
    for (let v = 0; v < u; v++) {
      const { k, j: a } = items[u];
      const { k: l, j: b } = items[v];
      const lk = SW[k][a];
      const ll = SW[l][b];
      const theta = S[k][l] - ll * SW[k][b] - lk * SW[l][a] + lk * ll * C[a][b];
      ss += theta * theta;
      cnt++;
    }
  return Math.sqrt(ss / cnt);
}

export interface SelectionCriteria {
  bic: number;
  aic: number;
  gm: number;
}

/**
 * Model selection criteria per endogenous construct (Sharma et al. 2019), SSE of standardized scores.
 * BIC = n ln(SSE/n) + (k+1) ln n; AIC = n ln(SSE/n) + 2(k+1); GM = SSE/S²_sat + (k+1) ln n
 * where S²_sat = SSE_sat/(n - k_sat - 1) from regressing the construct on all non-descendant constructs.
 */
export function selectionCriteria(C: Mat, core: CoreModel, n: number): (SelectionCriteria | null)[] {
  const desc = descendants(core);
  return core.pred.map((P, j) => {
    if (P.length === 0) return null;
    const k = P.length;
    const sse = sseFromCorrelations(C, P, j, n);
    const bic = n * Math.log(sse / n) + (k + 1) * Math.log(n);
    const aic = n * Math.log(sse / n) + 2 * (k + 1);
    const sat = Array.from({ length: core.J }, (_, i) => i).filter((i) => i !== j && !desc[j].has(i));
    const sseSat = sseFromCorrelations(C, sat, j, n);
    const s2 = sseSat / (n - sat.length - 1);
    const gm = sse / s2 + (k + 1) * Math.log(n);
    return { bic, aic, gm };
  });
}

function descendants(core: CoreModel): Set<number>[] {
  return core.names.map((_, j) => {
    const out = new Set<number>();
    const stack = [...core.succ[j]];
    while (stack.length) {
      const x = stack.pop()!;
      if (out.has(x)) continue;
      out.add(x);
      stack.push(...core.succ[x]);
    }
    return out;
  });
}

/** Inverse square root method (Kock & Hadaya 2018): N = ceil(((z_{1-α} + z_{power}) / |β_min|)²). */
export function minimumSampleSize(B: Mat, alpha = 0.05, power = 0.8): { betaMin: number; zSum: number; nMin: number } {
  let betaMin = Infinity;
  for (const row of B) for (const v of row) if (v !== 0 && Math.abs(v) < betaMin) betaMin = Math.abs(v);
  // Kock & Hadaya use the sum of one-tailed z values rounded to 3 decimals (2.486 for 5% / 80%).
  const zSum = Math.round((normalQuantile(1 - alpha) + normalQuantile(power)) * 1000) / 1000;
  return { betaMin, zSum, nMin: Number.isFinite(betaMin) ? Math.ceil((zSum / betaMin) ** 2) : NaN };
}
