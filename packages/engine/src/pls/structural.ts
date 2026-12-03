/**
 * Structural model results from the construct correlation matrix:
 * path coefficients (OLS), R², adjusted R², f², inner VIF, total / indirect / specific effects.
 */
import { inverseSPD, solve, sub, type Mat } from '../linalg';
import type { CoreModel } from './core';

export interface SpecificIndirectEffect {
  /** Construct indices along the path (length >= 3). */
  path: number[];
  value: number;
}

export interface StructuralResult {
  /** B[i][j] = path coefficient i -> j (0 if no path). */
  B: Mat;
  r2: number[];
  r2adj: number[];
  /** f2[i][j] effect size of predecessor i on j (NaN if no path). */
  f2: Mat;
  /** innerVif[i][j]: VIF of predictor i in the regression of j (NaN if no path). */
  innerVif: Mat;
  total: Mat;
  totalIndirect: Mat;
  specific: SpecificIndirectEffect[];
}

function regressR2(C: Mat, P: number[], j: number): { beta: number[]; r2: number } {
  if (P.length === 0) return { beta: [], r2: 0 };
  const rhs = P.map((i) => C[i][j]);
  const beta = solve(sub(C, P), rhs);
  let r2 = 0;
  for (let t = 0; t < P.length; t++) r2 += beta[t] * rhs[t];
  return { beta, r2 };
}

export function structuralModel(C: Mat, core: CoreModel, n: number): StructuralResult {
  const J = core.J;
  const B: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
  const r2 = new Array(J).fill(NaN);
  const r2adj = new Array(J).fill(NaN);
  const f2: Mat = Array.from({ length: J }, () => new Array(J).fill(NaN));
  const innerVif: Mat = Array.from({ length: J }, () => new Array(J).fill(NaN));
  for (let j = 0; j < J; j++) {
    const P = core.pred[j];
    if (P.length === 0) continue;
    const { beta, r2: R2 } = regressR2(C, P, j);
    P.forEach((i, t) => (B[i][j] = beta[t]));
    r2[j] = R2;
    const k = P.length;
    r2adj[j] = 1 - ((1 - R2) * (n - 1)) / (n - k - 1);
    for (const i of P) {
      const rest = P.filter((x) => x !== i);
      const excl = regressR2(C, rest, j).r2;
      f2[i][j] = (R2 - excl) / (1 - R2);
    }
    if (k === 1) innerVif[P[0]][j] = 1;
    else {
      const inv = inverseSPD(sub(C, P));
      P.forEach((i, t) => (innerVif[i][j] = inv[t][t]));
    }
  }
  const { total, totalIndirect } = totalEffects(B);
  const specific = specificIndirectEffects(B, core);
  return { B, r2, r2adj, f2, innerVif, total, totalIndirect, specific };
}

/** Total effects T = B + B^2 + ... = (I - B)^-1 - I (exact for recursive models). */
export function totalEffects(B: Mat): { total: Mat; totalIndirect: Mat } {
  const J = B.length;
  const total: Mat = B.map((r) => [...r]);
  let power: Mat = B.map((r) => [...r]);
  for (let step = 2; step <= J; step++) {
    const next: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
    let any = false;
    for (let i = 0; i < J; i++)
      for (let k = 0; k < J; k++) {
        const v = power[i][k];
        if (v === 0) continue;
        for (let j = 0; j < J; j++) {
          if (B[k][j] === 0) continue;
          next[i][j] += v * B[k][j];
          any = true;
        }
      }
    if (!any) break;
    for (let i = 0; i < J; i++) for (let j = 0; j < J; j++) total[i][j] += next[i][j];
    power = next;
  }
  const totalIndirect = total.map((r, i) => r.map((v, j) => v - B[i][j]));
  return { total, totalIndirect };
}

/** Every directed path of length >= 2 with the product of its coefficients. */
export function specificIndirectEffects(B: Mat, core: CoreModel): SpecificIndirectEffect[] {
  const out: SpecificIndirectEffect[] = [];
  const J = core.J;
  const walk = (path: number[], value: number) => {
    const last = path[path.length - 1];
    for (const next of core.succ[last]) {
      const v = value * B[last][next];
      const np = [...path, next];
      if (np.length >= 3) out.push({ path: np, value: v });
      walk(np, v);
    }
  };
  for (let s = 0; s < J; s++) walk([s], 1);
  // order: by source, then target, then path length (stable within)
  out.sort((a, b) => a.path[0] - b.path[0] || a.path[a.path.length - 1] - b.path[b.path.length - 1] || a.path.length - b.path.length);
  return out;
}

/** Model-implied construct correlation matrix of the estimated (recursive) structural model. */
export function impliedConstructCorrelations(C: Mat, B: Mat, r2: number[], core: CoreModel): Mat {
  const J = core.J;
  // Psi: exogenous block = observed correlations; endogenous disturbances: 1 - R2, uncorrelated.
  const exo = core.pred.map((p) => p.length === 0);
  const Psi: Mat = Array.from({ length: J }, () => new Array(J).fill(0));
  for (let i = 0; i < J; i++)
    for (let j = 0; j < J; j++) {
      if (exo[i] && exo[j]) Psi[i][j] = C[i][j];
      else if (i === j) Psi[i][j] = 1 - r2[i];
    }
  // y = B' y + zeta -> y = (I - B')^-1 zeta. Compute M = (I - B')^-1 = I + B' + B'^2 + ...
  const { total } = totalEffects(B);
  const M: Mat = Array.from({ length: J }, (_, i) => Array.from({ length: J }, (_, j) => (i === j ? 1 : 0) + total[j][i]));
  const MP: Mat = M.map((row) => Array.from({ length: J }, (_, j) => row.reduce((s, x, k) => s + x * Psi[k][j], 0)));
  return MP.map((row) => Array.from({ length: J }, (_, j) => row.reduce((s, x, k) => s + x * M[j][k], 0)));
}

/** Residual SS of regressing construct j on predictors P using correlations (standardized scores, n - 1 df). */
export function sseFromCorrelations(C: Mat, P: number[], j: number, n: number): number {
  return (1 - regressR2(C, P, j).r2) * (n - 1);
}
