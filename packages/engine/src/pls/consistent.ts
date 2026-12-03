/**
 * Consistent PLS (PLSc; Dijkstra & Henseler 2015).
 *
 * For every reflective construct with two or more indicators the correction factor
 *   c² = w'(S − diag S)w / w'(ww' − diag(ww'))w
 * is computed from the final Mode A weights w (scaled so that w'Sw = 1). Consistent loadings are
 * λ = c·w and ρ_A = (w'w)²·c². Construct correlations are disattenuated with
 * r_ij / √(ρ_A,i·ρ_A,j); formative and single-item constructs keep ρ_A = 1.
 */
import type { Mat } from '../linalg';
import type { CoreModel, CoreResult } from './core';

export interface ConsistentCorrection {
  /** ρ_A per construct (1 for formative and single-indicator constructs). */
  rhoA: number[];
  /** Correction factor c per construct (NaN where no correction applies). */
  c: number[];
  /** p x J loadings: consistent loadings in the own block of reflective constructs, composite loadings elsewhere. */
  SW: Mat;
  /** Disattenuated construct correlation matrix. */
  C: Mat;
  warnings: string[];
}

export function consistentCorrection(S: Mat, pls: CoreResult, core: CoreModel): ConsistentCorrection {
  const J = core.J;
  const rhoA = new Array(J).fill(1);
  const c = new Array(J).fill(NaN);
  const SW = pls.SW.map((r) => [...r]);
  const warnings: string[] = [];
  for (let j = 0; j < J; j++) {
    const b = core.blocks[j];
    if (core.modes[j] !== 'A' || b.length < 2) continue;
    const w = pls.weights[j];
    let wtw = 0;
    let w4 = 0;
    let wSoff = 0;
    for (let a = 0; a < b.length; a++) {
      wtw += w[a] * w[a];
      w4 += w[a] ** 4;
      for (let d = 0; d < b.length; d++) if (a !== d) wSoff += w[a] * S[b[a]][b[d]] * w[d];
    }
    const c2 = wSoff / (wtw * wtw - w4);
    rhoA[j] = wtw * wtw * c2;
    if (!(c2 > 0)) {
      warnings.push(`PLSc: the correction factor of "${core.names[j]}" is not positive (rho_A = ${rhoA[j].toFixed(3)}); its consistent loadings cannot be computed.`);
      b.forEach((k) => (SW[k][j] = NaN));
      continue;
    }
    c[j] = Math.sqrt(c2);
    b.forEach((k, t) => (SW[k][j] = c[j] * w[t]));
    if (rhoA[j] > 1) warnings.push(`PLSc: rho_A of "${core.names[j]}" exceeds 1 (${rhoA[j].toFixed(3)}); the solution is inadmissible.`);
  }
  const C: Mat = pls.C.map((row, i) => row.map((v, j) => (i === j ? 1 : v / Math.sqrt(rhoA[i] * rhoA[j]))));
  for (let i = 0; i < J; i++)
    for (let j = 0; j < i; j++)
      if (Math.abs(C[i][j]) > 1) warnings.push(`PLSc: the corrected correlation of "${core.names[i]}" and "${core.names[j]}" exceeds 1 in absolute value (${C[i][j].toFixed(3)}).`);
  return { rhoA, c, SW, C, warnings };
}
