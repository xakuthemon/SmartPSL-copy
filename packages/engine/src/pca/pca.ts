/**
 * Principal component analysis of the indicator correlation matrix: eigenvalues, explained
 * variance, unrotated and rotated component loadings (varimax / quartimax with Kaiser
 * normalization, promax), communalities, component score coefficients, KMO and Bartlett's test.
 */
import { SingularValueDecomposition, Matrix } from 'ml-matrix';
import { eigSym, inverseSPD, logDetSPD, type Mat } from '../linalg';
import { chiSquareSf } from '../stats/distributions';

export type PcaRotation = 'none' | 'varimax' | 'quartimax' | 'promax';

export interface PcaSettings {
  /** 'kaiser' = components with eigenvalue > 1; 'fixed' = `components`. */
  extraction: 'kaiser' | 'fixed';
  components: number;
  rotation: PcaRotation;
  /** Promax power. */
  kappa: number;
  maxIterations: number;
}

export const DEFAULT_PCA_SETTINGS: PcaSettings = { extraction: 'kaiser', components: 2, rotation: 'varimax', kappa: 4, maxIterations: 1000 };

export interface PcaResult {
  names: string[];
  n: number;
  R: Mat;
  eigenvalues: number[];
  /** Number of extracted components. */
  m: number;
  /** Unrotated loadings (p × m). */
  loadings: Mat;
  /** Rotated loadings / pattern matrix (p × m); equals `loadings` without rotation. */
  rotated: Mat;
  /** Promax: structure matrix (p × m) and component correlations. */
  structure: Mat | null;
  componentCorrelations: Mat | null;
  /** Sum of squared rotated loadings per component (orthogonal rotations). */
  rotatedSS: number[];
  communalities: number[];
  /** Component score coefficient matrix (p × m), regression method. */
  scoreCoefficients: Mat;
  kmo: number;
  msa: number[];
  bartlett: { chi2: number; df: number; p: number };
  rotationIterations: number;
}

function sumCols(M: Mat, m: number): number[] {
  return Array.from({ length: m }, (_, c) => M.reduce((s, r) => s + r[c], 0));
}

/** Varimax (gamma = 1) or quartimax (gamma = 0) with Kaiser normalization (SVD algorithm as in R's stats::varimax). */
export function orthomax(L: Mat, gamma: number, maxIt = 1000, eps = 1e-12): { rotated: Mat; T: Mat; iterations: number } {
  const p = L.length;
  const m = L[0]?.length ?? 0;
  if (m < 2) return { rotated: L.map((r) => [...r]), T: [[1]], iterations: 0 };
  const h = L.map((r) => Math.sqrt(r.reduce((s, v) => s + v * v, 0)));
  const x = new Matrix(L.map((r, i) => r.map((v) => v / h[i])));
  let T = Matrix.eye(m);
  let d = 0;
  let it = 0;
  for (; it < maxIt; it++) {
    const z = x.mmul(T);
    const colSum = new Array(m).fill(0);
    for (let i = 0; i < p; i++) for (let c = 0; c < m; c++) colSum[c] += z.get(i, c) ** 2;
    const target = new Matrix(p, m);
    for (let i = 0; i < p; i++) for (let c = 0; c < m; c++) target.set(i, c, z.get(i, c) ** 3 - (gamma * z.get(i, c) * colSum[c]) / p);
    const B = x.transpose().mmul(target);
    const svd = new SingularValueDecomposition(B);
    T = svd.leftSingularVectors.mmul(svd.rightSingularVectors.transpose());
    const dPast = d;
    d = svd.diagonal.reduce((acc, v) => acc + v, 0);
    if (d < dPast * (1 + eps)) {
      it++;
      break;
    }
  }
  const z = x.mmul(T).to2DArray().map((r, i) => r.map((v) => v * h[i]));
  return { rotated: z, T: T.to2DArray(), iterations: it };
}

/** Promax (R's stats::promax): varimax, then oblique least-squares fit to the powered target. */
export function promax(L: Mat, kappa: number, maxIt = 1000): { pattern: Mat; Phi: Mat; iterations: number } {
  const m = L[0]?.length ?? 0;
  const vm = orthomax(L, 1, maxIt);
  if (m < 2) return { pattern: vm.rotated, Phi: [[1]], iterations: vm.iterations };
  const X = new Matrix(vm.rotated);
  const Q = new Matrix(vm.rotated.map((r) => r.map((v) => v * Math.abs(v) ** (kappa - 1))));
  // U = (X'X)^-1 X'Q
  const XtX = X.transpose().mmul(X);
  let U = new Matrix(inverseSPD(XtX.to2DArray())).mmul(X.transpose()).mmul(Q);
  const UtUinv = inverseSPD(U.transpose().mmul(U).to2DArray());
  const dd = UtUinv.map((r, i) => Math.sqrt(r[i]));
  U = U.mmul(Matrix.diag(dd));
  const pattern = X.mmul(U).to2DArray();
  const Ufull = new Matrix(vm.T).mmul(U);
  const Phi = inverseSPD(Ufull.transpose().mmul(Ufull).to2DArray());
  return { pattern, Phi, iterations: vm.iterations };
}

/** Flip component signs so that every column has a positive sum of loadings. */
function orient(M: Mat, m: number): number[] {
  return sumCols(M, m).map((s) => (s < 0 ? -1 : 1));
}

export function computePca(names: string[], R: Mat, n: number, s: PcaSettings = DEFAULT_PCA_SETTINGS): PcaResult {
  const p = R.length;
  if (p < 2) throw new Error('PCA needs at least two indicators.');
  const { values, vectors } = eigSym(R);
  let m = s.extraction === 'kaiser' ? values.filter((v) => v > 1).length : Math.round(s.components);
  m = Math.max(1, Math.min(p, m));
  let loadings: Mat = R.map((_, i) => Array.from({ length: m }, (__, c) => vectors[i][c] * Math.sqrt(Math.max(values[c], 0))));
  const sg = orient(loadings, m);
  loadings = loadings.map((r) => r.map((v, c) => v * sg[c]));
  let rotated = loadings;
  let structure: Mat | null = null;
  let componentCorrelations: Mat | null = null;
  let iterations = 0;
  if (m > 1 && s.rotation !== 'none') {
    if (s.rotation === 'promax') {
      const pr = promax(loadings, s.kappa, s.maxIterations);
      const sgn = orient(pr.pattern, m);
      rotated = pr.pattern.map((r) => r.map((v, c) => v * sgn[c]));
      componentCorrelations = pr.Phi.map((r, a) => r.map((v, b) => v * sgn[a] * sgn[b]));
      structure = rotated.map((r) => Array.from({ length: m }, (_, c) => r.reduce((acc, v, k) => acc + v * componentCorrelations![k][c], 0)));
      iterations = pr.iterations;
    } else {
      const om = orthomax(loadings, s.rotation === 'varimax' ? 1 : 0, s.maxIterations);
      const sgn = orient(om.rotated, m);
      rotated = om.rotated.map((r) => r.map((v, c) => v * sgn[c]));
      iterations = om.iterations;
    }
  }
  const communalities = loadings.map((r) => r.reduce((acc, v) => acc + v * v, 0));
  const rotatedSS = Array.from({ length: m }, (_, c) => rotated.reduce((acc, r) => acc + r[c] * r[c], 0));
  const Rinv = inverseSPD(R);
  // regression-method score coefficients: R⁻¹ × structure (orthogonal: R⁻¹ × loadings)
  const S = structure ?? rotated;
  const scoreCoefficients = Rinv.map((row) => Array.from({ length: m }, (_, c) => row.reduce((acc, v, k) => acc + v * S[k][c], 0)));
  // KMO: partial correlations from the inverse correlation matrix
  let r2 = 0;
  let q2 = 0;
  const msa = new Array(p).fill(0);
  for (let i = 0; i < p; i++) {
    let ri = 0;
    let qi = 0;
    for (let j = 0; j < p; j++) {
      if (i === j) continue;
      const pc = -Rinv[i][j] / Math.sqrt(Rinv[i][i] * Rinv[j][j]);
      ri += R[i][j] ** 2;
      qi += pc * pc;
    }
    msa[i] = ri / (ri + qi);
    r2 += ri;
    q2 += qi;
  }
  const ld = logDetSPD(R);
  const chi2 = -(n - 1 - (2 * p + 5) / 6) * ld;
  const df = (p * (p - 1)) / 2;
  return {
    names,
    n,
    R,
    eigenvalues: values,
    m,
    loadings,
    rotated,
    structure,
    componentCorrelations,
    rotatedSS,
    communalities,
    scoreCoefficients,
    kmo: r2 / (r2 + q2),
    msa,
    bartlett: { chi2, df, p: chiSquareSf(chi2, df) },
    rotationIterations: iterations,
  };
}
