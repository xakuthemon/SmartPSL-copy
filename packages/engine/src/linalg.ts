/**
 * Small dense linear-algebra helpers on number[][] built on ml-matrix
 * (inverse, symmetric eigen-decomposition, Cholesky, SVD).
 */
import { CholeskyDecomposition, EigenvalueDecomposition, Matrix, inverse as mlInverse, solve as mlSolve } from 'ml-matrix';

export type Mat = number[][];

export function zeros(r: number, c: number): Mat {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

export function identity(n: number): Mat {
  const m = zeros(n, n);
  for (let i = 0; i < n; i++) m[i][i] = 1;
  return m;
}

export function transpose(a: Mat): Mat {
  if (a.length === 0) return [];
  return a[0].map((_, j) => a.map((row) => row[j]));
}

export function matMul(a: Mat, b: Mat): Mat {
  const n = a.length;
  const m = b[0]?.length ?? 0;
  const k = b.length;
  const out = zeros(n, m);
  for (let i = 0; i < n; i++) {
    const ai = a[i];
    const oi = out[i];
    for (let t = 0; t < k; t++) {
      const v = ai[t];
      if (v === 0) continue;
      const bt = b[t];
      for (let j = 0; j < m; j++) oi[j] += v * bt[j];
    }
  }
  return out;
}

export function matVec(a: Mat, x: ArrayLike<number>): number[] {
  return a.map((row) => {
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * x[j];
    return s;
  });
}

export function sub(a: Mat, idxR: number[], idxC: number[] = idxR): Mat {
  return idxR.map((i) => idxC.map((j) => a[i][j]));
}

export function inverse(a: Mat): Mat {
  if (a.length === 0) return [];
  if (a.length === 1) return [[1 / a[0][0]]];
  return mlInverse(new Matrix(a)).to2DArray();
}

/** Exact symmetrization (a + a') / 2 (ml-matrix's Cholesky requires exact symmetry). */
export function symmetrize(a: Mat): Mat {
  return a.map((row, i) => row.map((v, j) => (j === i ? v : 0.5 * (v + a[j][i]))));
}

/** Inverse of a symmetric positive definite matrix (Cholesky); falls back to LU/SVD. */
export function inverseSPD(a: Mat): Mat {
  if (a.length === 0) return [];
  if (a.length === 1) return [[1 / a[0][0]]];
  a = symmetrize(a);
  const ch = new CholeskyDecomposition(new Matrix(a));
  if (ch.isPositiveDefinite()) return ch.solve(Matrix.eye(a.length)).to2DArray();
  return inverse(a);
}

/** Solve A x = b for square A. */
export function solve(a: Mat, b: number[]): number[] {
  if (a.length === 0) return [];
  if (a.length === 1) return [b[0] / a[0][0]];
  const x = mlSolve(new Matrix(a), Matrix.columnVector(b));
  return x.getColumn(0);
}

/** Symmetric eigen-decomposition; eigenvalues sorted descending with matching vectors (columns). */
export function eigSym(a: Mat): { values: number[]; vectors: Mat } {
  const e = new EigenvalueDecomposition(new Matrix(symmetrize(a)), { assumeSymmetric: true });
  const vals = e.realEigenvalues;
  const V = e.eigenvectorMatrix.to2DArray();
  const order = vals.map((_, i) => i).sort((i, j) => vals[j] - vals[i]);
  return { values: order.map((i) => vals[i]), vectors: V.map((row) => order.map((i) => row[i])) };
}

/** Eigenvalues of a general (possibly non-symmetric) real matrix (real parts). */
export function eigenvaluesGeneral(a: Mat): { real: number[]; imag: number[] } {
  const e = new EigenvalueDecomposition(new Matrix(a));
  return { real: e.realEigenvalues, imag: e.imaginaryEigenvalues };
}

/** Symmetric matrix power via eigen-decomposition (e.g. p = 0.5 or -0.5). */
export function symPower(a: Mat, p: number): Mat {
  const { values, vectors } = eigSym(a);
  const n = a.length;
  const out = zeros(n, n);
  for (let k = 0; k < n; k++) {
    const lam = values[k] <= 0 ? 0 : Math.pow(values[k], p);
    if (lam === 0) continue;
    for (let i = 0; i < n; i++) {
      const vik = vectors[i][k] * lam;
      if (vik === 0) continue;
      for (let j = 0; j < n; j++) out[i][j] += vik * vectors[j][k];
    }
  }
  return out;
}

/** log determinant of an SPD matrix; NaN if not positive definite. */
export function logDetSPD(a: Mat): number {
  if (a.length === 0) return 0;
  const ch = new CholeskyDecomposition(new Matrix(symmetrize(a)));
  if (!ch.isPositiveDefinite()) return NaN;
  const L = ch.lowerTriangularMatrix;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.log(L.get(i, i));
  return 2 * s;
}

export function isSingular(a: Mat, tol = 1e-12): boolean {
  if (a.length === 0) return false;
  const { values } = eigSym(a);
  return values[values.length - 1] <= tol * Math.max(1, Math.abs(values[0]));
}

export function trace(a: Mat): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i][i];
  return s;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
