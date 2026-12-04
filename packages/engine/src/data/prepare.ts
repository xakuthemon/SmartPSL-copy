/**
 * Missing-value treatment and moment computation (means, SDs, correlation matrix)
 * for the indicators used in a model. Optional case weights (WPLS, Becker & Ismail 2016) make all
 * moments weighted; the weights are normalized to sum to the number of cases, so the variance
 * divisor stays n − 1 and unit weights reproduce the unweighted results.
 */

export type MissingTreatment = 'mean' | 'casewise' | 'pairwise';

export interface DataSource {
  names: string[];
  columns: ArrayLike<number>[];
}

export interface PreparedData {
  /** Indicator names in model order (unique). */
  names: string[];
  /**
   * Column data after treatment:
   *  - mean: missing cells replaced by the column mean of the available values;
   *  - casewise: rows with any missing model indicator removed;
   *  - pairwise: raw columns (NaN kept) — correlations are computed pairwise.
   */
  columns: Float64Array[];
  /** Mean-imputed columns used for construct scores under pairwise deletion (same as `columns` otherwise). */
  scoreColumns: Float64Array[];
  n: number;
  /** Original (0-based) row indices of the rows used. */
  rowIndex: Int32Array;
  treatment: MissingTreatment;
  /** Missing cells among model indicators before treatment. */
  missingCells: number;
  /** Rows with at least one missing model indicator before treatment. */
  incompleteRows: number;
  /** Total rows in the dataset. */
  totalRows: number;
  /** Case weights of the rows used (WPLS), normalized to sum to n; null when unweighted. */
  weights: Float64Array | null;
  /** Weighting variable (WPLS). */
  weightName?: string;
  /** Rows dropped because their weight is missing. */
  missingWeightRows: number;
}

/** Normalize weights to sum to their count. */
export function normalizeWeights(w: ArrayLike<number>): Float64Array {
  let s = 0;
  for (let i = 0; i < w.length; i++) s += w[i];
  if (!(s > 0)) throw new Error('The case weights sum to zero.');
  const f = w.length / s;
  return Float64Array.from(w, (v) => v * f);
}

/**
 * Missing-value treatment of the model indicators. With a weighting variable (WPLS), rows with a
 * missing weight are dropped first, mean replacement uses weighted means, and the weights of the
 * rows used are normalized to sum to n. Pairwise deletion is not available with weights.
 */
export function prepareData(source: DataSource, indicatorNames: string[], treatment: MissingTreatment, weightName?: string): PreparedData {
  const idx = indicatorNames.map((name) => {
    const k = source.names.indexOf(name);
    if (k < 0) throw new Error(`Indicator "${name}" is not in the dataset.`);
    return k;
  });
  const total = idx.length ? source.columns[idx[0]].length : weightName ? (source.columns[source.names.indexOf(weightName)]?.length ?? 0) : 0;
  let base: number[] | null = null;
  let wAll: ArrayLike<number> | null = null;
  if (weightName) {
    const k = source.names.indexOf(weightName);
    if (k < 0) throw new Error(`Weighting variable "${weightName}" is not in the dataset.`);
    if (indicatorNames.includes(weightName)) throw new Error(`The weighting variable "${weightName}" is an indicator of the model.`);
    if (treatment === 'pairwise') throw new Error('Weighted PLS (WPLS) needs mean replacement or casewise deletion of missing values.');
    wAll = source.columns[k];
    base = [];
    for (let i = 0; i < total; i++) {
      const v = wAll[i];
      if (!Number.isFinite(v)) continue;
      if (v < 0) throw new Error(`The weighting variable "${weightName}" has negative values (row ${i + 1}).`);
      base.push(i);
    }
  }
  const baseRows = base ?? Array.from({ length: total }, (_, i) => i);
  const raw = idx.map((k) => Float64Array.from(baseRows, (i) => (source.columns[k] as ArrayLike<number>)[i]));
  const baseW = wAll ? Float64Array.from(baseRows, (i) => wAll![i]) : null;
  const nb = baseRows.length;
  let missingCells = 0;
  const rowHasMissing = new Uint8Array(nb);
  for (const col of raw) {
    for (let i = 0; i < nb; i++) {
      if (!Number.isFinite(col[i])) {
        missingCells++;
        rowHasMissing[i] = 1;
      }
    }
  }
  const incompleteRows = rowHasMissing.reduce((a, b) => a + b, 0);
  const common = { names: [...indicatorNames], treatment, missingCells, incompleteRows, totalRows: total, weightName, missingWeightRows: total - nb };

  if (treatment === 'casewise') {
    const keep: number[] = [];
    for (let i = 0; i < nb; i++) if (!rowHasMissing[i]) keep.push(i);
    const cols = raw.map((c) => Float64Array.from(keep, (i) => c[i]));
    return {
      ...common,
      columns: cols,
      scoreColumns: cols,
      n: keep.length,
      rowIndex: Int32Array.from(keep, (i) => baseRows[i]),
      weights: baseW ? normalizeWeights(Float64Array.from(keep, (i) => baseW[i])) : null,
    };
  }

  const imputed = raw.map((c) => {
    let s = 0;
    let k = 0;
    for (let i = 0; i < c.length; i++) {
      if (Number.isFinite(c[i])) {
        const w = baseW ? baseW[i] : 1;
        s += w * c[i];
        k += w;
      }
    }
    const m = k ? s / k : NaN;
    const out = Float64Array.from(c);
    for (let i = 0; i < out.length; i++) if (!Number.isFinite(out[i])) out[i] = m;
    return out;
  });
  return {
    ...common,
    columns: treatment === 'pairwise' ? raw : imputed,
    scoreColumns: imputed,
    n: nb,
    rowIndex: Int32Array.from(baseRows),
    weights: baseW ? normalizeWeights(baseW) : null,
  };
}

export interface Moments {
  means: Float64Array;
  sds: Float64Array;
  /** Correlation matrix (p x p). */
  S: number[][];
  n: number;
}

/**
 * Means, SDs (n - 1) and correlations of complete data columns.
 * `rows` optionally selects (with repetition) the rows to use (bootstrap); `weights` (indexed like
 * the columns) makes the moments weighted, the selected weights being normalized to sum to n.
 */
export function completeMoments(columns: ArrayLike<number>[], rows?: ArrayLike<number>, weights?: ArrayLike<number> | null): Moments {
  if (weights) return weightedMoments(columns, rows, weights);
  const p = columns.length;
  const n = rows ? rows.length : p ? columns[0].length : 0;
  // gather into row-major centered matrix
  const X = new Float64Array(n * p);
  const means = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    const c = columns[j];
    let s = 0;
    if (rows) {
      for (let i = 0; i < n; i++) {
        const v = c[rows[i]];
        X[i * p + j] = v;
        s += v;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const v = c[i];
        X[i * p + j] = v;
        s += v;
      }
    }
    means[j] = s / n;
  }
  const cov = new Float64Array(p * p);
  for (let i = 0; i < n; i++) {
    const off = i * p;
    for (let j = 0; j < p; j++) X[off + j] -= means[j];
    for (let j = 0; j < p; j++) {
      const xj = X[off + j];
      if (xj === 0) continue;
      const rowj = j * p;
      for (let k = 0; k <= j; k++) cov[rowj + k] += xj * X[off + k];
    }
  }
  const sds = new Float64Array(p);
  for (let j = 0; j < p; j++) sds[j] = Math.sqrt(cov[j * p + j] / (n - 1));
  const S: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let j = 0; j < p; j++) {
    S[j][j] = 1;
    for (let k = 0; k < j; k++) {
      const r = cov[j * p + k] / (n - 1) / (sds[j] * sds[k]);
      S[j][k] = r;
      S[k][j] = r;
    }
  }
  return { means, sds, S, n };
}

/** Weighted means, SDs (divisor n − 1 with weights normalized to sum to n) and correlations. */
function weightedMoments(columns: ArrayLike<number>[], rows: ArrayLike<number> | undefined, weights: ArrayLike<number>): Moments {
  const p = columns.length;
  const n = rows ? rows.length : p ? columns[0].length : 0;
  const w = new Float64Array(n);
  let sw = 0;
  for (let i = 0; i < n; i++) {
    w[i] = weights[rows ? rows[i] : i];
    sw += w[i];
  }
  if (!(sw > 0)) throw new Error('The case weights sum to zero.');
  const f = n / sw;
  for (let i = 0; i < n; i++) w[i] *= f;
  const X = new Float64Array(n * p);
  const means = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    const c = columns[j];
    let s = 0;
    for (let i = 0; i < n; i++) {
      const v = c[rows ? rows[i] : i];
      X[i * p + j] = v;
      s += w[i] * v;
    }
    means[j] = s / n;
  }
  const cov = new Float64Array(p * p);
  for (let i = 0; i < n; i++) {
    const off = i * p;
    const wi = w[i];
    for (let j = 0; j < p; j++) X[off + j] -= means[j];
    if (wi === 0) continue;
    for (let j = 0; j < p; j++) {
      const xj = X[off + j] * wi;
      if (xj === 0) continue;
      const rowj = j * p;
      for (let k = 0; k <= j; k++) cov[rowj + k] += xj * X[off + k];
    }
  }
  const sds = new Float64Array(p);
  for (let j = 0; j < p; j++) sds[j] = Math.sqrt(cov[j * p + j] / (n - 1));
  const S: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let j = 0; j < p; j++) {
    S[j][j] = 1;
    for (let k = 0; k < j; k++) {
      const r = cov[j * p + k] / (n - 1) / (sds[j] * sds[k]);
      S[j][k] = r;
      S[k][j] = r;
    }
  }
  return { means, sds, S, n };
}

/** Weighted mean and SD (divisor n − 1, weights normalized to sum to n) of one column. */
export function weightedMeanSd(x: ArrayLike<number>, weights?: ArrayLike<number> | null): { mean: number; sd: number } {
  const n = x.length;
  if (!weights) {
    let m = 0;
    for (let i = 0; i < n; i++) m += x[i];
    m /= n;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += (x[i] - m) ** 2;
    return { mean: m, sd: Math.sqrt(ss / (n - 1)) };
  }
  let sw = 0;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const w = weights ? weights[i] : 1;
    sw += w;
    s += w * x[i];
  }
  const mean = s / sw;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (weights ? weights[i] : 1) * (x[i] - mean) ** 2;
  return { mean, sd: Math.sqrt(((ss * n) / sw) / (n - 1)) };
}

/** Pairwise-complete moments (pairwise deletion). */
export function pairwiseMoments(columns: ArrayLike<number>[], rows?: ArrayLike<number>): Moments {
  const p = columns.length;
  const n = rows ? rows.length : p ? columns[0].length : 0;
  const get = (j: number, i: number) => (rows ? columns[j][rows[i]] : columns[j][i]);
  const means = new Float64Array(p);
  const sds = new Float64Array(p);
  for (let j = 0; j < p; j++) {
    let s = 0;
    let k = 0;
    for (let i = 0; i < n; i++) {
      const v = get(j, i);
      if (Number.isFinite(v)) {
        s += v;
        k++;
      }
    }
    means[j] = s / k;
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const v = get(j, i);
      if (Number.isFinite(v)) ss += (v - means[j]) ** 2;
    }
    sds[j] = Math.sqrt(ss / (k - 1));
  }
  const S: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let a = 0; a < p; a++) {
    S[a][a] = 1;
    for (let b = 0; b < a; b++) {
      let sa = 0;
      let sb = 0;
      let k = 0;
      for (let i = 0; i < n; i++) {
        const va = get(a, i);
        const vb = get(b, i);
        if (Number.isFinite(va) && Number.isFinite(vb)) {
          sa += va;
          sb += vb;
          k++;
        }
      }
      const ma = sa / k;
      const mb = sb / k;
      let sab = 0;
      let saa = 0;
      let sbb = 0;
      for (let i = 0; i < n; i++) {
        const va = get(a, i);
        const vb = get(b, i);
        if (Number.isFinite(va) && Number.isFinite(vb)) {
          sab += (va - ma) * (vb - mb);
          saa += (va - ma) ** 2;
          sbb += (vb - mb) ** 2;
        }
      }
      const r = sab / Math.sqrt(saa * sbb);
      S[a][b] = r;
      S[b][a] = r;
    }
  }
  return { means, sds, S, n };
}

export function computeMoments(prepared: PreparedData, rows?: ArrayLike<number>): Moments {
  return prepared.treatment === 'pairwise' ? pairwiseMoments(prepared.columns, rows) : completeMoments(prepared.columns, rows, prepared.weights);
}

/** Standardize columns with given means / SDs. */
export function standardize(columns: ArrayLike<number>[], means: ArrayLike<number>, sds: ArrayLike<number>, rows?: ArrayLike<number>): Float64Array[] {
  return columns.map((c, j) => {
    const n = rows ? rows.length : c.length;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = ((rows ? c[rows[i]] : c[i]) - means[j]) / sds[j];
    return out;
  });
}
