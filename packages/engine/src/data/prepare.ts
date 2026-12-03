/**
 * Missing-value treatment and moment computation (means, SDs, correlation matrix)
 * for the indicators used in a model.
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
}

export function prepareData(source: DataSource, indicatorNames: string[], treatment: MissingTreatment): PreparedData {
  const idx = indicatorNames.map((name) => {
    const k = source.names.indexOf(name);
    if (k < 0) throw new Error(`Indicator "${name}" is not in the dataset.`);
    return k;
  });
  const total = idx.length ? source.columns[idx[0]].length : 0;
  const raw = idx.map((k) => Float64Array.from(source.columns[k] as ArrayLike<number>));
  let missingCells = 0;
  const rowHasMissing = new Uint8Array(total);
  for (const col of raw) {
    for (let i = 0; i < total; i++) {
      if (!Number.isFinite(col[i])) {
        missingCells++;
        rowHasMissing[i] = 1;
      }
    }
  }
  const incompleteRows = rowHasMissing.reduce((a, b) => a + b, 0);

  if (treatment === 'casewise') {
    const keep: number[] = [];
    for (let i = 0; i < total; i++) if (!rowHasMissing[i]) keep.push(i);
    const cols = raw.map((c) => Float64Array.from(keep, (i) => c[i]));
    return {
      names: [...indicatorNames],
      columns: cols,
      scoreColumns: cols,
      n: keep.length,
      rowIndex: Int32Array.from(keep),
      treatment,
      missingCells,
      incompleteRows,
      totalRows: total,
    };
  }

  const imputed = raw.map((c) => {
    let s = 0;
    let k = 0;
    for (let i = 0; i < c.length; i++) {
      if (Number.isFinite(c[i])) {
        s += c[i];
        k++;
      }
    }
    const m = k ? s / k : NaN;
    const out = Float64Array.from(c);
    for (let i = 0; i < out.length; i++) if (!Number.isFinite(out[i])) out[i] = m;
    return out;
  });
  const rowIndex = Int32Array.from({ length: total }, (_, i) => i);
  return {
    names: [...indicatorNames],
    columns: treatment === 'pairwise' ? raw : imputed,
    scoreColumns: imputed,
    n: total,
    rowIndex,
    treatment,
    missingCells,
    incompleteRows,
    totalRows: total,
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
 * `rows` optionally selects (with repetition) the rows to use (bootstrap).
 */
export function completeMoments(columns: ArrayLike<number>[], rows?: ArrayLike<number>): Moments {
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
  return prepared.treatment === 'pairwise' ? pairwiseMoments(prepared.columns, rows) : completeMoments(prepared.columns, rows);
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
