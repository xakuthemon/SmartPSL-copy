/**
 * Confirmatory tetrad analysis in PLS-SEM (CTA-PLS; Gudergan et al. 2008, after Bollen & Ting 1993).
 * For every construct with 4–25 indicators the model-implied non-redundant vanishing tetrads of its
 * indicators are tested: τ(a,b,c,d) = r_ab·r_cd − r_ac·r_bd on the indicator correlations. A
 * common-factor (reflective) measurement model implies that all tetrads vanish; K indicators give
 * K(K − 3)/2 non-redundant ones. Bootstrapping (cases drawn with the streams of the bootstrap
 * procedure) yields O, M, SD, t, p and Bonferroni-adjusted confidence intervals (α / number of the
 * construct's tetrads); a tetrad whose adjusted interval excludes zero rejects the reflective model.
 */
import { drawIndices } from '../bootstrap/bootstrap';
import { summarizeParameter, type ParamSummary } from '../bootstrap/summary';
import { completeMoments, pairwiseMoments, type PreparedData } from '../data/prepare';
import type { MeasurementMode } from '../model/model';
import type { PlsRun } from '../pls/pipeline';

export type CtaCiMethod = 'bc' | 'percentile';

export interface CtaSettings {
  subsamples: number;
  seed: number;
  alpha: number;
  /** Bias-corrected (default) or percentile intervals, Bonferroni-adjusted. */
  ciMethod: CtaCiMethod;
}

export const DEFAULT_CTA_SETTINGS: CtaSettings = { subsamples: 10000, seed: 1, alpha: 0.05, ciMethod: 'bc' };

export const CTA_MIN_INDICATORS = 4;
export const CTA_MAX_INDICATORS = 25;

export interface Tetrad {
  construct: string;
  /** 1-based number within the construct. */
  number: number;
  /** Indicator names (a, b, c, d): τ = r_ab·r_cd − r_ac·r_bd. */
  indicators: [string, string, string, string];
  /** Positions of a, b, c, d in the construct's block. */
  pos: [number, number, number, number];
}

export interface CtaBlock {
  construct: string;
  mode: MeasurementMode;
  indicators: string[];
  /** Columns of the prepared data. */
  cols: number[];
  /** Range [from, to) of the block's tetrads in the tetrad list. */
  from: number;
  to: number;
}

/** Positions (a, b, c, d) of the non-redundant vanishing tetrads of a one-factor model with K indicators. */
export function nonRedundantTetrads(K: number): [number, number, number, number][] {
  const target = (K * (K - 3)) / 2;
  if (K < 4) return [];
  // generic loadings: the selection only depends on the rank structure, which is the same for almost all loadings
  const lam = Array.from({ length: K }, (_, k) => 0.55 + 0.35 * Math.abs(Math.sin(1.7 * k + 0.3)));
  const pair = (a: number, b: number) => (a < b ? (b * (b - 1)) / 2 + a : (a * (a - 1)) / 2 + b);
  const m = (K * (K - 1)) / 2;
  const basis: Float64Array[] = [];
  const out: [number, number, number, number][] = [];
  // quadruples g < h < i < j in colexicographic order (indicators added one at a time), three tetrads each
  for (let j = 3; j < K && out.length < target; j++)
    for (let i = 2; i < j && out.length < target; i++)
      for (let h = 1; h < i && out.length < target; h++)
        for (let g = 0; g < h && out.length < target; g++)
          for (const t of [
            [g, h, i, j],
            [g, i, j, h],
            [g, j, h, i],
          ] as [number, number, number, number][]) {
            if (out.length >= target) break;
            const [a, b, c, d] = t;
            // gradient of τ w.r.t. the correlations: four non-zero entries
            const ix = [pair(a, b), pair(c, d), pair(a, c), pair(b, d)];
            const grad = [lam[c] * lam[d], lam[a] * lam[b], -lam[b] * lam[d], -lam[a] * lam[c]];
            let n0 = 0;
            for (const x of grad) n0 += x * x;
            // cheap test: squared residual = |v|² − Σ (u·v)² over the orthonormal basis (sparse dot products)
            let proj = 0;
            for (const u of basis) {
              const dot = u[ix[0]] * grad[0] + u[ix[1]] * grad[1] + u[ix[2]] * grad[2] + u[ix[3]] * grad[3];
              proj += dot * dot;
            }
            if (n0 - proj <= 1e-10 * n0) continue;
            // confirm with the dense residual (two Gram–Schmidt passes)
            const v = new Float64Array(m);
            for (let e = 0; e < 4; e++) v[ix[e]] += grad[e];
            for (let pass = 0; pass < 2; pass++)
              for (const u of basis) {
                let dot = 0;
                for (let k = 0; k < m; k++) dot += u[k] * v[k];
                for (let k = 0; k < m; k++) v[k] -= dot * u[k];
              }
            let n1 = 0;
            for (let k = 0; k < m; k++) n1 += v[k] * v[k];
            if (n1 > 1e-10 * n0) {
              const sc = 1 / Math.sqrt(n1);
              for (let k = 0; k < m; k++) v[k] *= sc;
              basis.push(v);
              out.push(t);
            }
          }
  return out;
}

export interface CtaContext {
  prepared: PreparedData;
  blocks: CtaBlock[];
  tetrads: Tetrad[];
  original: Float64Array;
  skipped: { construct: string; indicators: number; reason: string }[];
}

function blockTetrads(prepared: PreparedData, block: CtaBlock, tetrads: Tetrad[], rows: ArrayLike<number> | undefined, out: Float64Array, offset: number) {
  const cols = block.cols.map((k) => prepared.columns[k]);
  const S = prepared.treatment === 'pairwise' ? pairwiseMoments(cols, rows).S : completeMoments(cols, rows).S;
  for (let q = block.from; q < block.to; q++) {
    const [a, b, c, d] = tetrads[q].pos;
    out[offset + q] = S[a][b] * S[c][d] - S[a][c] * S[b][d];
  }
}

/** Blocks, tetrads and original tetrad values of the run's constructs (unweighted indicator correlations). */
export function createCta(run: PlsRun): CtaContext {
  const prepared = run.prepared;
  const termNames = new Set(run.plan.terms.map((t) => t.name));
  const blocks: CtaBlock[] = [];
  const tetrads: Tetrad[] = [];
  const skipped: CtaContext['skipped'] = [];
  for (const c of run.model.constructs) {
    const K = c.indicators.length;
    if (termNames.has(c.name)) continue;
    const cols = c.indicators.map((n) => prepared.names.indexOf(n));
    if (cols.some((k) => k < 0)) {
      skipped.push({ construct: c.name, indicators: K, reason: 'its indicators are construct scores or products of an earlier stage' });
      continue;
    }
    if (K < CTA_MIN_INDICATORS) {
      skipped.push({ construct: c.name, indicators: K, reason: `fewer than ${CTA_MIN_INDICATORS} indicators` });
      continue;
    }
    if (K > CTA_MAX_INDICATORS) {
      skipped.push({ construct: c.name, indicators: K, reason: `more than ${CTA_MAX_INDICATORS} indicators` });
      continue;
    }
    const from = tetrads.length;
    nonRedundantTetrads(K).forEach((pos, k) =>
      tetrads.push({ construct: c.name, number: k + 1, pos, indicators: pos.map((p) => c.indicators[p]) as [string, string, string, string] }),
    );
    blocks.push({ construct: c.name, mode: c.mode, indicators: [...c.indicators], cols, from, to: tetrads.length });
  }
  const original = new Float64Array(tetrads.length);
  for (const b of blocks) blockTetrads(prepared, b, tetrads, undefined, original, 0);
  return { prepared, blocks, tetrads, original, skipped };
}

/** Tetrads of bootstrap subsamples [from, to) into values (row-major, subsample × tetrad). */
export function runCtaSamples(ctx: CtaContext, seed: number, from: number, to: number, values: Float64Array): void {
  const n = ctx.prepared.n;
  const P = ctx.tetrads.length;
  const idx = new Int32Array(n);
  for (let b = from; b < to; b++) {
    drawIndices(seed, b, n, idx);
    for (const blk of ctx.blocks) blockTetrads(ctx.prepared, blk, ctx.tetrads, idx, values, b * P);
  }
}

export interface CtaTetradResult extends Tetrad {
  summary: ParamSummary;
  /** Bonferroni-adjusted interval (method of the settings). */
  low: number;
  high: number;
  /** The adjusted interval excludes zero. */
  nonZero: boolean;
}

export interface CtaConstructResult {
  construct: string;
  mode: MeasurementMode;
  indicators: number;
  tetrads: number;
  /** α / number of tetrads. */
  alphaAdjusted: number;
  nonZero: number;
}

export interface CtaResult {
  settings: CtaSettings;
  subsamples: number;
  failed: number;
  tetrads: CtaTetradResult[];
  constructs: CtaConstructResult[];
  skipped: CtaContext['skipped'];
}

export function summarizeCta(ctx: CtaContext, values: Float64Array, B: number, settings: CtaSettings): CtaResult {
  const P = ctx.tetrads.length;
  let failed = 0;
  for (let b = 0; b < B; b++) {
    for (let q = 0; q < P; q++)
      if (!Number.isFinite(values[b * P + q])) {
        failed++;
        break;
      }
  }
  const tetrads: CtaTetradResult[] = [];
  const constructs: CtaConstructResult[] = [];
  for (const blk of ctx.blocks) {
    const m = blk.to - blk.from;
    const alphaAdjusted = settings.alpha / m;
    let nonZero = 0;
    for (let q = blk.from; q < blk.to; q++) {
      const samples: number[] = [];
      for (let b = 0; b < B; b++) {
        const v = values[b * P + q];
        if (Number.isFinite(v)) samples.push(v);
      }
      const s = summarizeParameter(samples, ctx.original[q], { alpha: alphaAdjusted, testType: 'twoTailed', ciMethod: 'percentile' });
      const [low, high] = settings.ciMethod === 'bc' ? [s.bcLow, s.bcHigh] : [s.ciLow, s.ciHigh];
      const nz = low > 0 || high < 0;
      if (nz) nonZero++;
      tetrads.push({ ...ctx.tetrads[q], summary: s, low, high, nonZero: nz });
    }
    constructs.push({ construct: blk.construct, mode: blk.mode, indicators: blk.indicators.length, tetrads: m, alphaAdjusted, nonZero });
  }
  return { settings, subsamples: B, failed, tetrads, constructs, skipped: ctx.skipped };
}

/** Synchronous CTA-PLS (tests, small jobs). */
export function runCtaSync(run: PlsRun, settings: CtaSettings): CtaResult {
  const ctx = createCta(run);
  const values = new Float64Array(settings.subsamples * ctx.tetrads.length);
  runCtaSamples(ctx, settings.seed, 0, settings.subsamples, values);
  return summarizeCta(ctx, values, settings.subsamples, settings);
}
