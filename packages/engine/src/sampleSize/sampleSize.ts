/**
 * A priori minimum sample size, inverse square root method (Kock & Hadaya 2018):
 *   N_min = ceil(((z(1 − α) + z(power)) / |β_min|)²)
 * with z(1 − α/2) for a two-tailed test. As in Kock & Hadaya (and the post-hoc table of the
 * PLS-SEM report) the z sum is rounded to three decimals (2.486 for α = 5 %, power = 80 %).
 */
import { normalQuantile } from '../stats/distributions';
import type { Cell, ReportData, ResultTable } from '../report/types';

export interface SampleSizeSettings {
  betaMin: number;
  alpha: number;
  power: number;
  tails: 'one' | 'two';
}

export const DEFAULT_SAMPLE_SIZE_SETTINGS: SampleSizeSettings = { betaMin: 0.2, alpha: 0.05, power: 0.8, tails: 'one' };

export function inverseSquareRootN(betaMin: number, alpha: number, power: number, tails: 'one' | 'two' = 'one') {
  const zAlpha = normalQuantile(1 - (tails === 'two' ? alpha / 2 : alpha));
  const zPower = normalQuantile(power);
  const zSum = Math.round((zAlpha + zPower) * 1000) / 1000;
  const b = Math.abs(betaMin);
  return { zAlpha, zPower, zSum, nMin: b > 0 ? Math.ceil((zSum / b) ** 2) : NaN };
}

export function buildSampleSizeReport(s: SampleSizeSettings, title: string): ReportData {
  if (!(s.betaMin > 0 && s.betaMin < 1)) throw new Error('The minimum absolute path coefficient must lie between 0 and 1.');
  if (!(s.alpha > 0 && s.alpha < 0.5)) throw new Error('The significance level must lie between 0 and 0.5.');
  if (!(s.power > 0.5 && s.power < 1)) throw new Error('The statistical power must lie between 0.5 and 1.');
  const r = inverseSquareRootN(s.betaMin, s.alpha, s.power, s.tails);
  const T: Record<string, ResultTable> = {};
  const rows: [string, Cell][] = [
    ['Minimum absolute path coefficient (|β_min|)', s.betaMin],
    ['Significance level (α)', s.alpha],
    ['Test', s.tails === 'two' ? 'Two-tailed' : 'One-tailed'],
    ['Statistical power', s.power],
    [s.tails === 'two' ? 'z(1 − α/2)' : 'z(1 − α)', r.zAlpha],
    ['z(power)', r.zPower],
    ['z sum (rounded)', r.zSum],
    ['Minimum sample size', r.nMin],
  ];
  T.sampleSize = {
    id: 'sampleSize',
    title: 'Minimum sample size (inverse square root method)',
    rows: rows.map((x) => x[0]),
    cols: ['Value'],
    data: rows.map((x) => [x[1]]),
    integerCols: [0],
    note: 'Kock & Hadaya (2018): N_min = ceil(((z(1 − α) + z(power)) / |β_min|)²).',
  };
  const betas = Array.from({ length: 10 }, (_, i) => Math.round((i + 1) * 5) / 100);
  const alphas = [0.01, 0.05, 0.1];
  T.sampleSizeTable = {
    id: 'sampleSizeTable',
    title: `Minimum sample sizes (power ${Math.round(s.power * 100)} %, ${s.tails === 'two' ? 'two' : 'one'}-tailed)`,
    rows: betas.map((b) => b.toFixed(2)),
    cols: alphas.map((a) => `α = ${a * 100} %`),
    data: betas.map((b) => alphas.map((a) => inverseSquareRootN(b, a, s.power, s.tails).nMin)),
    integerCols: [0, 1, 2],
    corner: '|β_min|',
  };
  const log = [`Inverse square root method: N_min = ${r.nMin} for |β_min| = ${s.betaMin}.`];
  T.executionLog = { id: 'executionLog', title: 'Execution log', rows: ['1'], cols: ['Message'], data: [[log[0]]] };
  return {
    procedure: 'sampleSize',
    title,
    createdAt: new Date().toISOString(),
    nav: [
      { label: 'Final results', children: [{ label: 'Minimum sample size', tableId: 'sampleSize' }, { label: 'Sample size table', tableId: 'sampleSizeTable' }] },
      { label: 'Algorithm', children: [{ label: 'Execution log', tableId: 'executionLog' }] },
    ],
    tables: T,
    overlay: { constructs: {}, paths: {}, outer: {} },
    log,
    warnings: [],
  };
}
