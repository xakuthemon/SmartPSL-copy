/**
 * Generic resampling tables (Mean, STDEV, T values, p values / Confidence intervals / bias-corrected
 * intervals) for procedures outside the PLS-SEM bootstrap (regression, logistic regression, GSCA,
 * CB-SEM).
 */
import { ciLevels, formatLevel, histogram, summarizeParameter, type ParamSummary } from '../bootstrap/summary';
import type { TestType } from '../bootstrap/bootstrap';
import type { Cell, Histogram, NavNode, ResultTable } from './types';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export interface ResampleDef {
  group: string;
  label: string;
}

export interface ResampleRaw {
  defs: ResampleDef[];
  original: ArrayLike<number>;
  /** Row-major B × P values (NaN = failed). */
  values: Float64Array;
  B: number;
}

export interface ResampleOptions {
  alpha: number;
  testType: TestType;
}

export interface ResampleSummary {
  params: ParamSummary[];
  histograms: Histogram[];
}

export function summarizeResample(raw: ResampleRaw, o: ResampleOptions, bins = 40): ResampleSummary {
  const P = raw.defs.length;
  const params: ParamSummary[] = [];
  const histograms: Histogram[] = [];
  for (let q = 0; q < P; q++) {
    const s: number[] = [];
    for (let b = 0; b < raw.B; b++) {
      const v = raw.values[b * P + q];
      if (Number.isFinite(v)) s.push(v);
    }
    const o0 = raw.original[q];
    params.push(
      s.length > 1
        ? summarizeParameter(s, o0, { alpha: o.alpha, testType: o.testType, ciMethod: 'percentile' })
        : { original: o0, mean: NaN, sd: NaN, t: NaN, p: NaN, ciLow: NaN, ciHigh: NaN, bias: NaN, bcLow: NaN, bcHigh: NaN, valid: s.length },
    );
    histograms.push({ label: raw.defs[q].label, group: raw.defs[q].group, original: o0, ...histogram(s, bins) });
  }
  return { params, histograms };
}

/** Adds the three tables of every group to `tables` and returns the navigation nodes (one per group, in `groups` order). */
export function resampleGroupTables(raw: ResampleRaw, sum: ResampleSummary, o: ResampleOptions, groups: { group: string; id: string; title: string }[], tables: Record<string, ResultTable>): NavNode[] {
  const [lo, hi] = ciLevels(o.alpha, o.testType);
  const loL = formatLevel(lo);
  const hiL = formatLevel(hi);
  const out: NavNode[] = [];
  for (const g of groups) {
    const idx = raw.defs.map((d, q) => (d.group === g.group ? q : -1)).filter((q) => q >= 0);
    if (!idx.length) continue;
    const rows = idx.map((q) => raw.defs[q].label);
    tables[`${g.id}:stats`] = {
      id: `${g.id}:stats`,
      title: `${g.title} - Mean, STDEV, T values, p values`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', 'Standard deviation (STDEV)', 'T statistics (|O/STDEV|)', 'P values'],
      data: idx.map((q) => {
        const s = sum.params[q];
        return [nn(s.original), nn(s.mean), nn(s.sd), nn(s.t), nn(s.p)];
      }),
      threshold: ['none', 'none', 'none', 'none', 'pvalue'],
    };
    tables[`${g.id}:ci`] = {
      id: `${g.id}:ci`,
      title: `${g.title} - Confidence intervals`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', loL, hiL],
      data: idx.map((q) => {
        const s = sum.params[q];
        return [nn(s.original), nn(s.mean), nn(s.ciLow), nn(s.ciHigh)];
      }),
      note: 'Percentile bootstrap confidence intervals.',
    };
    tables[`${g.id}:bc`] = {
      id: `${g.id}:bc`,
      title: `${g.title} - Confidence intervals bias corrected`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', 'Bias', loL, hiL],
      data: idx.map((q) => {
        const s = sum.params[q];
        return [nn(s.original), nn(s.mean), nn(s.bias), nn(s.bcLow), nn(s.bcHigh)];
      }),
    };
    out.push({
      label: g.title,
      children: [
        { label: 'Mean, STDEV, T values, p values', tableId: `${g.id}:stats` },
        { label: 'Confidence intervals', tableId: `${g.id}:ci` },
        { label: 'Confidence intervals bias corrected', tableId: `${g.id}:bc` },
      ],
    });
  }
  return out;
}

export function settingTable(rows: [string, Cell][]): ResultTable {
  return { id: 'setting', title: 'Setting', rows: rows.map((r) => r[0]), cols: ['Value'], data: rows.map((r) => [r[1]]), integerCols: [0] };
}

export function logTable(messages: string[]): ResultTable {
  return { id: 'executionLog', title: 'Execution log', rows: messages.map((_, i) => String(i + 1)), cols: ['Message'], data: messages.map((m) => [m]) };
}
