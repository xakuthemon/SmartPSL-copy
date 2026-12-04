import type { PlsRun } from '../pls/pipeline';
import { SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import type { CtaResult } from './cta';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export function tetradLabel(t: { construct: string; number: number; indicators: string[] }): string {
  return `${t.construct}: ${t.number}: ${t.indicators.join(',')}`;
}

export function buildCtaReport(run: PlsRun, cta: CtaResult, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const s = cta.settings;
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const ciName = s.ciMethod === 'bc' ? 'bias-corrected' : 'percentile';

  add({
    id: 'ctaTetrads',
    title: 'Confirmatory tetrad analysis (CTA-PLS)',
    rows: cta.tetrads.map(tetradLabel),
    cols: ['Original sample (O)', 'Sample mean (M)', 'Standard deviation (STDEV)', 'T statistics (|O/STDEV|)', 'P values', 'Bias', 'CI low adj.', 'CI up adj.'],
    data: cta.tetrads.map((t) => [nn(t.summary.original), nn(t.summary.mean), nn(t.summary.sd), nn(t.summary.t), nn(t.summary.p), nn(t.summary.bias), nn(t.low), nn(t.high)]),
    threshold: ['none', 'none', 'none', 'none', 'pvalue', 'none', 'none', 'none'],
    corner: 'Tetrad',
    note: `Tetrad "a,b,c,d" = r(a,b)·r(c,d) − r(a,c)·r(b,d) of the indicator correlations. CI adj. = ${ciName} bootstrap confidence interval at the Bonferroni-adjusted level α / (number of tetrads of the construct), two-tailed. A tetrad whose adjusted interval excludes zero does not vanish.`,
  });
  add({
    id: 'ctaSummary',
    title: 'CTA-PLS summary',
    rows: cta.constructs.map((c) => c.construct),
    cols: ['Measurement model', 'Indicators', 'Non-redundant vanishing tetrads', 'Adjusted α', 'Tetrads ≠ 0', 'Result'],
    data: cta.constructs.map((c) => [
      c.mode === 'A' ? 'Reflective' : 'Formative',
      c.indicators,
      c.tetrads,
      c.alphaAdjusted,
      c.nonZero,
      c.nonZero === 0 ? 'Reflective not rejected' : 'Reflective rejected',
    ]),
    integerCols: [1, 2, 4],
    corner: 'Construct',
    note: 'A reflective (common factor) measurement model implies that all tetrads vanish (Gudergan et al. 2008). If the adjusted interval of at least one tetrad excludes zero, the reflective model is rejected.',
  });

  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Subsamples', cta.subsamples],
    ['Random seed', s.seed],
    ['Significance level', s.alpha],
    ['Test type', 'Two-tailed'],
    ['Confidence intervals', `${s.ciMethod === 'bc' ? 'Bias-corrected' : 'Percentile'}, Bonferroni-adjusted`],
    ['Indicators per construct', '4 to 25'],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Number of observations used', run.prepared.n],
  ];
  add({ id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]), integerCols: [0] });
  const log = [
    `CTA-PLS on ${cta.constructs.length} construct(s) with ${cta.tetrads.length} model-implied non-redundant vanishing tetrad(s) (K(K − 3)/2 per construct with K indicators).`,
    `Bootstrapping: ${cta.subsamples} subsamples (seed ${s.seed}; the same subsamples as the bootstrapping procedure with this seed); tetrads from the indicator correlations of each subsample.`,
    ...cta.skipped.map((k) => `"${k.construct}" (${k.indicators} indicator${k.indicators === 1 ? '' : 's'}) is not tested: ${k.reason}.`),
  ];
  if (elapsedMs !== undefined) log.push(`Computation time: ${(elapsedMs / 1000).toFixed(1)} s.`);
  const warnings: string[] = [];
  if (cta.failed) warnings.push(`${cta.failed} of ${cta.subsamples} subsamples had constant indicators; their undefined tetrads are left out.`);
  if (!cta.constructs.length) warnings.push('No construct has 4 to 25 indicators; CTA-PLS needs at least four indicators per construct.');
  add({ id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) });

  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'Tetrads', tableId: 'ctaTetrads' },
        { label: 'Summary', tableId: 'ctaSummary' },
      ],
    },
    {
      label: 'Algorithm',
      children: [
        { label: 'Setting', tableId: 'setting' },
        { label: 'Execution log', tableId: 'executionLog' },
      ],
    },
  ];
  return {
    procedure: 'cta',
    title,
    createdAt: new Date().toISOString(),
    nav,
    tables: T,
    overlay: { constructs: {}, paths: {}, outer: {} },
    log,
    warnings,
    alpha: s.alpha,
  };
}
