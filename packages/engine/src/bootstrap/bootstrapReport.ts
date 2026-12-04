/**
 * Bootstrapping report: per parameter group "Mean, STDEV, T values, P values",
 * "Confidence intervals", "Confidence intervals bias corrected", model fit (Bollen–Stine),
 * histograms and the diagram overlay.
 */
import type { PlsRun } from '../pls/pipeline';
import { isSimplePlan } from '../model/compile';
import { SETTING_LABELS, buildPlsTables } from '../report/plsReport';
import type { Cell, DiagramOverlay, Histogram, NavNode, ReportData, ResultTable } from '../report/types';
import type { BootstrapRaw, BootstrapSettings, ParamGroup } from './bootstrap';
import { ciLevels, formatLevel, summarizeBootstrap } from './summary';

export const GROUP_TITLES: Record<ParamGroup, string> = {
  paths: 'Path coefficients',
  totalIndirect: 'Total indirect effects',
  specificIndirect: 'Specific indirect effects',
  totalEffects: 'Total effects',
  loadings: 'Outer loadings',
  weights: 'Outer weights',
  r2: 'R-square',
  r2adj: 'R-square adjusted',
  f2: 'f-square',
  alpha: "Cronbach's alpha",
  rhoA: 'Composite reliability (rho_a)',
  rhoC: 'Composite reliability (rho_c)',
  ave: 'Average variance extracted (AVE)',
  htmt: 'Heterotrait-monotrait ratio (HTMT)',
  htmt2: 'Heterotrait-monotrait ratio (HTMT2)',
  lvCorr: 'Latent variable correlations',
  copula: 'Gaussian copula models',
};

export const GROUP_IDS: Record<ParamGroup, string> = {
  paths: 'pathCoefficients',
  totalIndirect: 'totalIndirectEffects',
  specificIndirect: 'specificIndirectEffects',
  totalEffects: 'totalEffects',
  loadings: 'outerLoadings',
  weights: 'outerWeights',
  r2: 'rSquare',
  r2adj: 'rSquareAdjusted',
  f2: 'fSquare',
  alpha: 'cronbachsAlpha',
  rhoA: 'rhoA',
  rhoC: 'rhoC',
  ave: 'ave',
  htmt: 'htmt',
  htmt2: 'htmt2',
  lvCorr: 'latentVariableCorrelations',
  copula: 'copula',
};

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export function buildBootstrapReport(run: PlsRun, raw: BootstrapRaw, settings: BootstrapSettings, title: string, datasetName = 'Dataset', elapsedMs?: number): ReportData {
  const summary = summarizeBootstrap(raw, { alpha: settings.alpha, testType: settings.testType, ciMethod: settings.ciMethod });
  const [lo, hi] = ciLevels(settings.alpha, settings.testType);
  const loLabel = formatLevel(lo);
  const hiLabel = formatLevel(hi);
  const tables: Record<string, ResultTable> = {};
  const groups = [...new Set(raw.defs.map((d) => d.group))];
  const navFor = (g: ParamGroup): NavNode => {
    const idx = raw.defs.map((d, q) => (d.group === g ? q : -1)).filter((q) => q >= 0);
    const rows = idx.map((q) => raw.defs[q].label);
    const id = GROUP_IDS[g];
    tables[`${id}:stats`] = {
      id: `${id}:stats`,
      title: `${GROUP_TITLES[g]} - Mean, STDEV, T values, p values`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', 'Standard deviation (STDEV)', 'T statistics (|O/STDEV|)', 'P values'],
      data: idx.map((q) => {
        const s = summary.params[q];
        return [nn(s.original), nn(s.mean), nn(s.sd), nn(s.t), nn(s.p)];
      }),
      threshold: ['none', 'none', 'none', 'none', 'pvalue'],
    };
    tables[`${id}:ci`] = {
      id: `${id}:ci`,
      title: `${GROUP_TITLES[g]} - Confidence intervals`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', loLabel, hiLabel],
      data: idx.map((q) => {
        const s = summary.params[q];
        return [nn(s.original), nn(s.mean), nn(s.ciLow), nn(s.ciHigh)];
      }),
      note:
        settings.ciMethod === 'percentile'
          ? 'Percentile bootstrap confidence intervals.'
          : settings.ciMethod === 'bca'
            ? 'Bias-corrected and accelerated (BCa) bootstrap confidence intervals.'
            : 'Studentized (bootstrap-t) confidence intervals.',
    };
    tables[`${id}:bc`] = {
      id: `${id}:bc`,
      title: `${GROUP_TITLES[g]} - Confidence intervals bias corrected`,
      rows,
      cols: ['Original sample (O)', 'Sample mean (M)', 'Bias', loLabel, hiLabel],
      data: idx.map((q) => {
        const s = summary.params[q];
        return [nn(s.original), nn(s.mean), nn(s.bias), nn(s.bcLow), nn(s.bcHigh)];
      }),
    };
    return {
      label: GROUP_TITLES[g],
      children: [
        { label: 'Mean, STDEV, T values, p values', tableId: `${id}:stats` },
        { label: 'Confidence intervals', tableId: `${id}:ci` },
        { label: 'Confidence intervals bias corrected', tableId: `${id}:bc` },
      ],
    };
  };

  const finalGroups: ParamGroup[] = ['paths', 'totalIndirect', 'specificIndirect', 'totalEffects', 'loadings', 'weights', 'lvCorr'];
  const qualityGroups: ParamGroup[] = ['r2', 'r2adj', 'f2'];
  const relGroups: ParamGroup[] = ['alpha', 'rhoA', 'rhoC', 'ave'];
  const dvGroups: ParamGroup[] = ['htmt', 'htmt2'];
  const finalNav = finalGroups.filter((g) => groups.includes(g)).map(navFor);
  const qualityNav: NavNode[] = qualityGroups.filter((g) => groups.includes(g)).map(navFor);
  const rel = relGroups.filter((g) => groups.includes(g));
  if (rel.length) qualityNav.push({ label: 'Construct reliability and validity', children: rel.map(navFor) });
  const dv = dvGroups.filter((g) => groups.includes(g));
  if (dv.length) qualityNav.push({ label: 'Discriminant validity', children: dv.map(navFor) });
  if (summary.fit) {
    const f = summary.fit;
    const fitTable = (id: string, label: string, off: number): ResultTable => ({
      id,
      title: `Model fit - ${label}`,
      rows: ['SRMR', 'd_ULS', 'd_G'],
      cols: ['Original sample (O)', 'Sample mean (M)', '95%', '99%'],
      data: [0, 1, 2].map((k) => [nn(f[off + k].original), nn(f[off + k].mean), nn(f[off + k].q95), nn(f[off + k].q99)]),
      note: 'Bollen–Stine bootstrap: the data are transformed so that the model-implied correlation matrix holds exactly; the original value should not exceed the 95% (99%) quantile.',
    });
    tables.fitSaturated = fitTable('fitSaturated', 'saturated model', 0);
    tables.fitEstimated = fitTable('fitEstimated', 'estimated model', 3);
    qualityNav.push({ label: 'Model fit', children: [{ label: 'Saturated model', tableId: 'fitSaturated' }, { label: 'Estimated model', tableId: 'fitEstimated' }] });
  }

  const s = run.settings;
  const settingRows: [string, Cell][] = [
    ['Data file', datasetName],
    ['Algorithm', run.consistent ? 'Consistent PLS-SEM (PLSc) in every subsample' : 'PLS-SEM in every subsample'],
    ['Subsamples', settings.subsamples],
    ['Amount of results', settings.amount === 'basic' ? 'Most important results (faster)' : 'Complete results (slower)'],
    ['Confidence interval method', settings.ciMethod === 'percentile' ? 'Percentile bootstrap' : settings.ciMethod === 'bca' ? 'Bias-corrected and accelerated (BCa) bootstrap' : 'Studentized bootstrap'],
    ['Test type', settings.testType === 'twoTailed' ? 'Two-tailed' : 'One-tailed'],
    ['Significance level', settings.alpha],
    ['Random number generator', settings.seedMode === 'fixed' ? 'Fixed seed' : 'Random seed'],
    ['Seed', String(settings.seed)],
    ['Failed subsamples', raw.failed],
    ['Missing value treatment', SETTING_LABELS.missing[run.prepared.treatment]],
    ['Observations used', run.prepared.n],
    ['Weighting vector', run.prepared.weightName ?? '–'],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[s.weightingScheme]],
    ['Maximum number of iterations', s.maxIterations],
    ['Stop criterion', `10^-${s.stopCriterionExponent}`],
  ];
  if (settings.ciMethod === 'studentized') settingRows.push(['Inner subsamples (studentized)', settings.studentizedInner]);
  tables.setting = { id: 'setting', title: 'Setting', rows: settingRows.map((r) => r[0]), cols: ['Value'], data: settingRows.map((r) => [r[1]]) };
  const log = [
    `Bootstrapping with ${settings.subsamples} subsamples completed${elapsedMs !== undefined ? ` in ${(elapsedMs / 1000).toFixed(1)} s` : ''}.`,
    `p values from Student's t distribution with ${settings.subsamples - 1} degrees of freedom (${settings.testType === 'twoTailed' ? 'two-tailed' : 'one-tailed'}).`,
  ];
  const warnings: string[] = [];
  if (raw.failed > 0) warnings.push(`${raw.failed} subsample(s) could not be estimated and were excluded.`);
  if (!summary.fit && run.estimates.fit)
    log.push(
      run.prepared.treatment === 'pairwise'
        ? 'Model fit is not bootstrapped (Bollen–Stine) under pairwise deletion.'
        : !isSimplePlan(run.plan)
          ? 'Model fit is not bootstrapped (Bollen–Stine) for models estimated in stages (two-stage approaches, product indicators).'
          : 'Model fit is not bootstrapped.',
    );
  if (run.plan.stages.length > 1) log.push('Every subsample repeats all estimation stages (two-stage approaches).');
  tables.executionLog = { id: 'executionLog', title: 'Execution log', rows: [...log, ...warnings].map((_, i) => String(i + 1)), cols: ['Message'], data: [...log, ...warnings].map((m) => [m]) };

  // overlay
  // start from the point estimates of the original sample (R², AVE, reliability, f² ...), then add t / p values
  const bundle = buildPlsTables(run, datasetName);
  const base = bundle.overlay;
  const overlay: DiagramOverlay = {
    constructs: Object.fromEntries(Object.entries(base.constructs).map(([k, v]) => [k, { ...v }])),
    paths: Object.fromEntries(Object.entries(base.paths).map(([k, v]) => [k, { ...v }])),
    outer: Object.fromEntries(Object.entries(base.outer).map(([k, v]) => [k, { ...v }])),
  };
  raw.defs.forEach((d, q) => {
    const sm = summary.params[q];
    if (d.group === 'paths') overlay.paths[d.label] = { ...(overlay.paths[d.label] ?? {}), coef: sm.original, t: sm.t, p: sm.p, mean: sm.mean };
    if (d.group === 'r2') overlay.constructs[d.label] = { ...(overlay.constructs[d.label] ?? {}), r2: sm.original, tR2: sm.t, pR2: sm.p };
    if (d.group === 'loadings' || d.group === 'weights') {
      const [indicator, construct] = d.label.split(d.group === 'loadings' ? ' <- ' : ' -> ');
      const key = `${construct}|${indicator}`;
      const o = (overlay.outer[key] = overlay.outer[key] ?? {});
      if (d.group === 'loadings') Object.assign(o, { loading: sm.original, tLoading: sm.t, pLoading: sm.p });
      else Object.assign(o, { weight: sm.original, tWeight: sm.t, pWeight: sm.p });
    }
  });
  const histograms: Histogram[] = raw.defs.map((d, q) => ({ label: d.label, group: GROUP_TITLES[d.group], original: raw.original[q], ...summary.histograms[q] }));

  if (bundle.slopes.length) finalNav.push({ label: 'Simple slope analysis', view: 'simpleSlopes' });
  const nav: NavNode[] = [
    { label: 'Path model', view: 'diagram' },
    { label: 'Final results', children: finalNav },
    { label: 'Quality criteria', children: qualityNav },
    { label: 'Histograms', view: 'histograms' },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return {
    procedure: run.consistent ? 'cbootstrap' : 'bootstrap',
    title,
    createdAt: new Date().toISOString(),
    nav,
    tables,
    overlay,
    histograms,
    log,
    warnings,
    alpha: settings.alpha,
    slopes: bundle.slopes.length ? bundle.slopes : undefined,
  };
}
