/**
 * Reports of the bootstrap multigroup analysis and of the permutation test with MICOM.
 */
import type { BootstrapSettings, ParamDef, ParamGroup } from '../bootstrap/bootstrap';
import { GROUP_IDS, GROUP_TITLES } from '../bootstrap/bootstrapReport';
import { ciLevels, formatLevel } from '../bootstrap/summary';
import type { MissingTreatment } from '../data/prepare';
import type { PlsAlgorithmSettings } from '../pls/core';
import { SETTING_LABELS } from '../report/plsReport';
import type { Cell, NavNode, ReportData, ResultTable, ThresholdRule } from '../report/types';
import type { GroupRun } from './groups';
import type { MgaResult } from './mga';
import type { MicomRow, PermutationPairResult, PermutationSettings } from './permutation';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);
const EMPTY_OVERLAY = { constructs: {}, paths: {}, outer: {} };
const ORDER: ParamGroup[] = ['paths', 'totalIndirect', 'specificIndirect', 'totalEffects', 'loadings', 'weights', 'r2', 'r2adj', 'f2', 'alpha', 'rhoA', 'rhoC', 'ave', 'htmt'];

/** Group sizes as defined and as used after missing value treatment. */
export interface GroupInfo {
  name: string;
  /** Rows of the dataset in the group definition. */
  rows: number;
}

function presentGroups(defs: ParamDef[]): ParamGroup[] {
  const present = new Set(defs.map((d) => d.group));
  return ORDER.filter((g) => present.has(g));
}

function indices(defs: ParamDef[], g: ParamGroup): number[] {
  return defs.map((d, q) => (d.group === g ? q : -1)).filter((q) => q >= 0);
}

function commonSettings(pls: PlsAlgorithmSettings, missing: MissingTreatment, consistent: boolean, datasetName: string): [string, Cell][] {
  return [
    ['Data file', datasetName],
    ['Algorithm', consistent ? 'Consistent PLS-SEM (PLSc)' : 'PLS-SEM'],
    ['Missing value treatment', `${SETTING_LABELS.missing[missing]} (within each group)`],
    ['Weighting scheme', SETTING_LABELS.weightingScheme[pls.weightingScheme]],
    ['Maximum number of iterations', pls.maxIterations],
    ['Stop criterion', `10^-${pls.stopCriterionExponent}`],
  ];
}

function settingTable(rows: [string, Cell][]): ResultTable {
  return { id: 'setting', title: 'Setting', rows: rows.map((r) => r[0]), cols: ['Value'], data: rows.map((r) => [r[1]]), integerCols: [0] };
}

function groupSizeTable(info: GroupInfo[], runs: GroupRun[], failed?: number[]): ResultTable {
  return {
    id: 'groupSizes',
    title: 'Group sizes',
    rows: info.map((g) => g.name),
    cols: ['Cases in the group', 'Cases used', ...(failed ? ['Failed subsamples'] : [])],
    data: info.map((g, i) => [g.rows, runs[i].run.prepared.n, ...(failed ? [failed[i]] : [])]),
    integerCols: [0, 1, 2],
  };
}

function logTable(messages: string[]): ResultTable {
  return { id: 'executionLog', title: 'Execution log', rows: messages.map((_, i) => String(i + 1)), cols: ['Message'], data: messages.map((m) => [m]) };
}

// ---------------------------------------------------------------- bootstrap MGA

export function buildMgaReport(
  mga: MgaResult,
  runs: GroupRun[],
  info: GroupInfo[],
  bs: BootstrapSettings,
  pls: PlsAlgorithmSettings,
  missing: MissingTreatment,
  consistent: boolean,
  title: string,
  datasetName = 'Dataset',
  elapsedMs?: number,
): ReportData {
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const names = mga.groups.map((g) => g.name);
  const two = names.length === 2;
  const pl = mga.pairs.map((p) => [names[p.a], names[p.b]] as const);
  const [lo, hi] = ciLevels(bs.alpha, bs.testType);
  const groups = presentGroups(mga.defs);
  const navMga: NavNode[] = [];
  const navPar: NavNode[] = [];
  const navWelch: NavNode[] = [];
  for (const g of groups) {
    const idx = indices(mga.defs, g);
    const rows = idx.map((q) => mga.defs[q].label);
    const id = GROUP_IDS[g];
    const orig = two ? [`Original (${names[0]})`, `Original (${names[1]})`] : [];
    const origData = (q: number): Cell[] => (two ? [nn(mga.groups[0].summary[q].original), nn(mga.groups[1].summary[q].original)] : []);
    add({
      id: `mga:${id}`,
      title: `${GROUP_TITLES[g]} - Bootstrap MGA`,
      rows,
      cols: [...orig, ...pl.flatMap(([a, b]) => [`Difference (${a} - ${b})`, `1-tailed (${a} vs ${b}) p value`, `2-tailed (${a} vs ${b}) p value`])],
      data: idx.map((q) => [...origData(q), ...mga.pairs.flatMap((p) => [nn(p.rows[q].diff), nn(p.rows[q].pMga), nn(p.rows[q].pMgaTwo)])]),
      threshold: [...orig.map(() => 'none' as ThresholdRule), ...pl.flatMap(() => ['none', 'pmga', 'pvalue'] as ThresholdRule[])],
      note: `PLS-MGA (Henseler et al. 2009) on ${bs.subsamples} subsamples per group: the 1-tailed p value is significant at α = ${bs.alpha} if p < ${bs.alpha} or p > ${1 - bs.alpha}; 2-tailed p = 2·min(p, 1 − p).`,
    });
    add({
      id: `par:${id}`,
      title: `${GROUP_TITLES[g]} - Parametric test`,
      rows,
      cols: pl.flatMap(([a, b]) => [`Difference (${a} - ${b})`, `t value (|${a} vs ${b}|)`, `p value (${a} vs ${b})`]),
      data: idx.map((q) => mga.pairs.flatMap((p) => [nn(p.rows[q].diff), nn(p.rows[q].tParametric), nn(p.rows[q].pParametric)])),
      threshold: pl.flatMap(() => ['none', 'none', 'pvalue'] as ThresholdRule[]),
      note: 't = (θ_A − θ_B) / [√(((n_A − 1)²·SE_A² + (n_B − 1)²·SE_B²) / (n_A + n_B − 2)) · √(1/n_A + 1/n_B)], df = n_A + n_B − 2, two-tailed; SE = bootstrap standard deviation.',
    });
    add({
      id: `welch:${id}`,
      title: `${GROUP_TITLES[g]} - Welch-Satterthwaite test`,
      rows,
      cols: pl.flatMap(([a, b]) => [`Difference (${a} - ${b})`, `t value (|${a} vs ${b}|)`, `df (${a} vs ${b})`, `p value (${a} vs ${b})`]),
      data: idx.map((q) => mga.pairs.flatMap((p) => [nn(p.rows[q].diff), nn(p.rows[q].tWelch), nn(p.rows[q].dfWelch), nn(p.rows[q].pWelch)])),
      threshold: pl.flatMap(() => ['none', 'none', 'none', 'pvalue'] as ThresholdRule[]),
      note: 't = (θ_A − θ_B) / √(((n_A − 1)/n_A)·SE_A² + ((n_B − 1)/n_B)·SE_B²), Welch–Satterthwaite degrees of freedom, two-tailed; SE = bootstrap standard deviation.',
    });
    navMga.push({ label: GROUP_TITLES[g], tableId: `mga:${id}` });
    navPar.push({ label: GROUP_TITLES[g], tableId: `par:${id}` });
    navWelch.push({ label: GROUP_TITLES[g], tableId: `welch:${id}` });
  }
  const navGroups: NavNode[] = mga.groups.map((grp, gi) => ({
    label: grp.name,
    children: groups.map((g) => {
      const idx = indices(mga.defs, g);
      const id = `g${gi}:${GROUP_IDS[g]}`;
      add({
        id,
        title: `${GROUP_TITLES[g]} - ${grp.name}`,
        rows: idx.map((q) => mga.defs[q].label),
        cols: ['Original sample (O)', 'Sample mean (M)', 'Standard deviation (STDEV)', 'T statistics (|O/STDEV|)', 'P values', formatLevel(lo), formatLevel(hi), `Bias corrected ${formatLevel(lo)}`, `Bias corrected ${formatLevel(hi)}`],
        data: idx.map((q) => {
          const s = grp.summary[q];
          return [nn(s.original), nn(s.mean), nn(s.sd), nn(s.t), nn(s.p), nn(s.ciLow), nn(s.ciHigh), nn(s.bcLow), nn(s.bcHigh)];
        }),
        threshold: ['none', 'none', 'none', 'none', 'pvalue'],
        note: `Group "${grp.name}", n = ${grp.n}; percentile and bias-corrected bootstrap confidence intervals.`,
      });
      return { label: GROUP_TITLES[g], tableId: id };
    }),
  }));
  add(
    settingTable([
      ['Groups', names.join(', ')],
      ['Subsamples per group', bs.subsamples],
      ['Test type (group results)', bs.testType === 'twoTailed' ? 'Two tailed' : 'One tailed'],
      ['Significance level', bs.alpha],
      ['Random seed', bs.seed],
      ...commonSettings(pls, missing, consistent, datasetName),
    ]),
  );
  add(groupSizeTable(info, runs, mga.groups.map((g) => g.failed)));
  const log = [
    `Bootstrap MGA: ${names.length} groups, ${mga.pairs.length} comparison(s), ${bs.subsamples} subsamples per group (the k-th group, counted from 0, draws with seed ${bs.seed} + k).`,
    ...(elapsedMs !== undefined ? [`Elapsed time: ${(elapsedMs / 1000).toFixed(1)} s.`] : []),
  ];
  add(logTable([...log, ...mga.warnings]));
  const nav: NavNode[] = [
    { label: 'Bootstrap MGA', children: navMga },
    { label: 'Parametric test', children: navPar },
    { label: 'Welch-Satterthwaite test', children: navWelch },
    { label: 'Bootstrapping per group', children: navGroups },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Group sizes', tableId: 'groupSizes' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: consistent ? 'cmga' : 'mga', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: EMPTY_OVERLAY, log, warnings: mga.warnings, alpha: bs.alpha };
}

// ---------------------------------------------------------------- permutation and MICOM

const yesNo = (b: boolean): Cell => (b ? 'Yes' : 'No');

export function buildPermutationReport(
  pairs: PermutationPairResult[],
  runs: GroupRun[],
  info: GroupInfo[],
  ps: PermutationSettings,
  pls: PlsAlgorithmSettings,
  missing: MissingTreatment,
  consistent: boolean,
  title: string,
  datasetName = 'Dataset',
  warnings: string[] = [],
  elapsedMs?: number,
): ReportData {
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  const one = pairs.length === 1;
  const lo = formatLevel(ps.alpha / 2);
  const hi = formatLevel(1 - ps.alpha / 2);
  const defs = pairs[0].defs;
  const navPerm: NavNode[] = presentGroups(defs).map((g) => {
    const idx = indices(defs, g);
    const id = `perm:${GROUP_IDS[g]}`;
    const tag = (p: PermutationPairResult) => (one ? '' : `${p.a} vs ${p.b}: `);
    add({
      id,
      title: `${GROUP_TITLES[g]} - Permutation test`,
      rows: idx.map((q) => defs[q].label),
      cols: [
        ...(one ? [`Original (${pairs[0].a})`, `Original (${pairs[0].b})`] : []),
        ...pairs.flatMap((p) => [`Original difference (${p.a} - ${p.b})`, `Permutation mean difference (${p.a} - ${p.b})`, `${tag(p)}${lo}`, `${tag(p)}${hi}`, `Permutation p value (${p.a} vs ${p.b})`]),
      ],
      data: idx.map((q) => [
        ...(one ? [nn(pairs[0].rows[q].originalA), nn(pairs[0].rows[q].originalB)] : []),
        ...pairs.flatMap((p) => {
          const r = p.rows[q];
          return [nn(r.diff), nn(r.permMean), nn(r.low), nn(r.high), nn(r.p)];
        }),
      ]),
      threshold: [...(one ? (['none', 'none'] as ThresholdRule[]) : []), ...pairs.flatMap(() => ['none', 'none', 'none', 'none', 'pvalue'] as ThresholdRule[])],
      note: `Two-tailed permutation test (Chin & Dibbern 2010), ${ps.permutations} permutations: p = share of permutations with |difference| ≥ |original difference|.`,
    });
    return { label: GROUP_TITLES[g], tableId: id };
  });
  const navMicom: NavNode[] = [];
  pairs.forEach((p, k) => {
    if (!p.micom) return;
    const m = p.micom;
    const vs = `${p.a} vs ${p.b}`;
    const rows = m.step2.map((r) => r.construct);
    const step3 = (id: string, title: string, list: MicomRow[], first: string, verdict: string, note: string) =>
      add({
        id,
        title,
        rows,
        cols: [first, 'Permutation mean difference', lo, hi, 'Permutation p value', verdict],
        data: list.map((r) => [nn(r.original), nn(r.permMean), nn(r.low), nn(r.high), nn(r.p), yesNo(r.invariant)]),
        threshold: ['none', 'none', 'none', 'none', 'none', 'none'],
        note,
      });
    add({
      id: `micom2:${k}`,
      title: `MICOM step 2: compositional invariance (${vs})`,
      rows,
      cols: ['Original correlation', 'Correlation permutation mean', formatLevel(ps.alpha), 'Permutation p value', 'Compositional invariance'],
      data: m.step2.map((r) => [nn(r.original), nn(r.permMean), nn(r.low), nn(r.p), yesNo(r.invariant)]),
      note: `c = correlation between the composite scores of the pooled data computed with the weights of ${p.a} and of ${p.b}. Invariant if c ≥ the ${formatLevel(ps.alpha)} quantile of the permuted correlations; p = share of permuted correlations ≤ c.`,
    });
    step3(`micom3a:${k}`, `MICOM step 3a: equality of composite mean values (${vs})`, m.means, `Original difference (${p.a} - ${p.b})`, 'Equal mean values', `Difference of the mean pooled composite scores (pooled weights). Equal if the original difference lies within the ${lo}–${hi} permutation interval.`);
    step3(`micom3b:${k}`, `MICOM step 3b: equality of composite variances (${vs})`, m.variances, `Original difference (${p.a} - ${p.b})`, 'Equal variances', `Difference of the logarithms of the pooled composite score variances. Equal if the original difference lies within the ${lo}–${hi} permutation interval.`);
    add({
      id: `micomSummary:${k}`,
      title: `Measurement invariance (${vs})`,
      rows,
      cols: ['Configural invariance', 'Compositional invariance', 'Equal mean values', 'Equal variances', 'Measurement invariance'],
      data: m.step2.map((r, j) => {
        const comp = r.invariant;
        const full = comp && m.means[j].invariant && m.variances[j].invariant;
        return ['Yes', yesNo(comp), yesNo(m.means[j].invariant), yesNo(m.variances[j].invariant), full ? 'Full' : comp ? 'Partial' : 'Not established'];
      }),
      note: 'Configural invariance (step 1) holds by design: both groups use the same model, indicators, data treatment and algorithm settings. Partial invariance (steps 1 and 2) allows comparing path coefficients across groups; full invariance also requires equal means and variances (step 3).',
    });
    const children: NavNode[] = [
      { label: 'Step 2: compositional invariance', tableId: `micom2:${k}` },
      { label: 'Step 3a: equal mean values', tableId: `micom3a:${k}` },
      { label: 'Step 3b: equal variances', tableId: `micom3b:${k}` },
      { label: 'Summary', tableId: `micomSummary:${k}` },
    ];
    if (one) navMicom.push(...children);
    else navMicom.push({ label: vs, children });
  });
  add(
    settingTable([
      ['Groups', runs.map((r) => r.name).join(', ')],
      ['Permutations per comparison', ps.permutations],
      ['Significance level', ps.alpha],
      ['Random seed', ps.seed],
      ...commonSettings(pls, missing, consistent, datasetName),
    ]),
  );
  add(groupSizeTable(info, runs));
  const log = [
    `Permutation test: ${pairs.length} comparison(s), ${ps.permutations} permutations each, group sizes kept.`,
    ...(elapsedMs !== undefined ? [`Elapsed time: ${(elapsedMs / 1000).toFixed(1)} s.`] : []),
  ];
  add(logTable([...log, ...warnings]));
  const nav: NavNode[] = [
    { label: 'Permutation test', children: navPerm },
    ...(navMicom.length ? [{ label: 'MICOM', children: navMicom }] : []),
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Group sizes', tableId: 'groupSizes' }, { label: 'Execution log', tableId: 'executionLog' }] },
  ];
  return { procedure: consistent ? 'cpermutation' : 'permutation', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: EMPTY_OVERLAY, log, warnings, alpha: ps.alpha };
}
