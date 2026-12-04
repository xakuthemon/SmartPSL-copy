/**
 * Principal component analysis report.
 */
import { completeMoments, prepareData, type DataSource, type MissingTreatment } from '../data/prepare';
import { SETTING_LABELS } from '../report/plsReport';
import { logTable, settingTable } from '../report/resampleTables';
import type { Cell, NavNode, ReportData, ResultTable } from '../report/types';
import { computePca, type PcaResult, type PcaSettings } from './pca';

const nn = (v: number): Cell => (Number.isFinite(v) ? v : null);

export const PCA_ROTATION_LABEL: Record<PcaSettings['rotation'], string> = { none: 'None', varimax: 'Varimax (Kaiser normalization)', quartimax: 'Quartimax (Kaiser normalization)', promax: 'Promax' };

export interface PcaRun {
  pca: PcaResult;
  treatment: MissingTreatment;
  totalRows: number;
  settings: PcaSettings;
}

export function runPca(data: DataSource, indicators: string[], missing: MissingTreatment, settings: PcaSettings): PcaRun {
  if (indicators.length < 2) throw new Error('PCA needs at least two indicators.');
  const prepared = prepareData(data, indicators, missing === 'pairwise' ? 'casewise' : missing);
  const mom = completeMoments(prepared.columns);
  return { pca: computePca(indicators, mom.S, prepared.n, settings), treatment: prepared.treatment, totalRows: prepared.totalRows, settings };
}

export function buildPcaReport(run: PcaRun, title: string, datasetName = 'Dataset'): ReportData {
  const r = run.pca;
  const p = r.names.length;
  const comp = Array.from({ length: r.m }, (_, c) => `Component ${c + 1}`);
  const T: Record<string, ResultTable> = {};
  const add = (t: ResultTable) => (T[t.id] = t);
  let cum = 0;
  add({
    id: 'eigenvalues',
    title: 'Total variance explained',
    rows: r.eigenvalues.map((_, i) => `Component ${i + 1}`),
    cols: ['Eigenvalue', '% of variance', 'Cumulative %', 'Extracted'],
    data: r.eigenvalues.map((v, i) => {
      cum += (100 * v) / p;
      return [nn(v), nn((100 * v) / p), nn(cum), i < r.m ? 'Yes' : ''];
    }),
    corner: 'Component',
    note: run.settings.extraction === 'kaiser' ? 'Components with an eigenvalue greater than 1 are extracted (Kaiser criterion).' : `${r.m} component(s) extracted.`,
  });
  add({ id: 'loadings', title: 'Component matrix (unrotated loadings)', rows: r.names, cols: comp, data: r.loadings.map((row) => row.map(nn)), threshold: 'loading', corner: 'Indicator' });
  const rotated = run.settings.rotation !== 'none' && r.m > 1;
  if (rotated) {
    add({
      id: 'rotated',
      title: run.settings.rotation === 'promax' ? 'Pattern matrix (promax)' : `Rotated component matrix (${run.settings.rotation})`,
      rows: r.names,
      cols: comp,
      data: r.rotated.map((row) => row.map(nn)),
      threshold: 'loading',
      corner: 'Indicator',
      note: `${r.rotationIterations} rotation iteration(s).`,
    });
    if (r.structure) add({ id: 'structure', title: 'Structure matrix (promax)', rows: r.names, cols: comp, data: r.structure.map((row) => row.map(nn)), threshold: 'loading', corner: 'Indicator' });
    if (r.componentCorrelations)
      add({ id: 'componentCorrelations', title: 'Component correlation matrix', rows: comp, cols: comp, data: r.componentCorrelations.map((row) => row.map(nn)), matrix: { sep: ' <-> ', valueTitle: 'Correlation', lowerOnly: true } });
    let c2 = 0;
    add({
      id: 'rotatedSS',
      title: 'Rotation sums of squared loadings',
      rows: comp,
      cols: run.settings.rotation === 'promax' ? ['Sum of squared loadings'] : ['Sum of squared loadings', '% of variance', 'Cumulative %'],
      data: r.rotatedSS.map((v) => {
        c2 += (100 * v) / p;
        return run.settings.rotation === 'promax' ? [nn(v)] : [nn(v), nn((100 * v) / p), nn(c2)];
      }),
      corner: 'Component',
      note: run.settings.rotation === 'promax' ? 'With correlated components the sums of squares cannot be added to the total variance.' : undefined,
    });
  }
  add({ id: 'communalities', title: 'Communalities', rows: r.names, cols: ['Initial', 'Extraction'], data: r.communalities.map((v) => [1, nn(v)]), corner: 'Indicator' });
  add({ id: 'scoreCoefficients', title: 'Component score coefficient matrix', rows: r.names, cols: comp, data: r.scoreCoefficients.map((row) => row.map(nn)), corner: 'Indicator', note: 'Regression method: R⁻¹ × (rotated) loadings (structure matrix for promax).' });
  add({
    id: 'kmo',
    title: 'KMO and Bartlett’s test',
    rows: ['Kaiser-Meyer-Olkin measure of sampling adequacy', 'Bartlett’s test of sphericity: approx. chi-square', 'df', 'P value'],
    cols: ['Value'],
    data: [[nn(r.kmo)], [nn(r.bartlett.chi2)], [r.bartlett.df], [nn(r.bartlett.p)]],
    corner: 'Test',
  });
  add({ id: 'msa', title: 'Measures of sampling adequacy (MSA)', rows: r.names, cols: ['MSA'], data: r.msa.map((v) => [nn(v)]), corner: 'Indicator' });
  add({ id: 'correlations', title: 'Indicator correlations', rows: r.names, cols: r.names, data: r.R.map((row) => row.map(nn)), matrix: { sep: ' <-> ', valueTitle: 'Correlation', lowerOnly: true } });
  add(
    settingTable([
      ['Data file', datasetName],
      ['Indicators', p],
      ['Extraction', run.settings.extraction === 'kaiser' ? 'Eigenvalue > 1' : `Fixed number of components (${run.settings.components})`],
      ['Rotation', PCA_ROTATION_LABEL[run.settings.rotation]],
      ...(run.settings.rotation === 'promax' ? ([['Promax power (kappa)', run.settings.kappa]] as [string, Cell][]) : []),
      ['Missing value treatment', SETTING_LABELS.missing[run.treatment]],
      ['Observations used', r.n],
    ]),
  );
  const log = [`PCA of ${p} indicators: ${r.m} component(s) extracted, explaining ${((100 * r.eigenvalues.slice(0, r.m).reduce((a, b) => a + b, 0)) / p).toFixed(1)}% of the variance.`];
  if (rotated && r.m === 1) log.push('A single component cannot be rotated.');
  add(logTable(log));
  const nav: NavNode[] = [
    {
      label: 'Final results',
      children: [
        { label: 'Total variance explained', tableId: 'eigenvalues' },
        { label: 'Component matrix', tableId: 'loadings' },
        ...(rotated ? [{ label: run.settings.rotation === 'promax' ? 'Pattern matrix' : 'Rotated component matrix', tableId: 'rotated' }] : []),
        ...(T.structure ? [{ label: 'Structure matrix', tableId: 'structure' }] : []),
        ...(T.componentCorrelations ? [{ label: 'Component correlations', tableId: 'componentCorrelations' }] : []),
        ...(rotated ? [{ label: 'Rotation sums of squared loadings', tableId: 'rotatedSS' }] : []),
        { label: 'Communalities', tableId: 'communalities' },
        { label: 'Component score coefficients', tableId: 'scoreCoefficients' },
      ],
    },
    {
      label: 'Quality criteria',
      children: [
        { label: 'KMO and Bartlett’s test', tableId: 'kmo' },
        { label: 'Measures of sampling adequacy', tableId: 'msa' },
      ],
    },
    { label: 'Algorithm', children: [{ label: 'Setting', tableId: 'setting' }, { label: 'Execution log', tableId: 'executionLog' }] },
    { label: 'Model and data', children: [{ label: 'Indicator correlations', tableId: 'correlations' }] },
  ];
  return { procedure: 'pca', title, createdAt: new Date().toISOString(), nav, tables: T, overlay: { constructs: {}, paths: {}, outer: {} }, log, warnings: [] };
}
