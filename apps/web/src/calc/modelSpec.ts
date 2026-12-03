import { checkModel, type ModelIssue, type ModelSpec } from '@latentis/engine';
import type { DatasetItem, ModelContent } from '../state/types';
import { parsedDataset } from '../data/datasets';

/** UI model -> engine model specification (constructs referenced by name). */
export function toModelSpec(m: ModelContent): ModelSpec {
  const byId = new Map(m.constructs.map((c) => [c.id, c.name]));
  return {
    constructs: m.constructs.map((c) => {
      if (!c.kind || c.kind === 'standard') return { name: c.name, mode: c.mode, indicators: [...c.indicators] };
      const factors = (c.factors ?? []).map((id) => byId.get(id) ?? `#${id}`);
      if (c.kind === 'hoc') return { name: c.name, mode: c.mode, indicators: [], kind: 'hoc' as const, factors, hocApproach: c.hocApproach ?? 'repeatedIndicators' };
      return {
        name: c.name,
        mode: 'A' as const,
        indicators: [],
        kind: c.kind,
        factors,
        method: c.method ?? 'twoStage',
        termMetric: c.termMetric ?? 'unstandardized',
        indicatorTreatment: c.indicatorTreatment ?? 'standardized',
      };
    }),
    paths: m.paths.filter((p) => byId.has(p.from) && byId.has(p.to)).map((p) => ({ from: byId.get(p.from)!, to: byId.get(p.to)! })),
  };
}

/** Model check before a run (construct without indicators, unconnected constructs, missing values, mode problems ...). */
export function validate(m: ModelContent, dataset: DatasetItem | null): ModelIssue[] {
  if (!dataset) return [{ level: 'error', code: 'no-data', message: 'The model is not linked to a dataset. Select a dataset in the model properties.' }];
  const parsed = parsedDataset(dataset);
  const missingByColumn: Record<string, number> = {};
  parsed.names.forEach((n, i) => (missingByColumn[n] = parsed.missing[i] + parsed.nonNumeric[i]));
  const issues = checkModel(toModelSpec(m), { datasetColumns: parsed.names, missingByColumn, n: parsed.n });
  const nonNum = m.constructs.flatMap((c) => c.indicators).filter((i) => parsed.nonNumeric[parsed.names.indexOf(i)] > 0);
  if (nonNum.length)
    issues.push({ level: 'warning', code: 'non-numeric', message: `Non-numeric cells in ${[...new Set(nonNum)].join(', ')} are treated as missing values.` });
  for (const c of m.constructs) {
    if ((c.kind ?? 'standard') === 'standard' && c.mode === 'B' && c.indicators.length > 1) {
      // formative block with perfectly collinear indicators cannot be estimated
      const cols = c.indicators.map((i) => parsed.columns[parsed.names.indexOf(i)]).filter(Boolean);
      for (let a = 0; a < cols.length; a++)
        for (let b = 0; b < a; b++) {
          let same = true;
          for (let r = 0; r < cols[a].length && same; r++) if (cols[a][r] !== cols[b][r] && !(Number.isNaN(cols[a][r]) && Number.isNaN(cols[b][r]))) same = false;
          if (same) issues.push({ level: 'error', code: 'collinear', message: `Formative construct "${c.name}" has identical indicators (${c.indicators[a]}, ${c.indicators[b]}); Mode B weights cannot be estimated.`, element: c.name });
        }
    }
  }
  return issues;
}
