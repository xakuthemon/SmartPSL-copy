/**
 * Engine-level model specification (UI-independent) and model checks.
 */

/** Mode A = reflective (construct -> indicators), Mode B = formative (indicators -> construct). */
export type MeasurementMode = 'A' | 'B';

export interface ConstructSpec {
  name: string;
  mode: MeasurementMode;
  indicators: string[];
}

export interface PathSpec {
  from: string;
  to: string;
}

export interface ModelSpec {
  constructs: ConstructSpec[];
  paths: PathSpec[];
}

export type IssueLevel = 'error' | 'warning' | 'info';

export interface ModelIssue {
  level: IssueLevel;
  code: string;
  message: string;
  element?: string;
}

export interface ModelCheckContext {
  /** Names of columns available in the dataset. */
  datasetColumns?: string[];
  /** Missing cell counts per dataset column. */
  missingByColumn?: Record<string, number>;
  /** Number of observations. */
  n?: number;
}

/** Validate a model before estimation. Errors block the calculation. */
export function checkModel(model: ModelSpec, ctx: ModelCheckContext = {}): ModelIssue[] {
  const issues: ModelIssue[] = [];
  const names = model.constructs.map((c) => c.name);
  if (model.constructs.length === 0) {
    issues.push({ level: 'error', code: 'empty', message: 'The model contains no constructs.' });
    return issues;
  }
  const dup = names.filter((n, i) => names.indexOf(n) !== i);
  for (const d of new Set(dup)) issues.push({ level: 'error', code: 'duplicate-name', message: `Construct name "${d}" is used more than once.`, element: d });
  for (const c of model.constructs) {
    if (!c.name.trim()) issues.push({ level: 'error', code: 'no-name', message: 'A construct has an empty name.' });
    if (c.indicators.length === 0)
      issues.push({ level: 'error', code: 'no-indicators', message: `Construct "${c.name}" has no indicators. Drag indicators from the indicator list onto it.`, element: c.name });
    const dupInd = c.indicators.filter((x, i) => c.indicators.indexOf(x) !== i);
    for (const d of new Set(dupInd))
      issues.push({ level: 'error', code: 'duplicate-indicator', message: `Indicator "${d}" is assigned twice to construct "${c.name}".`, element: c.name });
    if (ctx.datasetColumns) {
      for (const ind of c.indicators)
        if (!ctx.datasetColumns.includes(ind))
          issues.push({ level: 'error', code: 'unknown-indicator', message: `Indicator "${ind}" of construct "${c.name}" is not in the dataset.`, element: c.name });
    }
    if (c.mode === 'B' && c.indicators.length === 1)
      issues.push({ level: 'info', code: 'single-formative', message: `Construct "${c.name}" is formative with a single indicator; it is treated like a single-item construct.`, element: c.name });
  }
  const connected = new Set<string>();
  const seen = new Set<string>();
  for (const p of model.paths) {
    if (!names.includes(p.from) || !names.includes(p.to)) {
      issues.push({ level: 'error', code: 'dangling-path', message: `Path ${p.from} -> ${p.to} refers to an unknown construct.` });
      continue;
    }
    if (p.from === p.to) issues.push({ level: 'error', code: 'self-loop', message: `Construct "${p.from}" has a path to itself.`, element: p.from });
    const key = `${p.from}\u0000${p.to}`;
    if (seen.has(key)) issues.push({ level: 'warning', code: 'duplicate-path', message: `Path ${p.from} -> ${p.to} is defined twice.` });
    seen.add(key);
    if (seen.has(`${p.to}\u0000${p.from}`)) issues.push({ level: 'error', code: 'reciprocal', message: `Constructs "${p.from}" and "${p.to}" have reciprocal paths; only recursive models are supported.` });
    connected.add(p.from);
    connected.add(p.to);
  }
  if (model.constructs.length > 1) {
    for (const c of model.constructs)
      if (!connected.has(c.name))
        issues.push({ level: 'error', code: 'unconnected', message: `Construct "${c.name}" is not connected to any other construct.`, element: c.name });
  } else {
    issues.push({ level: 'error', code: 'single-construct', message: 'The model needs at least two connected constructs.' });
  }
  if (hasCycle(model)) issues.push({ level: 'error', code: 'cycle', message: 'The structural model contains a cycle; PLS-SEM requires a recursive model.' });
  if (ctx.missingByColumn) {
    const used = new Set(model.constructs.flatMap((c) => c.indicators));
    const withMissing = [...used].filter((u) => (ctx.missingByColumn?.[u] ?? 0) > 0);
    if (withMissing.length)
      issues.push({
        level: 'info',
        code: 'missing-values',
        message: `${withMissing.length} indicator(s) contain missing values (${withMissing.slice(0, 6).join(', ')}${withMissing.length > 6 ? ', …' : ''}). They are handled by the selected missing value treatment.`,
      });
  }
  if (ctx.n !== undefined) {
    const maxPred = Math.max(0, ...model.constructs.map((c) => model.paths.filter((p) => p.to === c.name).length));
    if (ctx.n < 3) issues.push({ level: 'error', code: 'too-few-cases', message: 'The dataset has fewer than 3 observations.' });
    else if (ctx.n <= maxPred + 1)
      issues.push({ level: 'error', code: 'too-few-cases', message: `The dataset has too few observations (${ctx.n}) for the number of predictors.` });
  }
  return issues;
}

export function hasCycle(model: ModelSpec): boolean {
  const names = model.constructs.map((c) => c.name);
  const adj = new Map<string, string[]>(names.map((n) => [n, []]));
  for (const p of model.paths) adj.get(p.from)?.push(p.to);
  const state = new Map<string, number>();
  const visit = (n: string): boolean => {
    const s = state.get(n) ?? 0;
    if (s === 1) return true;
    if (s === 2) return false;
    state.set(n, 1);
    for (const m of adj.get(n) ?? []) if (visit(m)) return true;
    state.set(n, 2);
    return false;
  };
  return names.some((n) => visit(n));
}

/** Unique indicator names used by the model, in order of first appearance. */
export function modelIndicators(model: ModelSpec): string[] {
  const out: string[] = [];
  for (const c of model.constructs) for (const i of c.indicators) if (!out.includes(i)) out.push(i);
  return out;
}

/** Topological order of constructs (predecessors first); ties keep model order. */
export function topologicalOrder(model: ModelSpec): string[] {
  const names = model.constructs.map((c) => c.name);
  const indeg = new Map(names.map((n) => [n, 0]));
  for (const p of model.paths) indeg.set(p.to, (indeg.get(p.to) ?? 0) + 1);
  const out: string[] = [];
  const ready = names.filter((n) => indeg.get(n) === 0);
  while (ready.length) {
    const n = ready.shift()!;
    out.push(n);
    for (const p of model.paths)
      if (p.from === n) {
        indeg.set(p.to, indeg.get(p.to)! - 1);
        if (indeg.get(p.to) === 0) ready.push(p.to);
      }
  }
  return out.length === names.length ? out : names;
}
