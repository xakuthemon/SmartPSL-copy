/**
 * Engine-level model specification (UI-independent) and model checks.
 */

/** Mode A = reflective (construct -> indicators), Mode B = formative (indicators -> construct). */
export type MeasurementMode = 'A' | 'B';

/**
 * standard    – construct measured by dataset indicators;
 * interaction – moderating effect term built from 2–3 constructs (factors);
 * quadratic   – quadratic effect term of one construct;
 * hoc         – higher-order construct whose factors are its lower-order constructs.
 */
export type ConstructKind = 'standard' | 'interaction' | 'quadratic' | 'hoc';
export type InteractionMethod = 'twoStage' | 'productIndicator' | 'orthogonalizing';
/** Metric of the two-stage product term in the structural model. */
export type TermMetric = 'unstandardized' | 'standardized';
/** Indicator treatment before forming product indicators. */
export type IndicatorTreatment = 'standardized' | 'meanCentered' | 'unstandardized';
export type HocApproach = 'repeatedIndicators' | 'extendedRepeatedIndicators' | 'embeddedTwoStage' | 'disjointTwoStage';

export interface ConstructSpec {
  name: string;
  mode: MeasurementMode;
  indicators: string[];
  kind?: ConstructKind;
  /** interaction / quadratic: constituent constructs; hoc: lower-order constructs. */
  factors?: string[];
  method?: InteractionMethod;
  termMetric?: TermMetric;
  indicatorTreatment?: IndicatorTreatment;
  hocApproach?: HocApproach;
}

export const kindOf = (c: ConstructSpec): ConstructKind => c.kind ?? 'standard';
export const isTerm = (c: ConstructSpec): boolean => c.kind === 'interaction' || c.kind === 'quadratic';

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
  const err = (code: string, message: string, element?: string) => issues.push({ level: 'error', code, message, element });
  const warn = (code: string, message: string, element?: string) => issues.push({ level: 'warning', code, message, element });
  const names = model.constructs.map((c) => c.name);
  const byName = new Map(model.constructs.map((c) => [c.name, c]));
  if (model.constructs.length === 0) {
    err('empty', 'The model contains no constructs.');
    return issues;
  }
  const dup = names.filter((n, i) => names.indexOf(n) !== i);
  for (const d of new Set(dup)) err('duplicate-name', `Construct name "${d}" is used more than once.`, d);

  const hocs = model.constructs.filter((c) => kindOf(c) === 'hoc');
  const locOf = new Map<string, string>();
  for (const h of hocs)
    for (const l of h.factors ?? []) {
      if (locOf.has(l) && locOf.get(l) !== h.name) err('loc-shared', `Construct "${l}" is a lower-order construct of both "${locOf.get(l)}" and "${h.name}".`, l);
      locOf.set(l, h.name);
    }
  const twoStageHoc = (n: string) => {
    const c = byName.get(n);
    return !!c && kindOf(c) === 'hoc' && (c.hocApproach === 'embeddedTwoStage' || c.hocApproach === 'disjointTwoStage');
  };

  for (const c of model.constructs) {
    if (!c.name.trim()) err('no-name', 'A construct has an empty name.');
    const kind = kindOf(c);
    if (kind === 'standard') {
      if (c.indicators.length === 0) err('no-indicators', `Construct "${c.name}" has no indicators. Drag indicators from the indicator list onto it.`, c.name);
      const dupInd = c.indicators.filter((x, i) => c.indicators.indexOf(x) !== i);
      for (const d of new Set(dupInd)) err('duplicate-indicator', `Indicator "${d}" is assigned twice to construct "${c.name}".`, c.name);
      if (ctx.datasetColumns)
        for (const ind of c.indicators)
          if (!ctx.datasetColumns.includes(ind)) err('unknown-indicator', `Indicator "${ind}" of construct "${c.name}" is not in the dataset.`, c.name);
      if (c.mode === 'B' && c.indicators.length === 1)
        issues.push({ level: 'info', code: 'single-formative', message: `Construct "${c.name}" is formative with a single indicator; it is treated like a single-item construct.`, element: c.name });
      continue;
    }
    const factors = c.factors ?? [];
    if (new Set(factors).size !== factors.length) err('duplicate-factor', `"${c.name}" uses the same construct twice.`, c.name);
    for (const f of factors) {
      const fc = byName.get(f);
      if (!fc) err('unknown-factor', `"${c.name}" refers to the unknown construct "${f}".`, c.name);
      else if (isTerm(fc)) err('term-factor', `"${c.name}" cannot be built from the effect term "${f}".`, c.name);
      else if (kind === 'hoc' && kindOf(fc) === 'hoc') err('third-order', `"${c.name}": higher-order constructs of higher-order constructs are not supported.`, c.name);
    }
    if (kind === 'hoc') {
      if (factors.length < 2) err('hoc-locs', `Higher-order construct "${c.name}" needs at least two lower-order constructs.`, c.name);
      for (const l of factors)
        if (model.paths.some((p) => p.from === l || p.to === l))
          err('loc-paths', `Lower-order construct "${l}" of "${c.name}" must not have structural paths; connect the higher-order construct "${c.name}" instead.`, l);
      const hasPaths = model.paths.some((p) => p.from === c.name || p.to === c.name);
      if (!hasPaths && twoStageHoc(c.name))
        err('unconnected', `Higher-order construct "${c.name}" must be connected to other constructs for the two-stage approach.`, c.name);
      if (c.hocApproach === 'extendedRepeatedIndicators' && !model.paths.some((p) => p.to === c.name))
        issues.push({ level: 'info', code: 'eri-no-antecedent', message: `"${c.name}" has no antecedent constructs; the extended repeated indicators approach equals the repeated indicators approach.`, element: c.name });
      continue;
    }
    // interaction / quadratic term
    if (kind === 'interaction' && (factors.length < 2 || factors.length > 3)) err('term-factors', `Interaction term "${c.name}" needs two or three constructs.`, c.name);
    if (kind === 'quadratic' && factors.length !== 1) err('term-factors', `Quadratic term "${c.name}" needs exactly one construct.`, c.name);
    if (model.paths.some((p) => p.to === c.name)) err('term-incoming', `Effect term "${c.name}" cannot have incoming paths.`, c.name);
    const targets = model.paths.filter((p) => p.from === c.name).map((p) => p.to);
    for (const t of targets)
      for (const f of factors)
        if (!model.paths.some((p) => p.from === f && p.to === t))
          warn('missing-main-effect', `"${c.name}" -> "${t}": the main effect "${f}" -> "${t}" is not in the model.`, c.name);
    if ((c.method === 'productIndicator' || c.method === 'orthogonalizing') && factors.some(twoStageHoc))
      err('term-hoc', `"${c.name}": the product indicator and orthogonalizing approaches need indicators; use the two-stage approach with a two-stage higher-order construct.`, c.name);
    for (const f of factors)
      if (locOf.has(f) && twoStageHoc(locOf.get(f)!))
        err('term-loc', `"${c.name}" uses "${f}", a lower-order construct of a two-stage higher-order construct.`, c.name);
  }

  const connected = new Set<string>();
  const seen = new Set<string>();
  for (const p of model.paths) {
    if (!names.includes(p.from) || !names.includes(p.to)) {
      err('dangling-path', `Path ${p.from} -> ${p.to} refers to an unknown construct.`);
      continue;
    }
    if (p.from === p.to) err('self-loop', `Construct "${p.from}" has a path to itself.`, p.from);
    const key = `${p.from}\u0000${p.to}`;
    if (seen.has(key)) warn('duplicate-path', `Path ${p.from} -> ${p.to} is defined twice.`);
    seen.add(key);
    if (seen.has(`${p.to}\u0000${p.from}`)) err('reciprocal', `Constructs "${p.from}" and "${p.to}" have reciprocal paths; only recursive models are supported.`);
    connected.add(p.from);
    connected.add(p.to);
  }
  for (const h of hocs) {
    if ((h.factors ?? []).length) connected.add(h.name);
    for (const l of h.factors ?? []) connected.add(l);
  }
  if (model.constructs.length > 1) {
    for (const c of model.constructs)
      if (!connected.has(c.name)) err('unconnected', `Construct "${c.name}" is not connected to any other construct.`, c.name);
  } else {
    err('single-construct', 'The model needs at least two connected constructs.');
  }
  if (hasCycle(model)) err('cycle', 'The structural model contains a cycle; PLS-SEM requires a recursive model.');
  if (ctx.missingByColumn) {
    const used = new Set(model.constructs.filter((c) => kindOf(c) === 'standard').flatMap((c) => c.indicators));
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
    if (ctx.n < 3) err('too-few-cases', 'The dataset has fewer than 3 observations.');
    else if (ctx.n <= maxPred + 1) err('too-few-cases', `The dataset has too few observations (${ctx.n}) for the number of predictors.`);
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
