/**
 * Compiles a user model with effect terms (interaction, quadratic) and higher-order constructs
 * into a sequence of estimation stages over plain constructs.
 *
 * Stages (only those needed are created):
 *  1. HOC stage (two-stage HOCs): repeated-indicator model (embedded) or model with the
 *     lower-order constructs in place of the HOC (disjoint); exports LOC scores.
 *  2. Main-effects stage (two-stage terms): final structure without effect terms; exports the
 *     scores of the term constituents.
 *  3. Final stage: HOCs resolved, effect terms as single-indicator constructs (two-stage) or with
 *     product indicators (product indicator / orthogonalizing approach).
 */
import {
  isTerm,
  kindOf,
  modelIndicators,
  type ConstructSpec,
  type HocApproach,
  type IndicatorTreatment,
  type InteractionMethod,
  type MeasurementMode,
  type ModelSpec,
  type PathSpec,
} from './model';

export interface DerivedFactor {
  /** 'score': standardized construct score of an earlier stage; 'indicator': raw (prepared) indicator column. */
  source: 'score' | 'indicator';
  name: string;
  stage?: number;
}

export interface DerivedColumn {
  name: string;
  factors: DerivedFactor[];
  /** Treatment of indicator factors before multiplication (scores are already standardized). */
  treatment: IndicatorTreatment;
  /** Orthogonalizing approach: residualize the product on these raw indicator columns. */
  orthogonalizeOn?: string[];
}

export interface StagePlan {
  label: string;
  /** Plain constructs only; indicators may be derived column names. */
  model: ModelSpec;
  /** Derived columns used by this stage's model. */
  derived: DerivedColumn[];
  /** True when a later stage needs this stage's construct scores. */
  exportScores: boolean;
}

export interface TermInfo {
  name: string;
  kind: 'interaction' | 'quadratic';
  factors: string[];
  method: InteractionMethod;
  /** Two-stage term entered in its unstandardized metric (product of standardized scores). */
  unstandardized: boolean;
  /** Name of the single derived indicator (two-stage) or the product indicators. */
  columns: string[];
  targets: string[];
}

export interface HocInfo {
  name: string;
  locs: string[];
  mode: MeasurementMode;
  approach: HocApproach;
  /** Two-stage approaches: names of the LOC score columns (indicators of the HOC in the final stage). */
  scoreColumns?: string[];
}

export interface EstimationPlan {
  stages: StagePlan[];
  /** Dataset columns required by any stage. */
  rawIndicators: string[];
  terms: TermInfo[];
  hocs: HocInfo[];
}

const isTwoStageHoc = (c: ConstructSpec) => c.hocApproach === 'embeddedTwoStage' || c.hocApproach === 'disjointTwoStage';

function addPath(paths: PathSpec[], from: string, to: string) {
  if (from !== to && !paths.some((p) => p.from === from && p.to === to)) paths.push({ from, to });
}

/** Plain-construct model and plan for a user model. Throws on unsupported combinations. */
export function compilePlan(spec: ModelSpec): EstimationPlan {
  const byName = new Map(spec.constructs.map((c) => [c.name, c]));
  const hocs = spec.constructs.filter((c) => kindOf(c) === 'hoc');
  const terms = spec.constructs.filter(isTerm);
  const standard = spec.constructs.filter((c) => kindOf(c) === 'standard');
  const rawIndicators = modelIndicators({ constructs: standard, paths: [] });
  // derived indicator names only need to be unique among indicators (constructs have their own namespace)
  const used = new Set<string>(rawIndicators);
  const uniqueName = (base: string, suffix: string) => {
    let name = used.has(base) ? `${base} (${suffix})` : base;
    let k = 2;
    while (used.has(name)) name = `${base} (${suffix} ${k++})`;
    used.add(name);
    return name;
  };

  const twoStageHocs = hocs.filter(isTwoStageHoc);
  const twoStageTerms = terms.filter((t) => (t.method ?? 'twoStage') === 'twoStage');
  const userPaths = spec.paths.filter((p) => byName.has(p.from) && byName.has(p.to));
  const termPaths = userPaths.filter((p) => isTerm(byName.get(p.from)!));
  const basePaths = userPaths.filter((p) => !isTerm(byName.get(p.from)!) && !isTerm(byName.get(p.to)!));

  // ---------- HOC resolution
  const hocInfo: HocInfo[] = hocs.map((h) => ({ name: h.name, locs: [...(h.factors ?? [])], mode: h.mode, approach: h.hocApproach ?? 'repeatedIndicators' }));
  const repeatedIndicators = (h: ConstructSpec) => {
    const out: string[] = [];
    for (const l of h.factors ?? []) for (const i of byName.get(l)?.indicators ?? []) if (!out.includes(i)) out.push(i);
    return out;
  };
  /** Standard constructs + HOCs as repeated-indicator constructs, with HOC–LOC relations as paths. */
  const repeatedHoc = (h: ConstructSpec, constructs: ConstructSpec[], paths: PathSpec[], extended: boolean) => {
    constructs.push({ name: h.name, mode: h.mode, indicators: repeatedIndicators(h) });
    for (const l of h.factors ?? []) {
      if (h.mode === 'A') addPath(paths, h.name, l);
      else addPath(paths, l, h.name);
    }
    if (extended)
      for (const p of basePaths.filter((q) => q.to === h.name)) for (const l of h.factors ?? []) addPath(paths, p.from, l);
  };

  let hocStage = -1;
  const stages: StagePlan[] = [];
  if (twoStageHocs.length) {
    const constructs: ConstructSpec[] = [];
    const paths: PathSpec[] = [];
    for (const c of standard) constructs.push({ name: c.name, mode: c.mode, indicators: [...c.indicators] });
    for (const p of basePaths) {
      const from = byName.get(p.from)!;
      const to = byName.get(p.to)!;
      // disjoint HOCs are replaced by their LOCs
      const fromList = kindOf(from) === 'hoc' && from.hocApproach === 'disjointTwoStage' ? from.factors ?? [] : [p.from];
      const toList = kindOf(to) === 'hoc' && to.hocApproach === 'disjointTwoStage' ? to.factors ?? [] : [p.to];
      for (const a of fromList) for (const b of toList) addPath(paths, a, b);
    }
    for (const h of hocs) {
      if (h.hocApproach === 'disjointTwoStage') continue;
      repeatedHoc(h, constructs, paths, h.hocApproach === 'extendedRepeatedIndicators');
    }
    hocStage = stages.length;
    stages.push({ label: 'Stage 1: lower-order constructs', model: { constructs, paths }, derived: [], exportScores: true });
    for (const info of hocInfo)
      if (info.approach === 'embeddedTwoStage' || info.approach === 'disjointTwoStage') info.scoreColumns = info.locs.map((l) => uniqueName(l, 'score'));
  }
  const locScoreDerived: DerivedColumn[] = [];
  for (const info of hocInfo)
    info.scoreColumns?.forEach((col, t) => locScoreDerived.push({ name: col, factors: [{ source: 'score', name: info.locs[t], stage: hocStage }], treatment: 'unstandardized' }));

  /** Final-structure model without effect terms. */
  const resolvedBase = (): { constructs: ConstructSpec[]; paths: PathSpec[] } => {
    const twoStageLocs = new Set(twoStageHocs.flatMap((h) => h.factors ?? []));
    const constructs: ConstructSpec[] = [];
    const paths: PathSpec[] = [];
    for (const c of standard) if (!twoStageLocs.has(c.name)) constructs.push({ name: c.name, mode: c.mode, indicators: [...c.indicators] });
    for (const p of basePaths) addPath(paths, p.from, p.to);
    for (const h of hocs) {
      const info = hocInfo.find((x) => x.name === h.name)!;
      if (info.scoreColumns) constructs.push({ name: h.name, mode: h.mode, indicators: [...info.scoreColumns] });
      else repeatedHoc(h, constructs, paths, h.hocApproach === 'extendedRepeatedIndicators');
    }
    // keep a stable, readable order: user order first
    const order = spec.constructs.map((c) => c.name);
    constructs.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
    return { constructs, paths };
  };

  let mainStage = -1;
  if (twoStageTerms.length) {
    const base = resolvedBase();
    mainStage = stages.length;
    stages.push({
      label: 'Stage 1: main effects model',
      model: base,
      derived: locScoreDerived.filter((d) => base.constructs.some((c) => c.indicators.includes(d.name))),
      exportScores: true,
    });
  }

  // ---------- final stage
  const final = resolvedBase();
  const derived: DerivedColumn[] = [...locScoreDerived];
  const finalNames = new Set(final.constructs.map((c) => c.name));
  const termInfo: TermInfo[] = [];
  for (const t of terms) {
    const factors = [...(t.factors ?? [])];
    for (const f of factors)
      if (!finalNames.has(f)) throw new Error(`"${t.name}" uses "${f}", which is not part of the estimated model.`);
    const kind = t.kind as 'interaction' | 'quadratic';
    const method = t.method ?? 'twoStage';
    const facts = kind === 'quadratic' ? [factors[0], factors[0]] : factors;
    let columns: string[];
    if (method === 'twoStage') {
      const col = uniqueName(t.name, 'term');
      derived.push({ name: col, factors: facts.map((f) => ({ source: 'score' as const, name: f, stage: mainStage })), treatment: 'unstandardized' });
      columns = [col];
    } else {
      const indicatorSets = facts.map((f) => final.constructs.find((c) => c.name === f)!.indicators);
      const combos: string[][] = [[]];
      for (const set of indicatorSets) {
        const next: string[][] = [];
        for (const c of combos) for (const i of set) next.push([...c, i]);
        combos.splice(0, combos.length, ...next);
      }
      // quadratic: products of indicator pairs without duplicates (x1*x2 == x2*x1)
      const seenCombos = new Set<string>();
      const unique = combos.filter((c) => {
        const key = kind === 'quadratic' ? [...c].sort().join('\u0000') : c.join('\u0000');
        if (seenCombos.has(key)) return false;
        seenCombos.add(key);
        return true;
      });
      const treatment = t.indicatorTreatment ?? 'standardized';
      const orthOn = method === 'orthogonalizing' ? [...new Set(indicatorSets.flat())] : undefined;
      columns = unique.map((c) => {
        const col = uniqueName(c.join(' x '), 'product');
        derived.push({ name: col, factors: c.map((i) => ({ source: 'indicator' as const, name: i })), treatment, orthogonalizeOn: orthOn });
        return col;
      });
      if (indicatorSets.some((s) => s.some((i) => !rawIndicators.includes(i))))
        throw new Error(`"${t.name}": product indicators need dataset indicators for every construct.`);
    }
    final.constructs.push({ name: t.name, mode: 'A', indicators: columns });
    const targets = termPaths.filter((p) => p.from === t.name).map((p) => p.to);
    for (const target of targets) addPath(final.paths, t.name, target);
    termInfo.push({ name: t.name, kind, factors, method, unstandardized: method === 'twoStage' && (t.termMetric ?? 'unstandardized') === 'unstandardized', columns, targets });
  }
  const order = spec.constructs.map((c) => c.name);
  final.constructs.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
  const finalIndicators = new Set(modelIndicators(final));
  stages.push({ label: 'Final model', model: final, derived: derived.filter((d) => finalIndicators.has(d.name)), exportScores: false });
  return { stages, rawIndicators, terms: termInfo, hocs: hocInfo };
}

/** True when the plan is a single stage on raw indicators (fast path for resampling). */
export function isSimplePlan(plan: EstimationPlan): boolean {
  return plan.stages.length === 1 && plan.stages[0].derived.length === 0;
}
