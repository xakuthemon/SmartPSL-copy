import { useMemo, useState } from 'react';
import { Play, RotateCcw, Settings2 } from 'lucide-react';
import { compilePlan, inverseSquareRootN, isSimplePlan, type CiMethod, type PlsAlgorithmSettings, type PredictionApproach, type ProcedureId, type RepetitionAggregation } from '@latentis/engine';
import { DEFAULT_CALC, findDataset, findModel, mergeCalcSettings, useApp } from '../state/store';
import type { CalcSettings, DataGroup, ModelItem } from '../state/types';
import { preflight, startCalculation } from '../calc/runner';
import { toModelSpec } from '../calc/modelSpec';
import { isConsistent, isCrossValidation, isGroupAnalysis, needsData, PROCEDURE_LABEL, supportsWeighting, usesBootstrap } from '../calc/procedures';
import { datasetDescriptives, groupRows, parsedDataset } from '../data/datasets';
import { Dialog } from './Dialog';
import { IssueList } from './IssueList';
import { Num, Radio } from './fields';
import { CtaTab, FimixTab, NcaTab, PosTab } from './MethodTabs';

type TabId = 'bootstrap' | 'plsc' | 'ipma' | 'copula' | 'sampleSize' | 'predict' | 'cvpat' | 'comparison' | 'groups' | 'permutation' | 'nca' | 'cta' | 'fimix' | 'pos' | 'pls' | 'missing' | 'weighting';

/** Endogenous constructs of the model (names), in model order. */
function endogenous(model: ModelItem): string[] {
  const spec = toModelSpec(model);
  return spec.constructs.filter((c) => spec.paths.some((p) => p.to === c.name)).map((c) => c.name);
}

/** True when the model has interaction / quadratic terms or higher-order constructs (estimated in stages). */
function hasStagedConstructs(model: ModelItem): boolean {
  return toModelSpec(model).constructs.some((c) => (c.kind ?? 'standard') !== 'standard');
}

/** True when the model is estimated in one stage on the raw indicators (no effect terms, no two-stage HOCs). */
function isSingleStage(model: ModelItem): boolean {
  try {
    return isSimplePlan(compilePlan(toModelSpec(model)));
  } catch {
    return true; // model errors are reported by the model check
  }
}

/** Ten-times rule of PLS-POS: 10 × the largest number of arrows pointing at a construct. */
function tenTimesRule(model: ModelItem): number {
  const spec = toModelSpec(model);
  let m = 0;
  for (const c of spec.constructs) {
    if (c.mode === 'B') m = Math.max(m, c.indicators.length);
    m = Math.max(m, spec.paths.filter((p) => p.to === c.name).length);
  }
  return 10 * Math.max(1, m);
}

type PredictForm = CalcSettings['predict'];

/** Cross-validation settings shared by PLSpredict and CVPAT. */
function CvSettings({ ps, onChange, aggregation }: { ps: PredictForm; onChange: (p: Partial<PredictForm>) => void; aggregation: boolean }) {
  return (
    <>
      <div className="field">
        <label>Number of folds</label>
        <Num value={ps.folds} min={2} step={1} onChange={(v) => onChange({ folds: v })} />
        <span className="hint">Every case is predicted once per repetition by the model estimated on the other k − 1 folds.</span>
      </div>
      <div className="field">
        <label>Number of repetitions</label>
        <Num value={ps.repetitions} min={1} step={1} onChange={(v) => onChange({ repetitions: v })} />
        <span className="hint">Each repetition splits the cases into folds anew.</span>
      </div>
      <div className="field">
        <label>Prediction approach</label>
        <Radio<PredictionApproach>
          name="approach"
          value={ps.approach}
          onChange={(v) => onChange({ approach: v })}
          options={[
            ['earliestAntecedents', 'Earliest antecedents (EA): from the exogenous constructs (default)'],
            ['directAntecedents', 'Direct antecedents (DA): from the predecessors’ observed scores'],
          ]}
        />
      </div>
      {aggregation && (
        <div className="field">
          <label>Combine repetitions by</label>
          <Radio<RepetitionAggregation>
            name="aggregation"
            value={ps.aggregation}
            onChange={(v) => onChange({ aggregation: v })}
            options={[
              ['predictions', 'Averaging each case’s predictions (default)'],
              ['metrics', 'Averaging the metrics of the repetitions'],
            ]}
          />
        </div>
      )}
      <div className="field">
        <label>Random number generator</label>
        <div className="col" style={{ gap: 6 }}>
          <Radio
            name="cvseed"
            value={ps.seedMode}
            onChange={(v) => onChange({ seedMode: v })}
            options={[
              ['fixed', 'Fixed seed (reproducible)'],
              ['random', 'Random seed'],
            ]}
          />
          {ps.seedMode === 'fixed' && (
            <div className="row">
              <span className="muted">Seed</span>
              <Num value={ps.seed} step={1} onChange={(v) => onChange({ seed: v })} />
            </div>
          )}
        </div>
      </div>
    </>
  );
}

/** Data groups of the dataset to compare (every pair of the selected groups). */
function GroupPicker({ groups, sizes, selected, onChange }: { groups: DataGroup[]; sizes: number[]; selected: string[]; onChange: (ids: string[]) => void }) {
  const k = selected.length;
  return (
    <div className="field" style={{ alignItems: 'start' }}>
      <label>Data groups</label>
      <div className="col" style={{ gap: 6 }}>
        <div className="radio-group">
          {groups.length === 0 && <span className="faint">The dataset has no data groups yet. Define them in the data view (Data groups tab).</span>}
          {groups.map((g, i) => (
            <label key={g.id} className="check">
              <input
                type="checkbox"
                checked={selected.includes(g.id)}
                onChange={(e) => onChange(e.target.checked ? groups.filter((x) => x.id === g.id || selected.includes(x.id)).map((x) => x.id) : selected.filter((x) => x !== g.id))}
              />{' '}
              {g.name} <span className="faint">(n = {sizes[i]})</span>
            </label>
          ))}
        </div>
        {groups.length > 0 && <span className="hint">{k >= 2 ? `${(k * (k - 1)) / 2} pairwise comparison${k > 2 ? 's' : ''}.` : 'Select two or more groups; every pair is compared.'}</span>}
      </div>
    </div>
  );
}

export function CalcDialog({ procedure, modelId }: { procedure: ProcedureId; modelId: string }) {
  const model = useApp((s) => findModel(s.projects, modelId)?.model);
  const project = useApp((s) => findModel(s.projects, modelId)?.project);
  const dataset = useApp((s) => (model ? findDataset(s.projects, model.datasetId)?.dataset : undefined));
  const close = useApp((s) => s.closeDialog);
  const endo = useMemo(() => (model ? endogenous(model) : []), [model]);
  const [st, setSt] = useState<CalcSettings>(() => {
    const merged = mergeCalcSettings(model?.lastSettings);
    // targets that no longer exist fall back to the defaults
    if (!endo.includes(merged.ipma.target)) merged.ipma = { ...merged.ipma, target: endo[endo.length - 1] ?? '' };
    if (!endo.includes(merged.nca.target)) merged.nca = { ...merged.nca, target: endo[endo.length - 1] ?? '' };
    if (!endo.includes(merged.pos.target)) merged.pos = { ...merged.pos, target: endo[endo.length - 1] ?? '' };
    const kept = merged.copula.targets.filter((t) => endo.includes(t));
    merged.copula = { targets: kept.length ? kept : [...endo] };
    // groups of another dataset (or deleted ones) are dropped; with fewer than two left, all groups are preselected
    const dsGroups = dataset?.groups ?? [];
    const sel = dsGroups.filter((g) => merged.groups.selected.includes(g.id)).map((g) => g.id);
    merged.groups = { selected: sel.length >= 2 ? sel : dsGroups.map((g) => g.id) };
    return merged;
  });
  const FIRST_TAB: Partial<Record<ProcedureId, TabId>> = {
    bootstrap: 'bootstrap',
    cbootstrap: 'bootstrap',
    plsc: 'plsc',
    ipma: 'ipma',
    copula: 'copula',
    sampleSize: 'sampleSize',
    predict: 'predict',
    cvpat: 'cvpat',
    modelComparison: 'comparison',
    mga: 'groups',
    cmga: 'groups',
    permutation: 'permutation',
    cpermutation: 'permutation',
    nca: 'nca',
    cta: 'cta',
    fimix: 'fimix',
    pos: 'pos',
  };
  const [tab, setTab] = useState<TabId>(FIRST_TAB[procedure] ?? 'pls');
  /** Other models of the project on the same dataset (CVPAT competitor, model comparison). */
  const siblings = useMemo(() => (project && model ? project.models.filter((m) => m.id !== model.id && m.datasetId === model.datasetId) : []), [project, model]);
  const compared = useMemo(
    () =>
      procedure === 'cvpat'
        ? siblings.filter((m) => m.id === st.cvpat.compareWith)
        : procedure === 'modelComparison'
          ? siblings.filter((m) => st.modelComparison.others.includes(m.id))
          : [],
    [procedure, siblings, st.cvpat.compareWith, st.modelComparison.others],
  );
  /** Model comparison: constructs endogenous in every compared model (in the order of this model). */
  const commonEndo = useMemo(() => endo.filter((n) => compared.every((m) => endogenous(m).includes(n))), [endo, compared]);
  const mcTarget = commonEndo.includes(st.modelComparison.target) ? st.modelComparison.target : (commonEndo[commonEndo.length - 1] ?? '');
  const issues = useMemo(() => {
    if (!needsData(procedure)) return [];
    const own = preflight(modelId);
    const others = compared.flatMap((m) =>
      preflight(m.id)
        .filter((i) => i.level === 'error')
        .map((i) => ({ ...i, message: `${m.name}: ${i.message}` })),
    );
    return [...own, ...others];
  }, [modelId, procedure, compared]);
  const cores = navigator.hardwareConcurrency || 1;
  const groupAnalysis = isGroupAnalysis(procedure);
  const dsGroups = useMemo(() => dataset?.groups ?? [], [dataset]);
  const groupSizes = useMemo(() => {
    if (!dataset || !groupAnalysis) return [];
    try {
      return dsGroups.map((g) => groupRows(dataset, g).filter(Boolean).length);
    } catch {
      return dsGroups.map(() => 0);
    }
  }, [dataset, dsGroups, groupAnalysis]);
  const selectedGroups = dsGroups.filter((g) => st.groups.selected.includes(g.id));

  const pls = (patch: Partial<PlsAlgorithmSettings>) => setSt((s) => ({ ...s, pls: { ...s.pls, ...patch } }));
  const bs = (patch: Partial<CalcSettings['bootstrap']>) => setSt((s) => ({ ...s, bootstrap: { ...s.bootstrap, ...patch } }));
  const perm = (patch: Partial<CalcSettings['permutation']>) => setSt((s) => ({ ...s, permutation: { ...s.permutation, ...patch } }));
  const setGroups = (ids: string[]) => setSt((s) => ({ ...s, groups: { selected: ids } }));
  const nca = (patch: Partial<CalcSettings['nca']>) => setSt((s) => ({ ...s, nca: { ...s.nca, ...patch } }));
  const cta = (patch: Partial<CalcSettings['cta']>) => setSt((s) => ({ ...s, cta: { ...s.cta, ...patch } }));
  const fimix = (patch: Partial<CalcSettings['fimix']>) => setSt((s) => ({ ...s, fimix: { ...s.fimix, ...patch } }));
  const pos = (patch: Partial<CalcSettings['pos']>) => setSt((s) => ({ ...s, pos: { ...s.pos, ...patch } }));

  /** PLS-POS: number of cases, automatic minimum segment size and candidate pre-segmentation variables (non-indicator columns with 2–10 values). */
  const posInfo = useMemo(() => {
    if (!model || !dataset || procedure !== 'pos') return { n: 0, autoMinSize: 10, variables: [] as { name: string; distinct: number }[] };
    try {
      const p = parsedDataset(dataset);
      const used = new Set(model.constructs.flatMap((c) => c.indicators));
      const variables = p.names.flatMap((name, k) => {
        if (used.has(name)) return [];
        const distinct = new Set(Array.from(p.columns[k]).filter((v) => Number.isFinite(v))).size;
        return distinct >= 2 && distinct <= 10 ? [{ name, distinct }] : [];
      });
      return { n: p.columns[0]?.length ?? 0, autoMinSize: tenTimesRule(model), variables };
    } catch {
      return { n: 0, autoMinSize: 10, variables: [] };
    }
  }, [model, dataset, procedure]);

  const missingCount = useMemo(() => {
    if (!model || !dataset) return 0;
    try {
      const p = parsedDataset(dataset);
      const used = new Set(model.constructs.flatMap((c) => c.indicators));
      let k = 0;
      p.names.forEach((n, i) => used.has(n) && (k += p.missing[i] + p.nonNumeric[i]));
      return k;
    } catch {
      return 0;
    }
  }, [model, dataset]);

  /** WPLS: candidate weighting columns (not indicators of the model) and a summary of the selected one. */
  const weightable = supportsWeighting(procedure);
  const weightInfo = useMemo(() => {
    if (!model || !dataset) return { columns: [] as string[], stats: null };
    try {
      const p = parsedDataset(dataset);
      const used = new Set(model.constructs.flatMap((c) => c.indicators));
      const columns = p.names.filter((n) => !used.has(n));
      const k = columns.includes(st.weighting.variable) ? p.names.indexOf(st.weighting.variable) : -1;
      if (k < 0) return { columns, stats: null };
      let missing = 0, negative = 0, zero = 0, min = Infinity, max = -Infinity;
      for (const v of p.columns[k]) {
        if (!Number.isFinite(v)) {
          missing++;
          continue;
        }
        if (v < 0) negative++;
        if (v === 0) zero++;
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
      return { columns, stats: { missing, negative, zero, min, max, n: p.columns[k].length } };
    } catch {
      return { columns: [] as string[], stats: null };
    }
  }, [model, dataset, st.weighting.variable]);
  const weightVar = weightable ? st.weighting.variable : '';

  const pairs = useMemo(() => model?.constructs.flatMap((c) => c.indicators.map((i) => ({ key: `${c.name}|${i}`, c: c.name, i }))) ?? [], [model]);
  const ipmaRows = useMemo(() => {
    if (!model || !dataset || procedure !== 'ipma') return [];
    try {
      const desc = new Map(datasetDescriptives(dataset).map((x) => [x.name, x]));
      const seen = new Set<string>();
      return model.constructs.flatMap((c) =>
        c.indicators.filter((i) => !seen.has(i) && (seen.add(i), true)).map((i) => ({ c: c.name, i, observedMin: desc.get(i)?.observedMin ?? NaN, observedMax: desc.get(i)?.observedMax ?? NaN })),
      );
    } catch {
      return [];
    }
  }, [model, dataset, procedure]);
  const setScale = (name: string, key: 'min' | 'max', v: number) => {
    if (!dataset) return;
    const cur = { ...dataset.scale[name] };
    if (!Number.isFinite(v)) delete cur[key];
    else cur[key] = v;
    useApp.getState().updateDataset(dataset.id, { scale: { ...dataset.scale, [name]: cur } });
  };
  const ss = st.sampleSize;
  const ssResult = procedure === 'sampleSize' && ss.betaMin > 0 && ss.betaMin < 1 && ss.alpha > 0 && ss.alpha < 0.5 && ss.power > 0.5 && ss.power < 1 ? inverseSquareRootN(ss.betaMin, ss.alpha, ss.power, ss.tails) : null;

  const errors: string[] = [];
  if (needsData(procedure)) {
    if (!Number.isInteger(st.pls.maxIterations) || st.pls.maxIterations < 0) errors.push('Maximum iterations must be a whole number ≥ 0.');
    if (!Number.isInteger(st.pls.stopCriterionExponent) || st.pls.stopCriterionExponent < 1 || st.pls.stopCriterionExponent > 15)
      errors.push('Stop criterion exponent must be a whole number between 1 and 15.');
  }
  if (procedure === 'ipma' && !st.ipma.target) errors.push('Select the target construct (the model needs an endogenous construct).');
  if (procedure === 'copula' && !st.copula.targets.length) errors.push('Select at least one dependent variable.');
  if (procedure === 'sampleSize' && !ssResult) errors.push('Enter |β_min| in (0, 1), α in (0, 0.5) and power in (0.5, 1).');
  if (isCrossValidation(procedure)) {
    const ps = st.predict;
    if (!Number.isInteger(ps.folds) || ps.folds < 2) errors.push('Use a whole number of at least 2 folds.');
    if (!Number.isInteger(ps.repetitions) || ps.repetitions < 1) errors.push('Use a whole number of at least 1 repetition.');
    if (ps.seedMode === 'fixed' && !Number.isInteger(ps.seed)) errors.push('The seed must be a whole number.');
    if (st.missing === 'pairwise') errors.push('Out-of-sample prediction needs complete cases: choose mean replacement or casewise deletion (Missing values tab).');
    for (const m of model ? [model, ...compared] : [])
      if (hasStagedConstructs(m)) errors.push(`${m.name}: out-of-sample prediction is not available for models with interaction / quadratic terms or higher-order constructs.`);
  }
  if (procedure === 'cvpat' && !(st.cvpat.alpha > 0 && st.cvpat.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
  if (procedure === 'modelComparison') {
    if (!compared.length) errors.push('Select at least one other model that uses the same dataset.');
    else if (!mcTarget) errors.push('The selected models have no endogenous construct in common.');
  }
  if (usesBootstrap(procedure)) {
    if (!Number.isInteger(st.bootstrap.subsamples) || st.bootstrap.subsamples < 10) errors.push('Use at least 10 subsamples.');
    if (!(st.bootstrap.alpha > 0 && st.bootstrap.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
    if (st.bootstrap.seedMode === 'fixed' && !Number.isInteger(st.bootstrap.seed)) errors.push('The seed must be a whole number.');
    if (!groupAnalysis && st.bootstrap.ciMethod === 'studentized' && (!Number.isInteger(st.bootstrap.studentizedInner) || st.bootstrap.studentizedInner < 10))
      errors.push('Use at least 10 inner subsamples for the studentized interval.');
  }
  if (groupAnalysis) {
    if (selectedGroups.length < 2) errors.push(dsGroups.length < 2 ? 'Define at least two data groups for the dataset (data view, Data groups tab).' : 'Select at least two data groups.');
    selectedGroups.forEach((g) => {
      const n = groupSizes[dsGroups.indexOf(g)] ?? 0;
      if (n < 3) errors.push(`Group "${g.name}" has ${n} case(s); each group needs at least 3.`);
    });
  }
  if (procedure === 'permutation' || procedure === 'cpermutation') {
    const ps = st.permutation;
    if (!Number.isInteger(ps.permutations) || ps.permutations < 10) errors.push('Use at least 10 permutations.');
    if (!(ps.alpha > 0 && ps.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
    if (ps.seedMode === 'fixed' && !Number.isInteger(ps.seed)) errors.push('The seed must be a whole number.');
  }

  const whole = (v: number, lo: number, hi = Infinity) => Number.isInteger(v) && v >= lo && v <= hi;
  const level = (a: number) => a > 0 && a < 0.5;
  if (procedure === 'nca') {
    const v = st.nca;
    if (!v.target) errors.push('Select the outcome (the model needs an endogenous construct).');
    if (!whole(v.steps, 1, 100)) errors.push('The number of bottleneck steps must be a whole number from 1 to 100.');
    if (!whole(v.permutations, 0)) errors.push('The number of permutations must be a whole number ≥ 0.');
    if (!level(v.alpha)) errors.push('The significance level must be between 0 and 0.5.');
    if (v.permutations > 0 && v.seedMode === 'fixed' && !Number.isInteger(v.seed)) errors.push('The seed must be a whole number.');
  }
  if (procedure === 'cta') {
    const v = st.cta;
    if (!whole(v.subsamples, 10)) errors.push('Use at least 10 subsamples.');
    if (!level(v.alpha)) errors.push('The significance level must be between 0 and 0.5.');
    if (v.seedMode === 'fixed' && !Number.isInteger(v.seed)) errors.push('The seed must be a whole number.');
  }
  if (procedure === 'fimix' || (procedure === 'pos' && st.pos.start === 'fimix')) {
    const v = st.fimix;
    const tag = procedure === 'pos' ? 'FIMIX-PLS settings (initial separation): ' : '';
    if (procedure === 'fimix' && !whole(v.segments, 1, 20)) errors.push('The number of segments must be a whole number from 1 to 20.');
    if (!whole(v.maxIterations, 1)) errors.push(`${tag}The maximum number of iterations must be a whole number ≥ 1.`);
    if (!whole(v.stopExponent, 1, 15)) errors.push(`${tag}The stop criterion exponent must be a whole number from 1 to 15.`);
    if (!whole(v.repetitions, 1)) errors.push(`${tag}Use at least one repetition.`);
    if (v.seedMode === 'fixed' && !Number.isInteger(v.seed)) errors.push(`${tag}The seed must be a whole number.`);
  }
  if (procedure === 'pos') {
    const v = st.pos;
    const minSize = v.minSize > 0 ? v.minSize : posInfo.autoMinSize;
    if (!whole(v.segments, 2, 10)) errors.push('The number of segments must be a whole number from 2 to 10.');
    if (!whole(v.maxIterations, 1)) errors.push('The maximum number of iterations must be a whole number ≥ 1.');
    if (!whole(v.searchDepth, 0)) errors.push('The search depth must be a whole number ≥ 0.');
    if (!whole(v.minSize, 0)) errors.push('The minimum segment size must be a whole number ≥ 0.');
    else if (whole(v.segments, 2, 10) && posInfo.n && v.segments * minSize > posInfo.n)
      errors.push(`${v.segments} segments of at least ${minSize} cases need ${v.segments * minSize} cases; the dataset has ${posInfo.n}. Lower the minimum segment size or the number of segments.`);
    if (v.criterion === 'target' && !v.target) errors.push('Select the target construct of the optimization criterion.');
    if (v.start === 'variable') {
      const pv = posInfo.variables.find((x) => x.name === v.variable);
      if (!pv) errors.push('Select a pre-segmentation variable (a non-indicator column with 2 to 10 distinct values).');
      else if (pv.distinct !== v.segments) errors.push(`"${pv.name}" has ${pv.distinct} distinct values; set the number of segments to ${pv.distinct}.`);
    }
    if (v.start === 'random' && v.seedMode === 'fixed' && !Number.isInteger(v.seed)) errors.push('The seed must be a whole number.');
  }
  if ((procedure === 'fimix' || procedure === 'pos') && model && !isSingleStage(model))
    errors.push(`${PROCEDURE_LABEL[procedure]} is not available for models with interaction / quadratic terms or two-stage higher-order constructs.`);

  if (weightVar) {
    const ws = weightInfo.stats;
    if (!ws) errors.push(`The weighting variable "${weightVar}" is not a non-indicator column of the dataset.`);
    else {
      if (ws.negative) errors.push(`The weighting variable "${weightVar}" has ${ws.negative} negative value(s); case weights must be ≥ 0.`);
      if (ws.missing === ws.n || ws.max <= 0) errors.push(`The weighting variable "${weightVar}" has no positive weights.`);
    }
    if (st.missing === 'pairwise') errors.push('Weighted PLS (WPLS) needs mean replacement or casewise deletion (Missing values tab).');
  }

  const start = () => {
    if (errors.length || issues.some((i) => i.level === 'error')) return;
    close();
    void startCalculation(procedure, modelId, {
      ...st,
      cvpat: procedure === 'cvpat' ? { ...st.cvpat, compareWith: compared[0]?.id ?? '' } : st.cvpat,
      modelComparison: procedure === 'modelComparison' ? { others: compared.map((m) => m.id), target: mcTarget } : st.modelComparison,
      groups: groupAnalysis ? { selected: selectedGroups.map((g) => g.id) } : st.groups,
    });
  };

  const common: [TabId, string][] = [
    ['pls', 'PLS-SEM algorithm'],
    ['missing', 'Missing values'],
    ['weighting', 'Weighting'],
  ];
  const tabs: [TabId, string][] =
    procedure === 'sampleSize'
      ? [['sampleSize', 'Minimum sample size']]
      : [
          ...(procedure === 'ipma' ? ([['ipma', 'IPMA']] as [TabId, string][]) : []),
          ...(procedure === 'copula' ? ([['copula', 'Gaussian copula']] as [TabId, string][]) : []),
          ...(procedure === 'predict' ? ([['predict', 'PLSpredict']] as [TabId, string][]) : []),
          ...(procedure === 'cvpat' ? ([['cvpat', 'CVPAT']] as [TabId, string][]) : []),
          ...(procedure === 'modelComparison' ? ([['comparison', 'Model comparison']] as [TabId, string][]) : []),
          ...(procedure === 'mga' || procedure === 'cmga' ? ([['groups', 'Multigroup analysis']] as [TabId, string][]) : []),
          ...(procedure === 'permutation' || procedure === 'cpermutation' ? ([['permutation', 'Permutation']] as [TabId, string][]) : []),
          ...(procedure === 'nca' ? ([['nca', 'NCA']] as [TabId, string][]) : []),
          ...(procedure === 'cta' ? ([['cta', 'CTA-PLS']] as [TabId, string][]) : []),
          ...(procedure === 'fimix' ? ([['fimix', 'FIMIX-PLS']] as [TabId, string][]) : []),
          ...(procedure === 'pos' ? ([['pos', 'PLS-POS']] as [TabId, string][]) : []),
          ...(usesBootstrap(procedure) ? ([['bootstrap', 'Bootstrapping']] as [TabId, string][]) : []),
          ...(isConsistent(procedure) ? ([['plsc', 'Consistent PLS-SEM']] as [TabId, string][]) : []),
          ...common,
        ];

  return (
    <Dialog
      title={`${PROCEDURE_LABEL[procedure]}${model ? ` — ${model.name}` : ''}`}
      icon={<Settings2 />}
      onClose={close}
      footer={
        <>
          <label className="check">
            <input type="checkbox" checked={st.openReport} onChange={(e) => setSt((s) => ({ ...s, openReport: e.target.checked }))} /> Open report
          </label>
          <button
            type="button"
            className="btn"
            title="Restore the default settings"
            onClick={() =>
              setSt({
                ...DEFAULT_CALC,
                pls: { ...DEFAULT_CALC.pls },
                bootstrap: { ...DEFAULT_CALC.bootstrap },
                ipma: { ...DEFAULT_CALC.ipma, target: endo[endo.length - 1] ?? '' },
                copula: { targets: [...endo] },
                sampleSize: { ...DEFAULT_CALC.sampleSize },
                predict: { ...DEFAULT_CALC.predict },
                cvpat: { ...DEFAULT_CALC.cvpat },
                modelComparison: { ...DEFAULT_CALC.modelComparison, others: [...st.modelComparison.others] },
                groups: { selected: [...st.groups.selected] },
                permutation: { ...DEFAULT_CALC.permutation },
                nca: { ...DEFAULT_CALC.nca, target: endo[endo.length - 1] ?? '' },
                cta: { ...DEFAULT_CALC.cta },
                fimix: { ...DEFAULT_CALC.fimix },
                pos: { ...DEFAULT_CALC.pos, target: endo[endo.length - 1] ?? '' },
              })
            }
          >
            <RotateCcw /> Defaults
          </button>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={errors.length > 0 || issues.some((i) => i.level === 'error')} onClick={start}>
            <Play /> Start calculation
          </button>
        </>
      }
    >
      <div className="dlg-tabs" role="tablist">
        {tabs.map(([id, label]) => (
          <button key={id} type="button" role="tab" className={`dlg-tab ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
      </div>
      {issues.length > 0 && <IssueList issues={issues} />}
      {errors.length > 0 && <IssueList issues={errors.map((message) => ({ level: 'error', message }))} />}

      {tab === 'plsc' && (
        <div>
          <div className="field">
            <label>Initial calculation</label>
            <div className="col" style={{ gap: 6 }}>
              <div className="radio-group">
                <label>
                  <input type="radio" name="connectAll" checked={!st.pls.connectAll} onChange={() => pls({ connectAll: false })} /> Model as specified (default)
                </label>
                <label>
                  <input type="radio" name="connectAll" checked={!!st.pls.connectAll} onChange={() => pls({ connectAll: true })} /> Connect all constructs
                </label>
              </div>
              <span className="hint">
                Weights for the correction come from a PLS-SEM run on the model as drawn, or with every pair of constructs connected (inner weights from their correlations).
              </span>
            </div>
          </div>
          <p className="muted" style={{ fontSize: 12.5 }}>
            Consistent PLS corrects the reflective (Mode A) constructs: c² = w′(S − diag S)w / w′(ww′ − diag ww′)w, consistent loadings λ = c·w, ρ_A = (w′w)²c², and construct
            correlations divided by √(ρ_A,i·ρ_A,j). Formative and single-item constructs keep ρ_A = 1.
            {procedure === 'cbootstrap' ? ' Every bootstrap subsample is estimated with PLSc.' : ''}
          </p>
        </div>
      )}

      {tab === 'ipma' && (
        <div>
          <div className="field">
            <label>Target construct</label>
            <select className="select" value={st.ipma.target} onChange={(e) => setSt((s) => ({ ...s, ipma: { ...s.ipma, target: e.target.value } }))}>
              {endo.length === 0 && <option value="">(no endogenous construct)</option>}
              {endo.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Constructs</label>
            <div className="radio-group">
              <label>
                <input type="radio" name="scope" checked={st.ipma.scope === 'all'} onChange={() => setSt((s) => ({ ...s, ipma: { ...s.ipma, scope: 'all' } }))} /> All predecessors of the target (default)
              </label>
              <label>
                <input type="radio" name="scope" checked={st.ipma.scope === 'direct'} onChange={() => setSt((s) => ({ ...s, ipma: { ...s.ipma, scope: 'direct' } }))} /> Direct predecessors only
              </label>
            </div>
          </div>
          <p className="muted" style={{ fontSize: 12.5, margin: '4px 0 6px' }}>
            Indicators are rescaled to 0–100 with (x − min) / (max − min) · 100. Empty fields use the observed range. The ranges are stored with the dataset (also editable in the data view).
          </p>
          <div style={{ maxHeight: 240, overflow: 'auto', border: '1px solid var(--border)', borderRadius: 4 }}>
            <table className="grid" style={{ width: '100%' }}>
              <thead>
                <tr>
                  <th>Construct</th>
                  <th style={{ textAlign: 'left' }}>Indicator</th>
                  <th>Observed min</th>
                  <th>Observed max</th>
                  <th>Scale min</th>
                  <th>Scale max</th>
                </tr>
              </thead>
              <tbody>
                {ipmaRows.map((r) => (
                  <tr key={r.i}>
                    <th>{r.c}</th>
                    <td className="text">{r.i}</td>
                    <td>{Number.isFinite(r.observedMin) ? r.observedMin : '–'}</td>
                    <td>{Number.isFinite(r.observedMax) ? r.observedMax : '–'}</td>
                    {(['min', 'max'] as const).map((k) => (
                      <td className="edit" key={k}>
                        <input
                          type="number"
                          placeholder={String(k === 'min' ? r.observedMin : r.observedMax)}
                          defaultValue={dataset?.scale[r.i]?.[k] ?? ''}
                          onBlur={(e) => setScale(r.i, k, e.currentTarget.value === '' ? NaN : Number(e.currentTarget.value))}
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === 'copula' && (
        <div>
          <div className="field" style={{ alignItems: 'start' }}>
            <label>Dependent variables</label>
            <div className="radio-group">
              {endo.length === 0 && <span className="faint">The model has no endogenous constructs.</span>}
              {endo.map((n) => (
                <label key={n} className="check">
                  <input
                    type="checkbox"
                    checked={st.copula.targets.includes(n)}
                    onChange={(e) =>
                      setSt((s) => ({ ...s, copula: { targets: e.target.checked ? endo.filter((x) => x === n || s.copula.targets.includes(x)) : s.copula.targets.filter((x) => x !== n) } }))
                    }
                  />{' '}
                  {n}
                </label>
              ))}
            </div>
          </div>
          <p className="muted" style={{ fontSize: 12.5 }}>
            For each dependent variable the structural regression is re-estimated with Gaussian copula terms Φ⁻¹(rank / (n + 1)) of its predictors — every combination when there
            are up to five predictors. A Cramér-von Mises test checks that the predictors are non-normal. Significance comes from bootstrapping the whole procedure (Bootstrapping tab).
          </p>
        </div>
      )}

      {tab === 'predict' && (
        <div>
          <CvSettings ps={st.predict} aggregation onChange={(p) => setSt((s) => ({ ...s, predict: { ...s.predict, ...p } }))} />
          <p className="muted" style={{ fontSize: 12.5 }}>
            Predicts the indicators of the endogenous constructs out of sample (Shmueli et al. 2016, 2019). Q²predict compares the PLS-SEM prediction errors with those of the
            training-sample mean; the linear model (LM) benchmark regresses each endogenous indicator on all indicators of the exogenous constructs.
          </p>
        </div>
      )}

      {tab === 'cvpat' && (
        <div>
          <div className="field">
            <label>Compare with model</label>
            <select className="select" value={compared[0]?.id ?? ''} onChange={(e) => setSt((s) => ({ ...s, cvpat: { ...s.cvpat, compareWith: e.target.value } }))}>
              <option value="">(none: benchmarks IA and LM only)</option>
              {siblings.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
            <span className="hint">{siblings.length ? 'Both models are predicted on the same folds.' : 'No other model of this project uses the same dataset.'}</span>
          </div>
          <div className="field">
            <label>Significance level</label>
            <Num value={st.cvpat.alpha} min={0.001} max={0.49} step={0.01} onChange={(v) => setSt((s) => ({ ...s, cvpat: { ...s.cvpat, alpha: v } }))} />
          </div>
          <CvSettings ps={st.predict} aggregation={false} onChange={(p) => setSt((s) => ({ ...s, predict: { ...s.predict, ...p } }))} />
          <p className="muted" style={{ fontSize: 12.5 }}>
            Tests whether the model’s average out-of-sample loss (squared prediction error over the endogenous indicators) is smaller than that of the indicator average (IA) and the
            linear model (LM) benchmarks, or of the competing model: one-sided paired t test of the case-wise loss differences (Liengaard et al. 2021; Sharma et al. 2023).
          </p>
        </div>
      )}

      {tab === 'comparison' && (
        <div>
          <div className="field" style={{ alignItems: 'start' }}>
            <label>Models</label>
            <div className="radio-group">
              <label className="check">
                <input type="checkbox" checked disabled /> {model?.name} (this model)
              </label>
              {siblings.length === 0 && <span className="faint">No other model of this project uses the same dataset.</span>}
              {siblings.map((m) => (
                <label key={m.id} className="check">
                  <input
                    type="checkbox"
                    checked={st.modelComparison.others.includes(m.id)}
                    onChange={(e) =>
                      setSt((s) => ({
                        ...s,
                        modelComparison: { ...s.modelComparison, others: e.target.checked ? [...s.modelComparison.others, m.id] : s.modelComparison.others.filter((x) => x !== m.id) },
                      }))
                    }
                  />{' '}
                  {m.name}
                </label>
              ))}
            </div>
          </div>
          <div className="field">
            <label>Target construct</label>
            <select className="select" value={mcTarget} onChange={(e) => setSt((s) => ({ ...s, modelComparison: { ...s.modelComparison, target: e.target.value } }))}>
              {commonEndo.length === 0 && <option value="">(no common endogenous construct)</option>}
              {commonEndo.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
            <span className="hint">Endogenous in every selected model.</span>
          </div>
          <p className="muted" style={{ fontSize: 12.5 }}>
            BIC, AIC and the Geweke–Meese criterion (GM) of the target construct’s structural equation in each model, with Akaike weights (Sharma et al. 2019, 2021). The smallest
            value indicates the preferred model. All models are estimated with the settings of this dialog.
          </p>
        </div>
      )}

      {tab === 'groups' && (
        <div>
          <GroupPicker groups={dsGroups} sizes={groupSizes} selected={st.groups.selected} onChange={setGroups} />
          <p className="muted" style={{ fontSize: 12.5 }}>
            The model is estimated in every group, and every group is bootstrapped separately with the settings of the Bootstrapping tab (missing values are treated within each
            group). Each pair of groups is compared with the PLS-MGA test (Henseler et al. 2009; one-tailed p significant below α or above 1 − α), the parametric test and the
            Welch–Satterthwaite test.{procedure === 'cmga' ? ' Every group and every subsample is estimated with PLSc.' : ''}
          </p>
        </div>
      )}

      {tab === 'permutation' && (
        <div>
          <GroupPicker groups={dsGroups} sizes={groupSizes} selected={st.groups.selected} onChange={setGroups} />
          <div className="field">
            <label>Permutations</label>
            <Num value={st.permutation.permutations} min={10} step={100} onChange={(v) => perm({ permutations: v })} />
            <span className="hint">Random reassignments of the pooled cases to groups of the original sizes.</span>
          </div>
          <div className="field">
            <label>Significance level</label>
            <Num value={st.permutation.alpha} min={0.001} max={0.49} step={0.01} onChange={(v) => perm({ alpha: v })} />
          </div>
          <div className="field">
            <label>Parallel processing</label>
            <label className="check">
              <input type="checkbox" checked={st.permutation.parallel} onChange={(e) => perm({ parallel: e.target.checked })} /> Use {Math.min(16, cores)} workers
            </label>
          </div>
          <div className="field">
            <label>Random number generator</label>
            <div className="col" style={{ gap: 6 }}>
              <Radio
                name="pseed"
                value={st.permutation.seedMode}
                onChange={(v) => perm({ seedMode: v })}
                options={[
                  ['fixed', 'Fixed seed (reproducible)'],
                  ['random', 'Random seed'],
                ]}
              />
              {st.permutation.seedMode === 'fixed' && (
                <div className="row">
                  <span className="muted">Seed</span>
                  <Num value={st.permutation.seed} step={1} onChange={(v) => perm({ seed: v })} />
                </div>
              )}
            </div>
          </div>
          <p className="muted" style={{ fontSize: 12.5 }}>
            Permutation test of the group differences (Chin &amp; Dibbern 2010): p is the share of permutations with an absolute difference at least as large as the observed one. The
            same permutations give the measurement invariance of composites (MICOM, Henseler et al. 2016): compositional invariance (step 2) and equal composite means and variances
            (step 3).{procedure === 'cpermutation' ? ' Group estimates use PLSc; MICOM uses the composites.' : ''}
          </p>
        </div>
      )}

      {tab === 'nca' && <NcaTab value={st.nca} onChange={nca} endo={endo} />}
      {tab === 'cta' && <CtaTab value={st.cta} onChange={cta} />}
      {tab === 'fimix' && <FimixTab value={st.fimix} onChange={fimix} />}
      {tab === 'pos' && <PosTab value={st.pos} onChange={pos} endo={endo} n={posInfo.n} autoMinSize={posInfo.autoMinSize} variables={posInfo.variables} />}

      {tab === 'sampleSize' && (
        <div>
          <div className="field">
            <label>Minimum absolute path coefficient |β_min|</label>
            <Num value={ss.betaMin} min={0.01} max={0.99} step={0.01} onChange={(v) => setSt((s) => ({ ...s, sampleSize: { ...s.sampleSize, betaMin: v } }))} />
          </div>
          <div className="field">
            <label>Significance level (α)</label>
            <Num value={ss.alpha} min={0.001} max={0.49} step={0.01} onChange={(v) => setSt((s) => ({ ...s, sampleSize: { ...s.sampleSize, alpha: v } }))} />
          </div>
          <div className="field">
            <label>Statistical power</label>
            <Num value={ss.power} min={0.51} max={0.99} step={0.05} onChange={(v) => setSt((s) => ({ ...s, sampleSize: { ...s.sampleSize, power: v } }))} />
          </div>
          <div className="field">
            <label>Test</label>
            <Radio
              name="tails"
              value={ss.tails}
              onChange={(v) => setSt((s) => ({ ...s, sampleSize: { ...s.sampleSize, tails: v } }))}
              options={[
                ['one', 'One-tailed (Kock & Hadaya, default)'],
                ['two', 'Two-tailed'],
              ]}
            />
          </div>
          <div className="field">
            <label>Minimum sample size</label>
            <b className="mono">{ssResult ? ssResult.nMin : '–'}</b>
            <span className="hint">Inverse square root method: N = ceil(((z(1 − α) + z(power)) / |β_min|)²){ssResult ? `, z sum = ${ssResult.zSum.toFixed(3)}` : ''}.</span>
          </div>
        </div>
      )}

      {tab === 'bootstrap' && (
        <div>
          <div className="field">
            <label>Subsamples</label>
            <Num value={st.bootstrap.subsamples} min={10} step={100} onChange={(v) => bs({ subsamples: v })} />
            <span className="hint">{groupAnalysis ? 'Bootstrap samples per group, drawn with replacement from the group’s cases.' : 'Number of bootstrap samples drawn with replacement (n rows each).'}</span>
          </div>
          <div className="field">
            <label>Amount of results</label>
            <Radio
              name="amount"
              value={st.bootstrap.amount}
              onChange={(v) => bs({ amount: v })}
              options={[
                ['basic', 'Most important results (faster)'],
                ['complete', 'Complete results (adds HTMT2 and latent variable correlations)'],
              ]}
            />
          </div>
          <div className="field">
            <label>Parallel processing</label>
            <label className="check">
              <input type="checkbox" checked={st.bootstrap.parallel} onChange={(e) => bs({ parallel: e.target.checked })} /> Use {Math.min(16, cores)} workers
            </label>
          </div>
          {groupAnalysis ? (
            <div className="field">
              <label>Confidence intervals</label>
              <span className="muted">Percentile and bias-corrected, per group</span>
            </div>
          ) : (
            <div className="field">
              <label>Confidence interval method</label>
              <Radio<CiMethod>
                name="ci"
                value={st.bootstrap.ciMethod}
                onChange={(v) => bs({ ciMethod: v })}
                options={[
                  ['percentile', 'Percentile bootstrap'],
                  ['studentized', 'Studentized bootstrap'],
                  ['bca', 'Bias-corrected and accelerated (BCa) bootstrap'],
                ]}
              />
            </div>
          )}
          {!groupAnalysis && st.bootstrap.ciMethod === 'studentized' && (
            <div className="field">
              <label>Inner subsamples (studentized)</label>
              <Num value={st.bootstrap.studentizedInner} min={10} onChange={(v) => bs({ studentizedInner: v })} />
              <span className="hint">Nested bootstrap per subsample for its standard error; the run takes this many times longer.</span>
            </div>
          )}
          <div className="field">
            <label>Test type</label>
            <Radio
              name="test"
              value={st.bootstrap.testType}
              onChange={(v) => bs({ testType: v })}
              options={[
                ['twoTailed', 'Two tailed'],
                ['oneTailed', 'One tailed'],
              ]}
            />
          </div>
          <div className="field">
            <label>Significance level</label>
            <Num value={st.bootstrap.alpha} min={0.001} max={0.5} step={0.01} onChange={(v) => bs({ alpha: v })} />
          </div>
          <div className="field">
            <label>Random number generator</label>
            <div className="col" style={{ gap: 6 }}>
              <Radio
                name="seed"
                value={st.bootstrap.seedMode}
                onChange={(v) => bs({ seedMode: v })}
                options={[
                  ['fixed', 'Fixed seed (reproducible)'],
                  ['random', 'Random seed'],
                ]}
              />
              {st.bootstrap.seedMode === 'fixed' && (
                <div className="row">
                  <span className="muted">Seed</span>
                  <Num value={st.bootstrap.seed} step={1} onChange={(v) => bs({ seed: v })} />
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {tab === 'pls' && (
        <div>
          <div className="field">
            <label>Weighting scheme</label>
            <Radio
              name="scheme"
              value={st.pls.weightingScheme}
              onChange={(v) => pls({ weightingScheme: v })}
              options={[
                ['path', 'Path'],
                ['factor', 'Factor'],
                ['centroid', 'Centroid'],
                ['pca', 'PCA (first principal component per block)'],
              ]}
            />
          </div>
          <div className="field">
            <label>Maximum iterations</label>
            <Num value={st.pls.maxIterations} min={0} step={100} onChange={(v) => pls({ maxIterations: v })} />
            <span className="hint">0 estimates sum scores (equal weights).</span>
          </div>
          <div className="field">
            <label>Stop criterion (10^-X)</label>
            <Num value={st.pls.stopCriterionExponent} min={1} max={15} step={1} onChange={(v) => pls({ stopCriterionExponent: v })} />
            <span className="hint">Stops when the sum of absolute outer weight changes falls below 10^-{Number.isFinite(st.pls.stopCriterionExponent) ? st.pls.stopCriterionExponent : 'X'}.</span>
          </div>
          <div className="field">
            <label>Results</label>
            <Radio
              name="metric"
              value={st.pls.resultsMetric}
              onChange={(v) => pls({ resultsMetric: v })}
              options={[
                ['standardized', 'Standardized'],
                ['unstandardized', 'Unstandardized'],
                ['meanCentered', 'Mean-centered'],
              ]}
            />
          </div>
          <div className="field">
            <label>Initial weights</label>
            <Radio
              name="init"
              value={st.initialWeightsMode}
              onChange={(v) => setSt((s) => ({ ...s, initialWeightsMode: v }))}
              options={[
                ['all', 'All +1 (default)'],
                ['individual', 'Set individually'],
              ]}
            />
          </div>
          {st.initialWeightsMode === 'individual' && (
            <div style={{ maxHeight: 220, overflow: 'auto', border: '1px solid var(--border)', borderRadius: 4 }}>
              <table className="grid" style={{ width: '100%' }}>
                <thead>
                  <tr>
                    <th>Construct</th>
                    <th style={{ textAlign: 'left' }}>Indicator</th>
                    <th>Initial weight</th>
                  </tr>
                </thead>
                <tbody>
                  {pairs.map((p) => (
                    <tr key={p.key}>
                      <th>{p.c}</th>
                      <td className="text">{p.i}</td>
                      <td className="edit">
                        <input
                          type="number"
                          step={0.1}
                          value={st.pls.initialWeights?.[p.key] ?? 1}
                          onChange={(e) => pls({ initialWeights: { ...st.pls.initialWeights, [p.key]: Number(e.target.value) } })}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === 'missing' && (
        <div>
          <p className="muted" style={{ marginTop: 0 }}>
            {dataset ? (
              <>
                Missing value marker of “{dataset.name}”:{' '}
                {dataset.settings.missingMarker ? <span className="mono">{dataset.settings.missingMarker}</span> : 'empty cells only'} (change it in the data view).{' '}
                {missingCount} missing cells in the indicators of this model.
              </>
            ) : (
              'No dataset.'
            )}
          </p>
          <div className="field">
            <label>Missing value treatment</label>
            <Radio
              name="missing"
              value={st.missing}
              onChange={(v) => setSt((s) => ({ ...s, missing: v }))}
              options={[
                ['mean', 'Mean replacement'],
                ['casewise', 'Casewise deletion'],
                ['pairwise', 'Pairwise deletion'],
              ]}
            />
          </div>
        </div>
      )}

      {tab === 'weighting' && (
        <div>
          <div className="field">
            <label>Weighting vector</label>
            <select
              className="select"
              disabled={!weightable}
              value={weightVar}
              onChange={(e) => setSt((s) => ({ ...s, weighting: { variable: e.target.value } }))}
            >
              <option value="">(none: every case has weight 1)</option>
              {weightInfo.columns.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            {weightable ? (
              <span className="hint">
                Weighted PLS (WPLS; Becker &amp; Ismail 2016): the case weights enter every mean, variance, correlation and regression, also in each bootstrap subsample. Weights are rescaled to sum
                to the number of cases; cases without a weight are excluded. Indicators of the model cannot serve as weights.
              </span>
            ) : (
              <span className="hint">Case weights are available for the PLS-SEM algorithm, bootstrapping (also consistent) and IPMA; this analysis is unweighted.</span>
            )}
          </div>
          {weightVar && weightInfo.stats && (
            <p className="muted">
              “{weightVar}”: minimum {weightInfo.stats.min}, maximum {weightInfo.stats.max}
              {weightInfo.stats.zero ? `, ${weightInfo.stats.zero} case(s) with weight 0` : ''}
              {weightInfo.stats.missing ? `, ${weightInfo.stats.missing} case(s) without a weight (excluded)` : ''}.
            </p>
          )}
        </div>
      )}
    </Dialog>
  );
}
