import { useMemo, useState } from 'react';
import { Play, RotateCcw, Settings2 } from 'lucide-react';
import { ESTIMATOR_LABEL, type CbsemEstimator, type HcType, type ProcedureId } from '@latentis/engine';
import { DEFAULT_CALC, findDataset, findModel, mergeCalcSettings, useApp } from '../state/store';
import { MODEL_TYPE_LABEL, modelTypeOf, type CalcSettings } from '../state/types';
import { preflight, startCalculation } from '../calc/runner';
import { isMethodBootstrap, PROCEDURE_LABEL } from '../calc/procedures';
import { groupRows } from '../data/datasets';
import { Dialog } from './Dialog';
import { IssueList } from './IssueList';
import { Num, Radio } from './fields';

type TabId = 'bootstrap' | 'regression' | 'logistic' | 'process' | 'gsca' | 'pca' | 'cbsem' | 'invariance' | 'compare' | 'missing';

const HC_OPTIONS: [HcType, string][] = [
  ['none', 'Homoscedasticity-based (OLS)'],
  ['HC0', 'HC0 (White)'],
  ['HC1', 'HC1'],
  ['HC2', 'HC2'],
  ['HC3', 'HC3 (Davidson–MacKinnon)'],
  ['HC4', 'HC4 (Cribari-Neto)'],
];

const ESTIMATORS = Object.keys(ESTIMATOR_LABEL) as CbsemEstimator[];

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="field">
      <label>{label}</label>
      <div className="col" style={{ gap: 4 }}>
        {children}
        {hint && <span className="hint">{hint}</span>}
      </div>
    </div>
  );
}

const whole = (v: number, lo: number, hi: number) => Number.isInteger(v) && v >= lo && v <= hi;

/** Settings dialog of the regression, PROCESS, GSCA, PCA and CB-SEM procedures. */
export function MethodCalcDialog({ procedure, modelId }: { procedure: ProcedureId; modelId: string }) {
  const model = useApp((s) => findModel(s.projects, modelId)?.model);
  const project = useApp((s) => findModel(s.projects, modelId)?.project);
  const dataset = useApp((s) => (model ? findDataset(s.projects, model.datasetId)?.dataset : undefined));
  const close = useApp((s) => s.closeDialog);
  const [st, setSt] = useState<CalcSettings>(() => {
    const merged = mergeCalcSettings(model?.lastSettings);
    if (merged.missing === 'pairwise') merged.missing = 'mean';
    const dsGroups = dataset?.groups ?? [];
    const sel = dsGroups.filter((g) => merged.invariance.selected.includes(g.id)).map((g) => g.id);
    merged.invariance = { ...merged.invariance, selected: sel.length >= 2 ? sel : dsGroups.map((g) => g.id) };
    return merged;
  });
  const first: Record<string, TabId> = {
    regression: 'regression',
    regressionBoot: 'bootstrap',
    logistic: 'logistic',
    logisticBoot: 'bootstrap',
    process: 'process',
    gsca: 'gsca',
    gscaBoot: 'bootstrap',
    pca: 'pca',
    cbsem: 'cbsem',
    cbsemBoot: 'bootstrap',
    cbsemInvariance: 'invariance',
    cbsemCompare: 'compare',
  };
  const [tab, setTab] = useState<TabId>(first[procedure] ?? 'missing');
  const issues = useMemo(() => preflight(modelId), [modelId]);
  const set = <K extends keyof CalcSettings>(key: K, patch: Partial<CalcSettings[K]>) => setSt((s) => ({ ...s, [key]: { ...(s[key] as object), ...patch } }));
  const cbsemModels = useMemo(
    () => (project && model ? project.models.filter((m) => m.id !== model.id && m.datasetId === model.datasetId && modelTypeOf(m) === 'cbsem') : []),
    [project, model],
  );
  const dsGroups = useMemo(() => dataset?.groups ?? [], [dataset]);
  const groupSizes = useMemo(() => {
    if (!dataset || procedure !== 'cbsemInvariance') return [];
    try {
      return dsGroups.map((g) => groupRows(dataset, g).filter(Boolean).length);
    } catch {
      return dsGroups.map(() => 0);
    }
  }, [dataset, dsGroups, procedure]);

  const tabs: [TabId, string][] = [];
  if (isMethodBootstrap(procedure) && procedure !== 'process') tabs.push(['bootstrap', 'Bootstrapping']);
  if (procedure === 'cbsemInvariance') tabs.push(['invariance', 'Groups and invariance']);
  if (procedure === 'cbsemCompare') tabs.push(['compare', 'Competing model']);
  if (procedure === 'regression' || procedure === 'regressionBoot') tabs.push(['regression', 'Regression']);
  if (procedure === 'logistic' || procedure === 'logisticBoot') tabs.push(['logistic', 'Logistic regression']);
  if (procedure === 'process') tabs.push(['process', 'PROCESS']);
  if (procedure === 'gsca' || procedure === 'gscaBoot') tabs.push(['gsca', 'GSCA']);
  if (procedure === 'pca') tabs.push(['pca', 'PCA']);
  if (procedure.startsWith('cbsem')) tabs.push(['cbsem', 'CB-SEM']);
  tabs.push(['missing', 'Missing values']);

  const errors: string[] = [];
  const bs = st.bootstrap;
  if (isMethodBootstrap(procedure) && procedure !== 'process') {
    if (!whole(bs.subsamples, 2, 100000)) errors.push('The number of bootstrap subsamples must be a whole number from 2 to 100,000.');
    if (!(bs.alpha > 0 && bs.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
    if (bs.seedMode === 'fixed' && !whole(bs.seed, 0, 2 ** 31)) errors.push('The random seed must be a whole number ≥ 0.');
  }
  if ((procedure === 'regression' || procedure === 'regressionBoot') && !(st.regression.alpha > 0 && st.regression.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
  if (procedure === 'logistic' || procedure === 'logisticBoot') {
    if (!(st.logistic.cut > 0 && st.logistic.cut < 1)) errors.push('The classification cut value must be between 0 and 1.');
    if (!whole(st.logistic.maxIterations, 1, 10000)) errors.push('Maximum iterations must be a whole number from 1 to 10,000.');
    if (!(st.logistic.alpha > 0 && st.logistic.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
  }
  if (procedure === 'process') {
    const p = st.process;
    if (!whole(p.bootstrap, 0, 100000)) errors.push('The number of bootstrap samples must be a whole number from 0 to 100,000.');
    if (!(p.alpha > 0 && p.alpha < 0.5)) errors.push('The confidence level must be between 50% and 100%.');
    if (p.seedMode === 'fixed' && !whole(p.seed, 0, 2 ** 31)) errors.push('The random seed must be a whole number ≥ 0.');
  }
  if ((procedure === 'gsca' || procedure === 'gscaBoot') && (!whole(st.gsca.maxIterations, 1, 100000) || !whole(st.gsca.stopExponent, 1, 15)))
    errors.push('GSCA: maximum iterations must be a whole number ≥ 1 and the stop criterion exponent a whole number from 1 to 15.');
  if (procedure === 'pca') {
    if (st.pca.extraction === 'fixed' && !whole(st.pca.components, 1, 500)) errors.push('The number of components must be a whole number ≥ 1.');
    if (st.pca.rotation === 'promax' && !(st.pca.kappa >= 1 && st.pca.kappa <= 10)) errors.push('The promax power must be between 1 and 10.');
  }
  if (procedure.startsWith('cbsem')) {
    const c = st.cbsem;
    if (!whole(c.maxIterations, 1, 100000)) errors.push('CB-SEM: maximum iterations must be a whole number ≥ 1.');
    if (!(c.gradientTolerance > 0) || !(c.functionTolerance > 0)) errors.push('CB-SEM: the convergence tolerances must be positive.');
    if (!(c.alpha > 0 && c.alpha < 0.5)) errors.push('CB-SEM: the significance level must be between 0 and 0.5.');
  }
  if (procedure === 'cbsemInvariance' && st.invariance.selected.length < 2) errors.push('Select at least two data groups (define groups in the dataset view).');
  if (procedure === 'cbsemInvariance' && !st.invariance.levels.length) errors.push('Select at least one invariance level.');
  if (procedure === 'cbsemCompare' && !cbsemModels.some((m) => m.id === st.cbsemCompare.other)) errors.push('Select the competing CB-SEM model (same dataset).');
  const blocked = errors.length > 0 || issues.some((i) => i.level === 'error');

  const start = () => {
    if (blocked) return;
    close();
    void startCalculation(procedure, modelId, st);
  };

  const scoreFields = (
    <>
      <Row label="Construct scores" hint="Equal weights: every construct is the mean (or sum) of its indicators after the missing value treatment.">
        <Radio
          name="composite"
          value={procedure === 'process' ? st.process.composite : st.regression.composite}
          options={[
            ['mean', 'Mean of the indicators'],
            ['sum', 'Sum of the indicators'],
          ]}
          onChange={(v) => (procedure === 'process' ? set('process', { composite: v }) : set('regression', { composite: v }))}
        />
      </Row>
      <Row label="Data metric" hint="Products of interaction terms are formed from the transformed scores.">
        <Radio
          name="metric"
          value={procedure === 'process' ? st.process.metric : st.regression.metric}
          options={[
            ['unstandardized', 'Unstandardized'],
            ['meanCentered', 'Mean-centered'],
            ['standardized', 'Standardized'],
          ]}
          onChange={(v) => (procedure === 'process' ? set('process', { metric: v }) : set('regression', { metric: v }))}
        />
      </Row>
    </>
  );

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
              setSt((s) => ({
                ...s,
                bootstrap: { ...DEFAULT_CALC.bootstrap },
                regression: { ...DEFAULT_CALC.regression },
                logistic: { ...DEFAULT_CALC.logistic },
                process: { ...DEFAULT_CALC.process },
                gsca: { ...DEFAULT_CALC.gsca },
                pca: { ...DEFAULT_CALC.pca },
                cbsem: { ...DEFAULT_CALC.cbsem },
                missing: DEFAULT_CALC.missing,
              }))
            }
          >
            <RotateCcw /> Defaults
          </button>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={blocked} onClick={start}>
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
      {model && <p className="faint" style={{ margin: '0 0 8px', fontSize: 12 }}>{MODEL_TYPE_LABEL[modelTypeOf(model)]} model</p>}
      {issues.length > 0 && <IssueList issues={issues} />}
      {errors.length > 0 && <IssueList issues={errors.map((message) => ({ level: 'error', message }))} />}

      {tab === 'bootstrap' && (
        <div>
          <Row label="Subsamples" hint="Cases are drawn with replacement; every subsample is estimated like the original sample.">
            <Num value={bs.subsamples} min={2} step={500} onChange={(v) => set('bootstrap', { subsamples: v })} />
          </Row>
          <Row label="Test type">
            <Radio
              name="testType"
              value={bs.testType}
              options={[
                ['twoTailed', 'Two tailed'],
                ['oneTailed', 'One tailed'],
              ]}
              onChange={(v) => set('bootstrap', { testType: v })}
            />
          </Row>
          <Row label="Significance level">
            <Num value={bs.alpha} min={0.001} max={0.5} step={0.01} onChange={(v) => set('bootstrap', { alpha: v })} />
          </Row>
          <Row label="Random number generator" hint="A fixed seed reproduces the same subsamples.">
            <Radio
              name="seedMode"
              value={bs.seedMode}
              options={[
                ['fixed', 'Fixed seed'],
                ['random', 'Random seed'],
              ]}
              onChange={(v) => set('bootstrap', { seedMode: v })}
            />
            {bs.seedMode === 'fixed' && <Num value={bs.seed} min={0} onChange={(v) => set('bootstrap', { seed: v })} />}
          </Row>
          <p className="muted" style={{ fontSize: 12.5 }}>
            Reports: original estimate, bootstrap mean and standard deviation, t value, p value, percentile and bias-corrected confidence intervals, and histograms.
          </p>
        </div>
      )}

      {tab === 'regression' && (
        <div>
          {scoreFields}
          <Row label="Standard errors" hint="Heteroscedasticity-consistent (HC) standard errors use the sandwich estimator; the F test then becomes a Wald test.">
            <select className="select" value={st.regression.hc} onChange={(e) => set('regression', { hc: e.target.value as HcType })}>
              {HC_OPTIONS.map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </Row>
          <Row label="Significance level" hint="Confidence intervals of the coefficients use the t distribution with n − k − 1 degrees of freedom.">
            <Num value={st.regression.alpha} min={0.001} max={0.5} step={0.01} onChange={(v) => set('regression', { alpha: v })} />
          </Row>
        </div>
      )}

      {tab === 'logistic' && (
        <div>
          <p className="muted" style={{ fontSize: 12.5, marginTop: 0 }}>
            Every dependent variable must be measured by a single indicator with exactly two values; the lower value is coded 0 and the higher value 1. Estimation by iteratively reweighted least squares (Newton–Raphson).
          </p>
          {scoreFields}
          <Row label="Classification cut value" hint="Cases with a predicted probability ≥ the cut value are classified as 1.">
            <Num value={st.logistic.cut} min={0.01} max={0.99} step={0.05} onChange={(v) => set('logistic', { cut: v })} />
          </Row>
          <Row label="Maximum iterations">
            <Num value={st.logistic.maxIterations} min={1} onChange={(v) => set('logistic', { maxIterations: v })} />
          </Row>
          <Row label="Significance level" hint="Wald tests and odds-ratio confidence intervals use the normal distribution.">
            <Num value={st.logistic.alpha} min={0.001} max={0.5} step={0.01} onChange={(v) => set('logistic', { alpha: v })} />
          </Row>
        </div>
      )}

      {tab === 'process' && (
        <div>
          <p className="muted" style={{ fontSize: 12.5, marginTop: 0 }}>
            Every endogenous construct is regressed on its predecessors by OLS. Indirect effects, conditional indirect effects and indices of moderated mediation get percentile (or bias-corrected) bootstrap confidence intervals, as in PROCESS. Add interaction terms with the moderation tool of the modeling view; missing main effects and lower-order terms are added automatically.
          </p>
          {scoreFields}
          <Row label="Moderator values" hint="Dichotomous moderators are probed at both values.">
            <Radio
              name="modValues"
              value={st.process.moderatorValues}
              options={[
                ['percentiles', '16th, 50th and 84th percentiles'],
                ['meanSd', 'Mean and ± 1 SD'],
              ]}
              onChange={(v) => set('process', { moderatorValues: v })}
            />
          </Row>
          <Row label="Standard errors">
            <select className="select" value={st.process.hc} onChange={(e) => set('process', { hc: e.target.value as HcType })}>
              {HC_OPTIONS.map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </Row>
          <Row label="Confidence level (%)">
            <Num value={Math.round((1 - st.process.alpha) * 1000) / 10} min={50} max={99.9} step={1} onChange={(v) => set('process', { alpha: 1 - v / 100 })} />
          </Row>
          <Row label="Bootstrap samples" hint="0 = no bootstrap confidence intervals.">
            <Num value={st.process.bootstrap} min={0} step={1000} onChange={(v) => set('process', { bootstrap: v })} />
          </Row>
          <Row label="Bootstrap confidence intervals">
            <Radio
              name="processCi"
              value={st.process.ciMethod}
              options={[
                ['percentile', 'Percentile'],
                ['bc', 'Bias-corrected'],
              ]}
              onChange={(v) => set('process', { ciMethod: v })}
            />
          </Row>
          <Row label="Random number generator">
            <Radio
              name="processSeed"
              value={st.process.seedMode}
              options={[
                ['fixed', 'Fixed seed'],
                ['random', 'Random seed'],
              ]}
              onChange={(v) => set('process', { seedMode: v })}
            />
            {st.process.seedMode === 'fixed' && <Num value={st.process.seed} min={0} onChange={(v) => set('process', { seed: v })} />}
          </Row>
        </div>
      )}

      {tab === 'gsca' && (
        <div>
          <p className="muted" style={{ fontSize: 12.5, marginTop: 0 }}>
            Alternating least squares on the standardized indicators. Initial weights are +1; reflective constructs (Mode A) add their loadings, formative constructs (Mode B) only weights.
          </p>
          <Row label="Maximum iterations">
            <Num value={st.gsca.maxIterations} min={1} onChange={(v) => set('gsca', { maxIterations: v })} />
          </Row>
          <Row label="Stop criterion (10^-x)" hint="The algorithm stops when the sum of absolute weight changes is below 10^-x.">
            <Num value={st.gsca.stopExponent} min={1} max={15} onChange={(v) => set('gsca', { stopExponent: v })} />
          </Row>
        </div>
      )}

      {tab === 'pca' && (
        <div>
          <p className="muted" style={{ fontSize: 12.5, marginTop: 0 }}>
            Principal component analysis of the correlation matrix of all indicators of the model.
          </p>
          <Row label="Extraction">
            <Radio
              name="extraction"
              value={st.pca.extraction}
              options={[
                ['kaiser', 'Eigenvalues greater than 1 (Kaiser criterion)'],
                ['fixed', 'Fixed number of components'],
              ]}
              onChange={(v) => set('pca', { extraction: v })}
            />
            {st.pca.extraction === 'fixed' && <Num value={st.pca.components} min={1} onChange={(v) => set('pca', { components: v })} />}
          </Row>
          <Row label="Rotation">
            <Radio
              name="rotation"
              value={st.pca.rotation}
              options={[
                ['none', 'None'],
                ['varimax', 'Varimax'],
                ['quartimax', 'Quartimax'],
                ['promax', 'Promax (oblique)'],
              ]}
              onChange={(v) => set('pca', { rotation: v })}
            />
            {st.pca.rotation === 'promax' && (
              <span className="row" style={{ gap: 6 }}>
                Power (kappa) <Num value={st.pca.kappa} min={1} max={10} onChange={(v) => set('pca', { kappa: v })} width={70} />
              </span>
            )}
          </Row>
        </div>
      )}

      {tab === 'cbsem' && (
        <div>
          <Row label="Estimator">
            <select className="select" value={st.cbsem.estimator} onChange={(e) => set('cbsem', { estimator: e.target.value as CbsemEstimator })}>
              {ESTIMATORS.map((v) => (
                <option key={v} value={v}>
                  {ESTIMATOR_LABEL[v]}
                </option>
              ))}
            </select>
          </Row>
          <Row label="Identification" hint="Marker: the first loading of every latent variable is fixed to 1 (lavaan default).">
            <Radio
              name="ident"
              value={st.cbsem.identification}
              options={[
                ['marker', 'Marker indicator'],
                ['unitVariance', 'Unit variance of exogenous latent variables'],
              ]}
              onChange={(v) => set('cbsem', { identification: v })}
            />
          </Row>
          <Row label="Likelihood" hint="Normal: N in the likelihood and the χ² statistic (lavaan default); Wishart: N − 1.">
            <Radio
              name="likelihood"
              value={st.cbsem.likelihood}
              options={[
                ['normal', 'Normal (N)'],
                ['wishart', 'Wishart (N − 1)'],
              ]}
              onChange={(v) => set('cbsem', { likelihood: v })}
            />
          </Row>
          <Row label="Mean structure">
            <label className="check">
              <input type="checkbox" checked={st.cbsem.meanStructure} onChange={(e) => set('cbsem', { meanStructure: e.target.checked })} /> Estimate indicator intercepts and latent means
            </label>
          </Row>
          <Row label="Maximum iterations">
            <Num value={st.cbsem.maxIterations} min={1} onChange={(v) => set('cbsem', { maxIterations: v })} />
          </Row>
          <Row label="Gradient tolerance">
            <Num value={st.cbsem.gradientTolerance} min={0} step={1e-6} onChange={(v) => set('cbsem', { gradientTolerance: v })} />
          </Row>
          <Row label="Function tolerance">
            <Num value={st.cbsem.functionTolerance} min={0} step={1e-9} onChange={(v) => set('cbsem', { functionTolerance: v })} />
          </Row>
          <Row label="Significance level">
            <Num value={st.cbsem.alpha} min={0.001} max={0.5} step={0.01} onChange={(v) => set('cbsem', { alpha: v })} />
          </Row>
        </div>
      )}

      {tab === 'invariance' && (
        <div>
          <Row label="Data groups" hint="Groups are defined in the dataset view; every case may belong to one group only.">
            {dsGroups.length === 0 && <span className="faint">The dataset has no groups.</span>}
            {dsGroups.map((g, i) => (
              <label key={g.id} className="check">
                <input
                  type="checkbox"
                  checked={st.invariance.selected.includes(g.id)}
                  onChange={(e) => set('invariance', { selected: e.target.checked ? [...st.invariance.selected, g.id] : st.invariance.selected.filter((x) => x !== g.id) })}
                />
                {g.name} {groupSizes[i] !== undefined && <span className="faint">(n = {groupSizes[i]})</span>}
              </label>
            ))}
          </Row>
          <Row label="Invariance levels" hint="Each level adds equality constraints to the previous one; the χ² difference tests compare consecutive levels.">
            {(
              [
                ['configural', 'Configural (same structure)'],
                ['metric', 'Metric (equal loadings)'],
                ['scalar', 'Scalar (equal loadings and intercepts)'],
                ['strict', 'Strict (also equal residual variances)'],
              ] as const
            ).map(([v, l]) => (
              <label key={v} className="check">
                <input
                  type="checkbox"
                  checked={st.invariance.levels.includes(v)}
                  onChange={(e) =>
                    set('invariance', {
                      levels: (['configural', 'metric', 'scalar', 'strict'] as const).filter((x) => (x === v ? e.target.checked : st.invariance.levels.includes(x))),
                    })
                  }
                />
                {l}
              </label>
            ))}
          </Row>
        </div>
      )}

      {tab === 'compare' && (
        <div>
          <Row label="Competing model" hint="Another CB-SEM model of the project on the same dataset; the more restricted (nested) model is tested against the other.">
            <select className="select" value={st.cbsemCompare.other} onChange={(e) => set('cbsemCompare', { other: e.target.value })}>
              <option value="">(select)</option>
              {cbsemModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </Row>
        </div>
      )}

      {tab === 'missing' && (
        <div>
          <Row label="Missing values" hint="Pairwise deletion is not available for these methods.">
            <Radio
              name="missing"
              value={st.missing === 'pairwise' ? 'mean' : st.missing}
              options={[
                ['mean', 'Mean replacement'],
                ['casewise', 'Casewise deletion'],
              ]}
              onChange={(v) => setSt((s) => ({ ...s, missing: v }))}
            />
          </Row>
        </div>
      )}
    </Dialog>
  );
}
