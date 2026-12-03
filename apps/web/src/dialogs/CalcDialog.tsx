import { useMemo, useState } from 'react';
import { Play, RotateCcw, Settings2 } from 'lucide-react';
import type { CiMethod, PlsAlgorithmSettings } from '@latentis/engine';
import { DEFAULT_CALC, findDataset, findModel, mergeCalcSettings, useApp } from '../state/store';
import type { CalcSettings } from '../state/types';
import { preflight, startCalculation } from '../calc/runner';
import { parsedDataset } from '../data/datasets';
import { Dialog } from './Dialog';
import { IssueList } from './IssueList';

type TabId = 'bootstrap' | 'pls' | 'missing' | 'weighting';

const TITLES: Record<'pls' | 'bootstrap', string> = { pls: 'PLS-SEM algorithm', bootstrap: 'Bootstrapping' };

function Num({ value, onChange, min, max, step, width = 110 }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; width?: number }) {
  return (
    <input
      type="number"
      className="input"
      style={{ width }}
      value={Number.isFinite(value) ? value : ''}
      min={min}
      max={max}
      step={step}
      onChange={(e) => onChange(e.target.value === '' ? NaN : Number(e.target.value))}
    />
  );
}

function Radio<T extends string>({ value, options, onChange, name }: { value: T; options: [T, string][]; onChange: (v: T) => void; name: string }) {
  return (
    <div className="radio-group">
      {options.map(([v, label]) => (
        <label key={v}>
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} /> {label}
        </label>
      ))}
    </div>
  );
}

export function CalcDialog({ procedure, modelId }: { procedure: 'pls' | 'bootstrap'; modelId: string }) {
  const model = useApp((s) => findModel(s.projects, modelId)?.model);
  const dataset = useApp((s) => (model ? findDataset(s.projects, model.datasetId)?.dataset : undefined));
  const close = useApp((s) => s.closeDialog);
  const [st, setSt] = useState<CalcSettings>(() => mergeCalcSettings(model?.lastSettings));
  const [tab, setTab] = useState<TabId>(procedure === 'bootstrap' ? 'bootstrap' : 'pls');
  const issues = useMemo(() => preflight(modelId), [modelId]);
  const cores = navigator.hardwareConcurrency || 1;

  const pls = (patch: Partial<PlsAlgorithmSettings>) => setSt((s) => ({ ...s, pls: { ...s.pls, ...patch } }));
  const bs = (patch: Partial<CalcSettings['bootstrap']>) => setSt((s) => ({ ...s, bootstrap: { ...s.bootstrap, ...patch } }));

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

  const pairs = useMemo(() => model?.constructs.flatMap((c) => c.indicators.map((i) => ({ key: `${c.name}|${i}`, c: c.name, i }))) ?? [], [model]);

  const errors: string[] = [];
  if (!Number.isInteger(st.pls.maxIterations) || st.pls.maxIterations < 0) errors.push('Maximum iterations must be a whole number ≥ 0.');
  if (!Number.isInteger(st.pls.stopCriterionExponent) || st.pls.stopCriterionExponent < 1 || st.pls.stopCriterionExponent > 15)
    errors.push('Stop criterion exponent must be a whole number between 1 and 15.');
  if (procedure === 'bootstrap') {
    if (!Number.isInteger(st.bootstrap.subsamples) || st.bootstrap.subsamples < 10) errors.push('Use at least 10 subsamples.');
    if (!(st.bootstrap.alpha > 0 && st.bootstrap.alpha < 0.5)) errors.push('The significance level must be between 0 and 0.5.');
    if (st.bootstrap.seedMode === 'fixed' && !Number.isInteger(st.bootstrap.seed)) errors.push('The seed must be a whole number.');
    if (st.bootstrap.ciMethod === 'studentized' && (!Number.isInteger(st.bootstrap.studentizedInner) || st.bootstrap.studentizedInner < 10))
      errors.push('Use at least 10 inner subsamples for the studentized interval.');
  }

  const start = () => {
    if (errors.length || issues.some((i) => i.level === 'error')) return;
    close();
    void startCalculation(procedure, modelId, st);
  };

  const tabs: [TabId, string][] = [
    ...(procedure === 'bootstrap' ? ([['bootstrap', 'Bootstrapping']] as [TabId, string][]) : []),
    ['pls', 'PLS-SEM algorithm'],
    ['missing', 'Missing values'],
    ['weighting', 'Weighting'],
  ];

  return (
    <Dialog
      title={`${TITLES[procedure]}${model ? ` — ${model.name}` : ''}`}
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
            onClick={() => setSt({ ...DEFAULT_CALC, pls: { ...DEFAULT_CALC.pls }, bootstrap: { ...DEFAULT_CALC.bootstrap } })}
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

      {tab === 'bootstrap' && (
        <div>
          <div className="field">
            <label>Subsamples</label>
            <Num value={st.bootstrap.subsamples} min={10} step={100} onChange={(v) => bs({ subsamples: v })} />
            <span className="hint">Number of bootstrap samples drawn with replacement (n rows each).</span>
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
          {st.bootstrap.ciMethod === 'studentized' && (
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
            <label>Weighting variable</label>
            <select className="select" disabled value="">
              <option value="">(none)</option>
            </select>
            <span className="hint">Weighted PLS (WPLS) with a case-weight variable is planned for a later version (roadmap phase 5). Every case currently has weight 1.</span>
          </div>
        </div>
      )}
    </Dialog>
  );
}
