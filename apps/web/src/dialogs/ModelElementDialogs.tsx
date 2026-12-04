import { useMemo, useState } from 'react';
import { Layers, Merge, SquareFunction } from 'lucide-react';
import type { HocApproach, IndicatorTreatment, InteractionMethod, TermMetric } from '@latentis/engine';
import { findModel, useApp, type DialogState } from '../state/store';
import { modelTypeOf, type ModelItem, type UIConstruct } from '../state/types';
import { uid } from '../util/id';
import { addPath, uniqueConstructName } from '../views/model/ops';
import { Dialog } from './Dialog';

export const METHOD_OPTIONS: [InteractionMethod, string][] = [
  ['twoStage', 'Two-stage (default)'],
  ['productIndicator', 'Product indicator'],
  ['orthogonalizing', 'Orthogonalizing'],
];
export const METRIC_OPTIONS: [TermMetric, string][] = [
  ['unstandardized', 'Unstandardized (default): product of the standardized scores'],
  ['standardized', 'Standardized'],
];
export const TREATMENT_OPTIONS: [IndicatorTreatment, string][] = [
  ['standardized', 'Standardized (default)'],
  ['meanCentered', 'Mean-centered'],
  ['unstandardized', 'Unstandardized'],
];
export const HOC_APPROACHES: [HocApproach, string, string][] = [
  ['repeatedIndicators', 'Repeated indicators (default)', 'The higher-order construct uses all indicators of its lower-order constructs.'],
  ['extendedRepeatedIndicators', 'Extended repeated indicators', 'As repeated indicators, plus paths from the antecedents of the higher-order construct to every lower-order construct.'],
  ['embeddedTwoStage', 'Embedded two-stage', 'Stage 1: repeated indicators model; stage 2: lower-order construct scores are the indicators of the higher-order construct.'],
  ['disjointTwoStage', 'Disjoint two-stage', 'Stage 1: lower-order constructs connected directly to the other constructs; stage 2 uses their scores as indicators.'],
];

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

/** Method / metric / treatment fields of an interaction or quadratic term. */
export function TermFields({ c, onChange }: { c: Pick<UIConstruct, 'method' | 'termMetric' | 'indicatorTreatment'>; onChange: (patch: Partial<UIConstruct>) => void }) {
  const method = c.method ?? 'twoStage';
  return (
    <>
      <div className="field">
        <label>Calculation method</label>
        <Radio name="method" value={method} options={METHOD_OPTIONS} onChange={(v) => onChange({ method: v })} />
      </div>
      {method === 'twoStage' ? (
        <div className="field">
          <label>Product term</label>
          <Radio name="metric" value={c.termMetric ?? 'unstandardized'} options={METRIC_OPTIONS} onChange={(v) => onChange({ termMetric: v })} />
        </div>
      ) : (
        <div className="field">
          <label>Indicators before multiplication</label>
          <Radio name="treatment" value={c.indicatorTreatment ?? 'standardized'} options={TREATMENT_OPTIONS} onChange={(v) => onChange({ indicatorTreatment: v })} />
        </div>
      )}
      <p className="hint" style={{ margin: '0 0 8px' }}>
        {method === 'twoStage'
          ? 'Stage 1 estimates the model without the term and saves the construct scores; their product is a single-item construct in stage 2.'
          : method === 'productIndicator'
            ? 'Every pair of indicators of the constructs is multiplied; the products measure the term (reflective).'
            : 'Like the product indicator approach, with each product replaced by its residual on all constituent indicators.'}
      </p>
    </>
  );
}

const standardConstructs = (m: ModelItem) => m.constructs.filter((c) => (c.kind ?? 'standard') === 'standard');
const effectCandidates = (m: ModelItem) => m.constructs.filter((c) => c.kind !== 'interaction' && c.kind !== 'quadratic');

/** Add a moderating (interaction) or quadratic effect on a dependent variable. */
export function EffectDialog({ d }: { d: Extract<DialogState, { kind: 'effect' }> }) {
  const close = useApp((s) => s.closeDialog);
  const model = useApp((s) => findModel(s.projects, d.modelId)?.model);
  const cands = useMemo(() => (model ? effectCandidates(model) : []), [model]);
  const endo = cands.filter((c) => model?.paths.some((p) => p.to === c.id));
  const initialTarget = d.targetId && cands.some((c) => c.id === d.targetId) ? d.targetId : (endo[endo.length - 1]?.id ?? cands[0]?.id ?? '');
  const predsOf = (t: string) => cands.filter((c) => model?.paths.some((p) => p.from === c.id && p.to === t));
  const [target, setTarget] = useState(initialTarget);
  const [predictor, setPredictor] = useState(d.predictorId && cands.some((c) => c.id === d.predictorId) ? d.predictorId : (predsOf(initialTarget)[0]?.id ?? ''));
  const [moderator, setModerator] = useState(() => cands.find((c) => c.id !== initialTarget && c.id !== predictor)?.id ?? '');
  const [moderator2, setModerator2] = useState('');
  const [term, setTerm] = useState<Pick<UIConstruct, 'method' | 'termMetric' | 'indicatorTreatment'>>({ method: 'twoStage', termMetric: 'unstandardized', indicatorTreatment: 'standardized' });
  const [mainEffects, setMainEffects] = useState(true);
  const [customName, setCustomName] = useState<string | null>(null);
  if (!model) return null;
  const nameOf = (id: string) => model.constructs.find((c) => c.id === id)?.name ?? '?';
  const interaction = d.effect === 'interaction';
  const factors = interaction ? [predictor, moderator, ...(moderator2 ? [moderator2] : [])] : [predictor];
  const autoName = interaction ? factors.map(nameOf).join(' x ') : `${nameOf(predictor)}²`;
  const name = (customName ?? autoName).trim();
  const problems: string[] = [];
  if (!target) problems.push('Select the dependent variable.');
  if (!predictor) problems.push('Select the independent variable.');
  if (interaction && !moderator) problems.push('Select the moderator.');
  if (factors.includes(target)) problems.push('The dependent variable cannot be part of the term.');
  if (new Set(factors).size !== factors.length) problems.push('Select different constructs for the independent variable and the moderator(s).');
  if (!name) problems.push('Enter a name.');
  else if (model.constructs.some((c) => c.name === name)) problems.push(`A construct named “${name}” already exists.`);

  const save = () => {
    if (problems.length) return;
    const s = useApp.getState();
    const t = model.constructs.find((c) => c.id === target)!;
    const anchor = model.constructs.find((c) => c.id === (interaction ? moderator : predictor))!;
    const c: UIConstruct = {
      id: uid('c'),
      name,
      mode: 'A',
      indicators: [],
      x: Math.round((anchor.x + t.x) / 2 / 10) * 10,
      y: Math.round(((anchor.y + t.y) / 2 + 100) / 10) * 10,
      side: 'left',
      notes: '',
      kind: d.effect,
      factors,
      ...term,
    };
    let m: ModelItem = { ...model, constructs: [...model.constructs, c] };
    const notes: string[] = [];
    const link = (from: string, to: string) => {
      if (m.paths.some((p) => p.from === from && p.to === to)) return;
      const r = addPath(m, from, to);
      if (r.model) m = r.model;
      else if (r.error) notes.push(`${nameOf(from)} → ${nameOf(to)}: ${r.error}`);
    };
    link(c.id, target);
    if (mainEffects) for (const f of factors) link(f, target);
    s.updateModel(model.id, () => m, { history: true });
    s.setSelection([c.id]);
    close();
    if (notes.length) s.showToast(`Some main-effect paths were not added. ${notes.join(' ')}`);
  };

  const select = (value: string, onChange: (v: string) => void, exclude: string[], allowNone = false) => (
    <select className="select" value={value} onChange={(e) => onChange(e.target.value)}>
      {allowNone && <option value="">(none)</option>}
      {!allowNone && !value && <option value="">Select…</option>}
      {cands
        .filter((c) => !exclude.includes(c.id) || c.id === value)
        .map((c) => (
          <option key={c.id} value={c.id}>
            {c.name}
          </option>
        ))}
    </select>
  );

  return (
    <Dialog
      title={interaction ? 'Add moderating effect' : 'Add quadratic effect'}
      icon={interaction ? <Merge /> : <SquareFunction />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={problems.length > 0} onClick={save}>
            OK
          </button>
        </>
      }
    >
      {cands.length < (interaction ? 3 : 2) ? (
        <p className="muted">The model needs at least {interaction ? 'three' : 'two'} constructs.</p>
      ) : (
        <>
          <div className="field">
            <label>Dependent variable</label>
            {select(target, setTarget, [])}
          </div>
          <div className="field">
            <label>Independent variable</label>
            {select(predictor, setPredictor, [target])}
          </div>
          {interaction && (
            <>
              <div className="field">
                <label>Moderator</label>
                {select(moderator, setModerator, [target, predictor])}
              </div>
              <div className="field">
                <label>Second moderator</label>
                {select(moderator2, setModerator2, [target, predictor, moderator], true)}
                <span className="hint">Optional: three-way interaction (include the two-way terms as well).</span>
              </div>
            </>
          )}
          <div className="field">
            <label>Name</label>
            <input className="input" value={customName ?? autoName} onChange={(e) => setCustomName(e.target.value)} />
          </div>
          {modelTypeOf(model) === 'pls' ? (
            <TermFields c={term} onChange={(p) => setTerm((t) => ({ ...t, ...p }))} />
          ) : (
            <p className="hint" style={{ margin: '0 0 8px' }}>
              {modelTypeOf(model) === 'cbsem'
                ? 'CB-SEM: the latent interaction is measured by all products of the double-mean-centered indicators of its constructs (unconstrained product indicator approach).'
                : 'The term is the product of the construct scores in the data metric chosen in the calculation settings (mean-centered or standardized scores give interpretable main effects).'}
            </p>
          )}
          <div className="field">
            <label>Main effects</label>
            <label className="check">
              <input type="checkbox" checked={mainEffects} onChange={(e) => setMainEffects(e.target.checked)} /> Add missing paths from the {interaction ? 'independent variable and moderator(s)' : 'independent variable'} to the dependent variable
            </label>
          </div>
          {problems.length > 0 && <p className="hint" style={{ color: 'var(--bad-fg)', margin: 0 }}>{problems[0]}</p>}
        </>
      )}
    </Dialog>
  );
}

/** Fields of a higher-order construct (lower-order constructs, mode, approach). */
export function HocFields({ model, value, onChange, selfId }: { model: ModelItem; value: Pick<UIConstruct, 'factors' | 'mode' | 'hocApproach'>; onChange: (p: Partial<UIConstruct>) => void; selfId?: string }) {
  const locs = value.factors ?? [];
  const options = standardConstructs(model).filter((c) => c.id !== selfId);
  return (
    <>
      <div className="field" style={{ alignItems: 'start' }}>
        <label>Lower-order constructs ({locs.length})</label>
        <div className="chip-list" style={{ maxHeight: 180, overflow: 'auto' }}>
          {options.length === 0 && <span className="faint">No constructs available.</span>}
          {options.map((c) => (
            <label key={c.id} className="check">
              <input
                type="checkbox"
                checked={locs.includes(c.id)}
                onChange={(e) => onChange({ factors: e.target.checked ? [...locs, c.id] : locs.filter((x) => x !== c.id) })}
              />{' '}
              {c.name} <span className="faint">({c.mode === 'A' ? 'reflective' : 'formative'})</span>
            </label>
          ))}
        </div>
      </div>
      <div className="field">
        <label>Higher-order construct</label>
        <Radio
          name="hocmode"
          value={value.mode ?? 'A'}
          onChange={(v) => onChange({ mode: v })}
          options={[
            ['A', 'Reflective (Mode A): HOC → LOCs'],
            ['B', 'Formative (Mode B): LOCs → HOC'],
          ]}
        />
      </div>
      <div className="field" style={{ alignItems: 'start' }}>
        <label>Approach</label>
        <div className="radio-group">
          {HOC_APPROACHES.map(([v, label, hint]) => (
            <label key={v} title={hint}>
              <input type="radio" name="hocapproach" checked={(value.hocApproach ?? 'repeatedIndicators') === v} onChange={() => onChange({ hocApproach: v })} /> {label}
            </label>
          ))}
          <span className="hint">{HOC_APPROACHES.find((a) => a[0] === (value.hocApproach ?? 'repeatedIndicators'))?.[2]}</span>
        </div>
      </div>
    </>
  );
}

/** Create a higher-order construct from lower-order constructs. */
export function HocDialog({ d }: { d: Extract<DialogState, { kind: 'hoc' }> }) {
  const close = useApp((s) => s.closeDialog);
  const model = useApp((s) => findModel(s.projects, d.modelId)?.model);
  const [v, setV] = useState<Pick<UIConstruct, 'factors' | 'mode' | 'hocApproach'>>({ factors: d.locIds, mode: 'A', hocApproach: 'repeatedIndicators' });
  const [name, setName] = useState(() => (model ? uniqueConstructName('HOC', model.constructs.map((c) => c.name)) : 'HOC'));
  const [movePaths, setMovePaths] = useState(true);
  if (!model) return null;
  const locs = v.factors ?? [];
  const problems: string[] = [];
  if (locs.length < 2) problems.push('Select at least two lower-order constructs.');
  if (!name.trim()) problems.push('Enter a name.');
  else if (model.constructs.some((c) => c.name === name.trim())) problems.push(`A construct named “${name.trim()}” already exists.`);
  const locPaths = model.paths.filter((p) => locs.includes(p.from) || locs.includes(p.to));

  const save = () => {
    if (problems.length) return;
    const s = useApp.getState();
    const lc = model.constructs.filter((c) => locs.includes(c.id));
    const id = uid('c');
    const h: UIConstruct = {
      id,
      name: name.trim(),
      mode: v.mode ?? 'A',
      indicators: [],
      x: Math.round((Math.max(...lc.map((c) => c.x)) + 230) / 10) * 10,
      y: Math.round(lc.reduce((a, c) => a + c.y, 0) / lc.length / 10) * 10,
      side: 'left',
      notes: '',
      kind: 'hoc',
      factors: locs,
      hocApproach: v.hocApproach ?? 'repeatedIndicators',
    };
    let m: ModelItem = { ...model, constructs: [...model.constructs, h] };
    if (movePaths) {
      const moved = m.paths.filter((p) => locs.includes(p.from) || locs.includes(p.to));
      m = { ...m, paths: m.paths.filter((p) => !moved.includes(p)) };
      for (const p of moved) {
        const from = locs.includes(p.from) ? id : p.from;
        const to = locs.includes(p.to) ? id : p.to;
        if (from === to || m.paths.some((q) => q.from === from && q.to === to)) continue;
        const r = addPath(m, from, to);
        if (r.model) m = r.model;
      }
    }
    s.updateModel(model.id, () => m, { history: true });
    s.setSelection([id]);
    close();
  };

  return (
    <Dialog
      title="Create higher-order construct"
      icon={<Layers />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={problems.length > 0} onClick={save}>
            OK
          </button>
        </>
      }
    >
      <div className="field">
        <label>Name</label>
        <input className="input" autoFocus value={name} onChange={(e) => setName(e.target.value)} />
      </div>
      <HocFields model={model} value={v} onChange={(p) => setV((x) => ({ ...x, ...p }))} />
      <div className="field">
        <label>Structural paths</label>
        <label className="check">
          <input type="checkbox" checked={movePaths} onChange={(e) => setMovePaths(e.target.checked)} /> Move the {locPaths.length} path(s) of the lower-order constructs to the higher-order construct
        </label>
      </div>
      {problems.length > 0 && <p className="hint" style={{ color: 'var(--bad-fg)', margin: 0 }}>{problems[0]}</p>}
    </Dialog>
  );
}
