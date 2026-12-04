import { type ReactNode } from 'react';
import { ClipboardCheck, ExternalLink, Network, PanelRightClose, Trash2, X } from 'lucide-react';
import { activeTab, findDataset, findModel, useApp } from '../state/store';
import { MODEL_TYPE_HINT, MODEL_TYPE_LABEL, modelTypeOf, type ModelType } from '../state/types';
import type { IndicatorSide, ModelItem, UIConstruct } from '../state/types';
import { parsedDataset } from '../data/datasets';
import { checkModel, newModel, openItem } from './actions';
import { editorCommand } from '../views/model/commands';

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="field">
      <label>{label}</label>
      <div>{children}</div>
    </div>
  );
}

/** Text input that commits on blur / Enter (Escape reverts). */
function CommitInput({ value, onCommit, multiline }: { value: string; onCommit: (v: string) => void; multiline?: boolean }) {
  const props = {
    defaultValue: value,
    className: 'input',
    style: { width: '100%' },
    onBlur: (e: { currentTarget: { value: string } }) => {
      if (e.currentTarget.value !== value) onCommit(e.currentTarget.value);
    },
    onKeyDown: (e: React.KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !multiline) e.currentTarget.blur();
      if (e.key === 'Escape') {
        e.currentTarget.value = value;
        e.currentTarget.blur();
      }
    },
  };
  return multiline ? <textarea key={value} rows={4} {...props} /> : <input key={value} {...props} />;
}

const SIDES: IndicatorSide[] = ['left', 'right', 'top', 'bottom'];

function ConstructProps({ model, c }: { model: ModelItem; c: UIConstruct }) {
  const s = useApp.getState();
  const change = (fn: (c: UIConstruct) => UIConstruct, layout = false) => {
    const apply = (m: ModelItem) => ({ ...m, constructs: m.constructs.map((x) => (x.id === c.id ? fn(x) : x)) });
    if (layout) {
      s.pushHistory(model.id);
      s.updateLayout(model.id, apply);
    } else s.updateModel(model.id, apply, { history: true });
  };
  const preds = model.paths.filter((p) => p.to === c.id).length;
  const succs = model.paths.filter((p) => p.from === c.id).length;
  const kind = c.kind ?? 'standard';
  if (kind !== 'standard') {
    const nameOf = (id: string) => model.constructs.find((x) => x.id === id)?.name ?? '?';
    const title = kind === 'hoc' ? 'Higher-order construct' : kind === 'interaction' ? 'Moderating effect' : 'Quadratic effect';
    const method = c.method === 'productIndicator' ? 'Product indicator' : c.method === 'orthogonalizing' ? 'Orthogonalizing' : 'Two-stage';
    const approach = { repeatedIndicators: 'Repeated indicators', extendedRepeatedIndicators: 'Extended repeated indicators', embeddedTwoStage: 'Embedded two-stage', disjointTwoStage: 'Disjoint two-stage' }[c.hocApproach ?? 'repeatedIndicators'];
    return (
      <>
        <div className="section-title">{title}</div>
        <Field label="Name">
          <CommitInput
            value={c.name}
            onCommit={(v) => {
              const name = v.trim();
              if (!name) return;
              if (model.constructs.some((x) => x.id !== c.id && x.name === name)) {
                s.showToast(`A construct named “${name}” already exists`);
                return;
              }
              change((x) => ({ ...x, name }));
            }}
          />
        </Field>
        {kind === 'hoc' ? (
          <>
            <Field label="Lower-order constructs">{(c.factors ?? []).map(nameOf).join(', ') || '—'}</Field>
            <Field label="Measurement model">{c.mode === 'A' ? 'Reflective (Mode A)' : 'Formative (Mode B)'}</Field>
            <Field label="Approach">{approach}</Field>
          </>
        ) : (
          <>
            <Field label="Constructs">{(c.factors ?? []).map(nameOf).join(' × ') || '—'}</Field>
            <Field label="Method">
              {method}
              {c.method === undefined || c.method === 'twoStage' ? ` (${c.termMetric === 'standardized' ? 'standardized' : 'unstandardized'} term)` : ''}
            </Field>
          </>
        )}
        <Field label="Role">
          <span className="muted">{succs ? `${succs} successor${succs > 1 ? 's' : ''}` : 'Not connected'}</span>
        </Field>
        <Field label="Notes">
          <CommitInput multiline value={c.notes} onCommit={(v) => change((x) => ({ ...x, notes: v }))} />
        </Field>
        <div className="row" style={{ marginTop: 8 }}>
          <button type="button" className="btn" onClick={() => s.openDialog({ kind: 'construct', modelId: model.id, constructId: c.id })}>
            Settings…
          </button>
          <button type="button" className="btn danger" onClick={() => editorCommand('delete')}>
            <Trash2 /> Delete
          </button>
        </div>
      </>
    );
  }
  return (
    <>
      <div className="section-title">Construct</div>
      <Field label="Name">
        <CommitInput
          value={c.name}
          onCommit={(v) => {
            const name = v.trim();
            if (!name) return;
            if (model.constructs.some((x) => x.id !== c.id && x.name === name)) {
              s.showToast(`A construct named “${name}” already exists`);
              return;
            }
            change((x) => ({ ...x, name }));
          }}
        />
      </Field>
      <Field label="Measurement model">
        <div className="seg">
          <button type="button" className={c.mode === 'A' ? 'on' : ''} onClick={() => c.mode !== 'A' && change((x) => ({ ...x, mode: 'A' }))}>
            Reflective (Mode A)
          </button>
          <button type="button" className={c.mode === 'B' ? 'on' : ''} onClick={() => c.mode !== 'B' && change((x) => ({ ...x, mode: 'B' }))}>
            Formative (Mode B)
          </button>
        </div>
      </Field>
      <Field label="Indicator position">
        <div className="seg">
          {SIDES.map((side) => (
            <button key={side} type="button" className={c.side === side ? 'on' : ''} onClick={() => c.side !== side && change((x) => ({ ...x, side }), true)}>
              {side[0].toUpperCase() + side.slice(1)}
            </button>
          ))}
        </div>
      </Field>
      <Field label={`Indicators (${c.indicators.length})`}>
        {c.indicators.length === 0 ? (
          <div className="faint">Drag indicators from the list onto the construct.</div>
        ) : (
          <div className="chip-list">
            {c.indicators.map((ind) => (
              <div className="chip" key={ind}>
                <span className="mono" style={{ fontSize: 12 }}>
                  {ind}
                </span>
                <span className="spacer" />
                <button type="button" title={`Remove ${ind}`} onClick={() => change((x) => ({ ...x, indicators: x.indicators.filter((i) => i !== ind) }))}>
                  <X />
                </button>
              </div>
            ))}
          </div>
        )}
      </Field>
      <Field label="Role">
        <span className="muted">
          {preds ? `Endogenous (${preds} predecessor${preds > 1 ? 's' : ''})` : 'Exogenous'}
          {succs ? `, ${succs} successor${succs > 1 ? 's' : ''}` : ''}
        </span>
      </Field>
      <Field label="Notes">
        <CommitInput multiline value={c.notes} onCommit={(v) => change((x) => ({ ...x, notes: v }))} />
      </Field>
      <div className="row" style={{ marginTop: 8 }}>
        <button type="button" className="btn danger" onClick={() => editorCommand('delete')}>
          <Trash2 /> Delete construct
        </button>
      </div>
    </>
  );
}

function ModelProps({ model }: { model: ModelItem }) {
  const s = useApp();
  const found = findModel(s.projects, model.id);
  const rep = model.lastReportId ? s.reports[model.lastReportId] : undefined;
  const valid = rep && rep.modelVersion === model.version;
  const selection = s.selection;
  const pathSel = model.paths.filter((p) => selection.includes(p.id));
  const noteSel = model.notes.filter((n) => selection.includes(n.id));
  const indSel = selection.filter((id) => id.includes('::'));
  const name = (id: string) => model.constructs.find((c) => c.id === id)?.name ?? '?';

  if (selection.length === 1 && pathSel.length === 1) {
    const p = pathSel[0];
    return (
      <>
        <div className="section-title">Path</div>
        <Field label="From → to">
          <span className="mono">
            {name(p.from)} → {name(p.to)}
          </span>
        </Field>
        {valid && rep.data.overlay.paths[`${name(p.from)} -> ${name(p.to)}`] && (
          <Field label="Estimate">
            <span className="mono">{rep.data.overlay.paths[`${name(p.from)} -> ${name(p.to)}`].coef?.toFixed(3)}</span>
          </Field>
        )}
        <button type="button" className="btn danger" onClick={() => editorCommand('delete')}>
          <Trash2 /> Delete path
        </button>
      </>
    );
  }
  if (selection.length === 1 && noteSel.length === 1) {
    const n = noteSel[0];
    return (
      <>
        <div className="section-title">Comment</div>
        <Field label="Text">
          <CommitInput
            multiline
            value={n.text}
            onCommit={(v) => s.updateModel(model.id, (m) => ({ ...m, notes: m.notes.map((x) => (x.id === n.id ? { ...x, text: v } : x)) }), { history: true })}
          />
        </Field>
      </>
    );
  }
  if (selection.length === 1 && indSel.length === 1) {
    const [cid, ind] = indSel[0].split('::');
    return (
      <>
        <div className="section-title">Indicator</div>
        <Field label="Name">
          <span className="mono">{ind}</span>
        </Field>
        <Field label="Construct">{name(cid)}</Field>
        <button type="button" className="btn danger" onClick={() => editorCommand('delete')}>
          <X /> Remove from construct
        </button>
      </>
    );
  }
  if (selection.length > 1)
    return (
      <>
        <div className="section-title">{selection.length} elements selected</div>
        <button type="button" className="btn danger" onClick={() => editorCommand('delete')}>
          <Trash2 /> Delete selection
        </button>
      </>
    );

  return (
    <>
      <div className="section-title">Model</div>
      <Field label="Name">
        <CommitInput value={model.name} onCommit={(v) => v.trim() && s.renameItem('model', model.id, v.trim())} />
      </Field>
      <Field label="Model type">
        <select
          className="select"
          style={{ width: '100%' }}
          value={modelTypeOf(model)}
          title={MODEL_TYPE_HINT[modelTypeOf(model)]}
          onChange={(e) => s.updateModel(model.id, (m) => ({ ...m, type: e.target.value as ModelType }), { history: true })}
        >
          {(Object.keys(MODEL_TYPE_LABEL) as ModelType[]).map((t) => (
            <option key={t} value={t}>
              {MODEL_TYPE_LABEL[t]}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Dataset">
        <select
          className="select"
          style={{ width: '100%' }}
          value={model.datasetId ?? ''}
          onChange={(e) => s.updateModel(model.id, (m) => ({ ...m, datasetId: e.target.value || null }), { history: true })}
        >
          <option value="">(none)</option>
          {found?.project.datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>
      </Field>
      <Field label="Elements">
        <span className="muted">
          {model.constructs.length} constructs, {model.paths.length} paths, {new Set(model.constructs.flatMap((c) => c.indicators)).size} indicators
        </span>
      </Field>
      <Field label="Results on the diagram">
        {valid ? (
          <button type="button" className="btn" onClick={() => openItem('report', rep.id)}>
            <ExternalLink /> {rep.name}
          </button>
        ) : (
          <span className="faint">{rep ? 'The model changed after the last calculation. Calculate again.' : 'None yet. Use the Calculate menu.'}</span>
        )}
      </Field>
      <div className="row" style={{ marginTop: 8 }}>
        <button type="button" className="btn" onClick={() => checkModel(model.id)}>
          <ClipboardCheck /> Check model
        </button>
      </div>
      <p className="faint" style={{ fontSize: 11.5, marginTop: 14 }}>
        Select a construct to edit it here, or double-click it to open its dialog.
      </p>
    </>
  );
}

function DatasetProps({ id }: { id: string }) {
  const d = useApp((s) => findDataset(s.projects, id)?.dataset);
  const projectId = useApp((s) => findDataset(s.projects, id)?.project.id);
  if (!d) return null;
  let info = '';
  try {
    const p = parsedDataset(d);
    const miss = p.missing.reduce((a, b) => a + b, 0);
    info = `${p.n} observations, ${p.names.length} variables, ${miss} missing cells`;
  } catch (e) {
    info = e instanceof Error ? e.message : 'Cannot be read';
  }
  return (
    <>
      <div className="section-title">Dataset</div>
      <Field label="Name">
        <CommitInput value={d.name} onCommit={(v) => v.trim() && useApp.getState().renameItem('data', d.id, v.trim())} />
      </Field>
      <Field label="File">{d.fileName}</Field>
      <Field label="Content">{info}</Field>
      <Field label="Missing value marker">{d.settings.missingMarker ? <span className="mono">{d.settings.missingMarker}</span> : 'empty cells only'}</Field>
      <Field label="Data groups">{d.groups.length}</Field>
      <button type="button" className="btn" onClick={() => newModel(projectId, d.id)}>
        <Network /> New model with this dataset
      </button>
    </>
  );
}

export function PropertiesPanel() {
  const open = useApp((s) => s.propsOpen);
  const tab = useApp(activeTab);
  const model = useApp((s) => (tab?.kind === 'model' ? findModel(s.projects, tab.refId)?.model : undefined));
  const selection = useApp((s) => s.selection);
  const selectedConstruct = model && selection.length === 1 ? model.constructs.find((c) => c.id === selection[0]) : undefined;
  // reports use the full width; their details are shown in the report header
  const show = open && tab?.kind !== 'report';
  return (
    <aside className={`props ${show ? '' : 'collapsed'}`} aria-label="Properties">
      {show && (
        <>
          <div className="panel-head">
            <span>Properties</span>
            <span className="spacer" />
            <button type="button" className="tb-btn" title="Hide properties" onClick={() => useApp.getState().toggleProps()}>
              <PanelRightClose />
            </button>
          </div>
          <div className="panel-body">
            {!tab && <p className="faint">Open a model, dataset or report to see its properties.</p>}
            {model && (selectedConstruct ? <ConstructProps model={model} c={selectedConstruct} /> : <ModelProps model={model} />)}
            {tab?.kind === 'data' && <DatasetProps id={tab.refId} />}
          </div>
        </>
      )}
    </aside>
  );
}
