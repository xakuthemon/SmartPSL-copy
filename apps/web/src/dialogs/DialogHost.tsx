import { useEffect, useMemo, useState } from 'react';
import { CircleAlert, CircleCheck, CircleHelp, ClipboardCheck, Keyboard, Loader, Pencil, Users } from 'lucide-react';
import { findDataset, findModel, useApp, type DialogState } from '../state/store';
import type { IndicatorSide, UIConstruct } from '../state/types';
import { Logo } from '../brand/Logo';
import { compileRule, groupRows, parsedDataset } from '../data/datasets';
import { uid } from '../util/id';
import { Dialog } from './Dialog';
import { CalcDialog } from './CalcDialog';
import { MethodCalcDialog } from './MethodCalcDialog';
import { isMethodProcedure } from '../calc/procedures';
import { MODEL_TYPE_HINT, MODEL_TYPE_LABEL, type ModelType } from '../state/types';
import { EffectDialog, HocDialog, HocFields, TermFields } from './ModelElementDialogs';
import { IssueList } from './IssueList';

function PromptDialog({ d }: { d: Extract<DialogState, { kind: 'prompt' }> }) {
  const close = useApp((s) => s.closeDialog);
  const [v, setV] = useState(d.value);
  const ok = () => {
    close();
    d.onOk(v);
  };
  return (
    <Dialog
      small
      title={d.title}
      icon={<Pencil />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={!v.trim()} onClick={ok}>
            OK
          </button>
        </>
      }
    >
      <label className="col" style={{ gap: 4 }}>
        <span className="muted">{d.label}</span>
        <input
          className="input"
          autoFocus
          value={v}
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => setV(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && v.trim() && ok()}
        />
      </label>
    </Dialog>
  );
}

function NewModelDialog({ d }: { d: Extract<DialogState, { kind: 'newModel' }> }) {
  const close = useApp((s) => s.closeDialog);
  const [name, setName] = useState('Model');
  const [type, setType] = useState<ModelType>('pls');
  const ok = () => {
    if (!name.trim()) return;
    close();
    const s = useApp.getState();
    const id = s.createModel(d.projectId, name.trim(), d.datasetId, type);
    s.openTab('model', id, d.projectId);
  };
  return (
    <Dialog
      small
      title="New model"
      icon={<Pencil />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={!name.trim()} onClick={ok}>
            OK
          </button>
        </>
      }
    >
      <label className="col" style={{ gap: 4 }}>
        <span className="muted">Model name</span>
        <input className="input" autoFocus value={name} onFocus={(e) => e.currentTarget.select()} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && ok()} />
      </label>
      <div className="col" style={{ gap: 6, marginTop: 12 }}>
        <span className="muted">Model type</span>
        {(Object.keys(MODEL_TYPE_LABEL) as ModelType[]).map((t) => (
          <label key={t} className="type-option">
            <input type="radio" name="modelType" checked={type === t} onChange={() => setType(t)} />
            <span>
              <b>{MODEL_TYPE_LABEL[t]}</b>
              <span className="faint" style={{ display: 'block', fontSize: 12 }}>
                {MODEL_TYPE_HINT[t]}
              </span>
            </span>
          </label>
        ))}
      </div>
    </Dialog>
  );
}

function ConfirmDialog({ d }: { d: Extract<DialogState, { kind: 'confirm' }> }) {
  const close = useApp((s) => s.closeDialog);
  return (
    <Dialog
      small
      title={d.title}
      icon={<CircleAlert />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button
            type="button"
            className="btn primary"
            onClick={() => {
              close();
              d.onOk();
            }}
          >
            {d.okLabel ?? 'OK'}
          </button>
        </>
      }
    >
      <p style={{ margin: 0 }}>{d.message}</p>
    </Dialog>
  );
}

function MessageDialog({ title, icon, children }: { title: string; icon: React.ReactNode; children: React.ReactNode }) {
  const close = useApp((s) => s.closeDialog);
  return (
    <Dialog
      small
      title={title}
      icon={icon}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn primary" onClick={close}>
            OK
          </button>
        </>
      }
    >
      {children}
    </Dialog>
  );
}

function ProgressDialog({ d }: { d: Extract<DialogState, { kind: 'progress' }> }) {
  const [t0] = useState(() => performance.now());
  const [, tick] = useState(0);
  useEffect(() => {
    const id = window.setInterval(() => tick((x) => x + 1), 500);
    return () => window.clearInterval(id);
  }, []);
  const share = d.total > 0 ? Math.min(1, d.done / d.total) : 0;
  const secs = (performance.now() - t0) / 1000;
  return (
    <Dialog
      small
      title={d.title}
      icon={<Loader />}
      footer={
        <>
          <span className="muted">{secs.toFixed(0)} s</span>
          <span className="spacer" />
          <button type="button" className="btn" onClick={d.onCancel}>
            Cancel
          </button>
        </>
      }
    >
      <div className="col">
        <div className="row">
          <span>{d.phase}…</span>
          <span className="spacer" />
          <span className="mono muted">
            {d.total > 1 ? `${d.done.toLocaleString()} / ${d.total.toLocaleString()}` : ''} {(share * 100).toFixed(0)}%
          </span>
        </div>
        <div className="progress" role="progressbar" aria-valuenow={Math.round(share * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div style={{ width: `${share * 100}%` }} />
        </div>
      </div>
    </Dialog>
  );
}

const SIDES: IndicatorSide[] = ['left', 'right', 'top', 'bottom'];

function ConstructDialog({ d }: { d: Extract<DialogState, { kind: 'construct' }> }) {
  const close = useApp((s) => s.closeDialog);
  const model = useApp((s) => findModel(s.projects, d.modelId)?.model);
  const c0 = model?.constructs.find((c) => c.id === d.constructId);
  const [c, setC] = useState<UIConstruct | undefined>(c0);
  if (!model || !c0 || !c) return null;
  const duplicate = model.constructs.some((x) => x.id !== c.id && x.name === c.name.trim());
  const kind = c.kind ?? 'standard';
  const nameOf = (id: string) => model.constructs.find((x) => x.id === id)?.name ?? '?';
  const invalid = kind === 'hoc' && (c.factors?.length ?? 0) < 2;
  const save = () => {
    if (!c.name.trim() || duplicate || invalid) return;
    useApp.getState().updateModel(model.id, (m) => ({ ...m, constructs: m.constructs.map((x) => (x.id === c.id ? { ...c, name: c.name.trim() } : x)) }), { history: true });
    close();
  };
  const move = (i: number, delta: number) => {
    const list = [...c.indicators];
    const j = i + delta;
    if (j < 0 || j >= list.length) return;
    [list[i], list[j]] = [list[j], list[i]];
    setC({ ...c, indicators: list });
  };
  return (
    <Dialog
      title={`${kind === 'hoc' ? 'Higher-order construct' : kind === 'interaction' ? 'Moderating effect' : kind === 'quadratic' ? 'Quadratic effect' : 'Construct'}: ${c0.name}`}
      icon={<Pencil />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={!c.name.trim() || duplicate || invalid} onClick={save}>
            OK
          </button>
        </>
      }
    >
      <div className="field">
        <label>Name</label>
        <input className="input" autoFocus value={c.name} onChange={(e) => setC({ ...c, name: e.target.value })} onKeyDown={(e) => e.key === 'Enter' && save()} />
        {duplicate && <span className="hint" style={{ color: 'var(--bad-fg)' }}>Another construct already has this name.</span>}
      </div>
      {(kind === 'interaction' || kind === 'quadratic') && (
        <>
          <div className="field">
            <label>{kind === 'quadratic' ? 'Independent variable' : 'Independent variable × moderator'}</label>
            <span>{(c.factors ?? []).map(nameOf).join(' × ') || '—'}</span>
          </div>
          <TermFields c={c} onChange={(p) => setC({ ...c, ...p })} />
        </>
      )}
      {kind === 'hoc' && <HocFields model={model} selfId={c.id} value={c} onChange={(p) => setC({ ...c, ...p })} />}
      {kind === 'standard' && (
        <>
      <div className="field">
        <label>Measurement model</label>
        <div className="radio-group">
          <label>
            <input type="radio" checked={c.mode === 'A'} onChange={() => setC({ ...c, mode: 'A' })} /> Reflective (Mode A): construct → indicators
          </label>
          <label>
            <input type="radio" checked={c.mode === 'B'} onChange={() => setC({ ...c, mode: 'B' })} /> Formative (Mode B): indicators → construct
          </label>
        </div>
      </div>
      <div className="field">
        <label>Indicator position</label>
        <select className="select" value={c.side} onChange={(e) => setC({ ...c, side: e.target.value as IndicatorSide })}>
          {SIDES.map((s) => (
            <option key={s} value={s}>
              {s[0].toUpperCase() + s.slice(1)}
            </option>
          ))}
        </select>
      </div>
      <div className="field" style={{ alignItems: 'start' }}>
        <label>Indicators ({c.indicators.length})</label>
        <div className="chip-list">
          {c.indicators.length === 0 && <span className="faint">No indicators. Drag them from the indicator list onto the construct.</span>}
          {c.indicators.map((ind, i) => (
            <div className="chip" key={ind}>
              <span className="mono" style={{ fontSize: 12 }}>
                {ind}
              </span>
              <span className="spacer" />
              <button type="button" title="Move up" disabled={i === 0} onClick={() => move(i, -1)}>
                ▲
              </button>
              <button type="button" title="Move down" disabled={i === c.indicators.length - 1} onClick={() => move(i, 1)}>
                ▼
              </button>
              <button type="button" title="Remove" onClick={() => setC({ ...c, indicators: c.indicators.filter((x) => x !== ind) })}>
                ✕
              </button>
            </div>
          ))}
        </div>
      </div>
        </>
      )}
      <div className="field" style={{ alignItems: 'start' }}>
        <label>Notes</label>
        <textarea className="input" rows={3} value={c.notes} onChange={(e) => setC({ ...c, notes: e.target.value })} />
      </div>
    </Dialog>
  );
}

function GroupDialog({ d }: { d: Extract<DialogState, { kind: 'group' }> }) {
  const close = useApp((s) => s.closeDialog);
  const dataset = useApp((s) => findDataset(s.projects, d.datasetId)?.dataset);
  const [mode, setMode] = useState<'variable' | 'rule'>('variable');
  const [column, setColumn] = useState('');
  const [name, setName] = useState('');
  const [rule, setRule] = useState('');
  const parsed = useMemo(() => {
    try {
      return dataset ? parsedDataset(dataset) : null;
    } catch {
      return null;
    }
  }, [dataset]);
  const values = useMemo(() => {
    if (!parsed || !column) return [];
    const k = parsed.names.indexOf(column);
    const counts = new Map<number, number>();
    for (const v of parsed.columns[k]) if (!Number.isNaN(v)) counts.set(v, (counts.get(v) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => a[0] - b[0]);
  }, [parsed, column]);
  const ruleCheck = useMemo(() => {
    if (!parsed || !rule.trim()) return null;
    try {
      compileRule(rule, parsed.names);
      if (!dataset) return null;
      const rows = groupRows(dataset, { id: 'x', name: 'x', kind: 'rule', rule });
      return { n: rows.filter(Boolean).length };
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) };
    }
  }, [parsed, rule, dataset]);
  if (!dataset || !parsed) return null;
  const tooMany = values.length > 30;
  const add = () => {
    const s = useApp.getState();
    if (mode === 'variable') {
      if (!column || !values.length || tooMany) return;
      const groups = values.map(([v]) => ({ id: uid('grp'), name: `${column} = ${v}`, kind: 'variable' as const, column, value: v }));
      s.updateDataset(dataset.id, { groups: [...dataset.groups, ...groups] });
    } else {
      if (!ruleCheck || 'error' in ruleCheck || !name.trim()) return;
      s.updateDataset(dataset.id, { groups: [...dataset.groups, { id: uid('grp'), name: name.trim(), kind: 'rule', rule }] });
    }
    close();
  };
  const canAdd = mode === 'variable' ? !!column && values.length > 0 && !tooMany : !!name.trim() && !!ruleCheck && !('error' in ruleCheck);
  return (
    <Dialog
      title="Add data groups"
      icon={<Users />}
      onClose={close}
      footer={
        <>
          <span className="spacer" />
          <button type="button" className="btn" onClick={close}>
            Cancel
          </button>
          <button type="button" className="btn primary" disabled={!canAdd} onClick={add}>
            Add
          </button>
        </>
      }
    >
      <div className="dlg-tabs">
        <button type="button" className={`dlg-tab ${mode === 'variable' ? 'active' : ''}`} onClick={() => setMode('variable')}>
          By variable
        </button>
        <button type="button" className={`dlg-tab ${mode === 'rule' ? 'active' : ''}`} onClick={() => setMode('rule')}>
          By rule
        </button>
      </div>
      {mode === 'variable' ? (
        <>
          <div className="field">
            <label>Grouping variable</label>
            <select className="select" value={column} onChange={(e) => setColumn(e.target.value)}>
              <option value="">Select a variable…</option>
              {parsed.names.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
            <span className="hint">One group is created for each distinct value.</span>
          </div>
          {column && (
            <div className="field" style={{ alignItems: 'start' }}>
              <label>Groups</label>
              <div>
                {tooMany ? (
                  <span style={{ color: 'var(--bad-fg)' }}>{values.length} distinct values — choose a categorical variable (at most 30 values) or define a rule.</span>
                ) : (
                  values.map(([v, n]) => (
                    <div key={v} className="mono" style={{ fontSize: 12 }}>
                      {column} = {v} <span className="faint">({n} observations)</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </>
      ) : (
        <>
          <div className="field">
            <label>Group name</label>
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Young customers" />
          </div>
          <div className="field">
            <label>Rule</label>
            <input className="input mono" value={rule} onChange={(e) => setRule(e.target.value)} placeholder="e.g. age < 35 AND group = 1" />
            <span className="hint">Compare variables with numbers using = != &lt; &lt;= &gt; &gt;=; combine with AND, OR and parentheses.</span>
          </div>
          {ruleCheck && (
            <div className="field">
              <label>Result</label>
              {'error' in ruleCheck ? <span style={{ color: 'var(--bad-fg)' }}>{ruleCheck.error}</span> : <span>{ruleCheck.n} observations</span>}
            </div>
          )}
        </>
      )}
    </Dialog>
  );
}

const SHORTCUTS: [string, string][] = [
  ['V', 'Select tool'],
  ['L', 'Add construct tool'],
  ['C', 'Connect tool'],
  ['N', 'Comment tool'],
  ['Esc', 'Back to the select tool / clear selection'],
  ['Del / Backspace', 'Delete the selection'],
  ['Ctrl+Z', 'Undo'],
  ['Ctrl+Y / Ctrl+Shift+Z', 'Redo'],
  ['Ctrl+C / Ctrl+X / Ctrl+V', 'Copy / cut / paste constructs, paths and comments'],
  ['Ctrl+A', 'Select all'],
  ['F2', 'Rename the selected construct'],
  ['Arrow keys', 'Move the selection (Shift: larger steps)'],
  ['Ctrl++ / Ctrl+- / Ctrl+0', 'Zoom in / zoom out / fit to screen'],
  ['Shift+drag', 'Selection rectangle'],
  ['Middle mouse drag', 'Pan the canvas'],
];

export function DialogHost() {
  const d = useApp((s) => s.dialog);
  if (!d) return null;
  switch (d.kind) {
    case 'calc':
      return isMethodProcedure(d.procedure) ? (
        <MethodCalcDialog key={`${d.procedure}-${d.modelId}`} procedure={d.procedure} modelId={d.modelId} />
      ) : (
        <CalcDialog key={`${d.procedure}-${d.modelId}`} procedure={d.procedure} modelId={d.modelId} />
      );
    case 'newModel':
      return <NewModelDialog d={d} />;
    case 'progress':
      return <ProgressDialog d={d} />;
    case 'prompt':
      return <PromptDialog d={d} />;
    case 'confirm':
      return <ConfirmDialog d={d} />;
    case 'construct':
      return <ConstructDialog d={d} />;
    case 'effect':
      return <EffectDialog d={d} />;
    case 'hoc':
      return <HocDialog d={d} />;
    case 'group':
      return <GroupDialog d={d} />;
    case 'issues':
      return (
        <MessageDialog title={d.title} icon={<ClipboardCheck />}>
          {d.issues.length ? (
            <IssueList issues={d.issues} />
          ) : (
            <div className="issue info">
              <CircleCheck /> <span>No problems found. The model can be estimated.</span>
            </div>
          )}
        </MessageDialog>
      );
    case 'error':
      return (
        <MessageDialog title={d.title} icon={<CircleAlert />}>
          <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{d.message}</p>
        </MessageDialog>
      );
    case 'about':
      return (
        <MessageDialog title="About Latentis" icon={<CircleHelp />}>
          <div className="row" style={{ alignItems: 'flex-start', gap: 14 }}>
            <Logo size={48} />
            <div>
              <p style={{ marginTop: 0 }}>
                <b>Latentis 0.1</b> — partial least squares structural equation modeling in the browser.
              </p>
              <p>All calculations run on this device. Data and projects are stored in this browser only and can be exported as .json files.</p>
              <p className="muted" style={{ fontSize: 12 }}>
                Methods: Lohmöller (1989); Hair, Hult, Ringle &amp; Sarstedt, A Primer on PLS-SEM; Dijkstra &amp; Henseler (2015); Henseler, Ringle &amp; Sarstedt (2015);
                Kock &amp; Hadaya (2018); Sharma et al. (2019); Efron &amp; Tibshirani (1993).
              </p>
            </div>
          </div>
        </MessageDialog>
      );
    case 'shortcuts':
      return (
        <MessageDialog title="Keyboard shortcuts" icon={<Keyboard />}>
          <table className="grid" style={{ width: '100%' }}>
            <tbody>
              {SHORTCUTS.map(([k, v]) => (
                <tr key={k}>
                  <th>
                    <span className="kbd">{k}</span>
                  </th>
                  <td className="text">{v}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </MessageDialog>
      );
  }
}
