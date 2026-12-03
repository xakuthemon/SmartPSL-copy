import { useEffect, useMemo, useRef } from 'react';
import { ReactFlowProvider, useReactFlow } from '@xyflow/react';
import {
  AlignCenterHorizontal,
  AlignCenterVertical,
  AlignEndHorizontal,
  AlignEndVertical,
  AlignHorizontalDistributeCenter,
  AlignStartHorizontal,
  AlignStartVertical,
  AlignVerticalDistributeCenter,
  ChevronDown,
  CirclePlus,
  ClipboardCheck,
  ExternalLink,
  Layers,
  LayoutGrid,
  Maximize,
  Merge,
  MousePointer2,
  Play,
  Redo2,
  Spline,
  SquareFunction,
  StickyNote,
  Trash2,
  Undo2,
  Waypoints,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { findModel, useApp, type Tool } from '../../state/store';
import { DEFAULT_DISPLAY, type DisplayOptions } from '../../state/types';
import { ToolbarPortal } from '../../shell/ToolbarSlot';
import { openMenuBelow } from '../../shell/ContextMenu';
import { checkModel, openCalculation, openItem } from '../../shell/actions';
import { calcMenuEntries } from '../../shell/MenuBar';
import { ModelCanvas, modelActions } from './ModelCanvas';
import { registerEditor, type EditorCommand } from './commands';
import { align, autoLayout, distribute, type AlignMode } from './layout';
import { copyElements, pasteElements } from './ops';
import type { OverlayCtx } from './graph';
import { hasInference } from '../../calc/procedures';


export function DisplaySelects({ display, onChange, inference, disabled }: { display: DisplayOptions; onChange: (d: Partial<DisplayOptions>) => void; inference: boolean; disabled: boolean }) {
  return (
    <span className="tb-group" title={disabled ? 'Results appear after a calculation' : undefined}>
      <span className="tb-label">Show: constructs</span>
      <select className="tb-select" disabled={disabled} value={display.constructs} onChange={(e) => onChange({ constructs: e.target.value as DisplayOptions['constructs'] })}>
        <option value="r2">R-square</option>
        <option value="r2adj">R-square adjusted</option>
        <option value="ave">AVE</option>
        <option value="alpha">Cronbach's alpha</option>
        <option value="rhoA">rho_a</option>
        <option value="rhoC">rho_c</option>
        <option value="none">None</option>
      </select>
      <span className="tb-label">Paths</span>
      <select className="tb-select" disabled={disabled} value={display.paths} onChange={(e) => onChange({ paths: e.target.value as DisplayOptions['paths'] })}>
        <option value="coef">Path coefficients</option>
        <option value="t" disabled={!inference}>
          t values
        </option>
        <option value="p" disabled={!inference}>
          p values
        </option>
        <option value="coef_p" disabled={!inference}>
          Coefficients (p values)
        </option>
        <option value="coef_t" disabled={!inference}>
          Coefficients (t values)
        </option>
        <option value="none">None</option>
      </select>
      <span className="tb-label">Outer model</span>
      <select className="tb-select" disabled={disabled} value={display.outer} onChange={(e) => onChange({ outer: e.target.value as DisplayOptions['outer'] })}>
        <option value="auto">Loadings / weights</option>
        <option value="loading">Outer loadings</option>
        <option value="weight">Outer weights</option>
        <option value="t" disabled={!inference}>
          t values
        </option>
        <option value="p" disabled={!inference}>
          p values
        </option>
        <option value="none">None</option>
      </select>
    </span>
  );
}

function Inner({ modelId }: { modelId: string }) {
  const model = useApp((s) => findModel(s.projects, modelId)?.model);
  const tool = useApp((s) => s.tool);
  const selection = useApp((s) => s.selection);
  const hist = useApp((s) => s.history[modelId]);
  const report = useApp((s) => (model?.lastReportId ? s.reports[model.lastReportId] : undefined));
  const display = useApp((s) => s.display[modelId]) ?? DEFAULT_DISPLAY;
  const rf = useReactFlow();
  const actions = useMemo(() => modelActions(modelId), [modelId]);
  const pasteCount = useRef(0);

  const valid = !!report && !!model && report.modelVersion === model.version;
  const overlay = useMemo<OverlayCtx | null>(
    () => (valid && report ? { ov: report.data.overlay, alpha: report.data.alpha ?? 0.05, inference: hasInference(report.procedure) } : null),
    [valid, report],
  );
  const content = useMemo(() => (model ? { constructs: model.constructs, paths: model.paths, notes: model.notes } : null), [model]);

  // ---------- commands (menu bar, keyboard)
  const run = (cmd: EditorCommand) => {
    const s = useApp.getState();
    const m = findModel(s.projects, modelId)?.model;
    if (!m) return;
    const sel = new Set(s.selection);
    switch (cmd) {
      case 'copy':
      case 'cut': {
        const clip = copyElements(m, sel);
        if (!clip) return;
        s.setClipboard(clip);
        pasteCount.current = 0;
        if (cmd === 'cut') actions.remove(sel);
        else s.showToast('Copied');
        return;
      }
      case 'paste': {
        if (!s.clipboard) return;
        pasteCount.current += 1;
        const r = pasteElements(m, s.clipboard, 40 * pasteCount.current);
        actions.edit(() => r.model);
        s.setSelection(r.ids);
        return;
      }
      case 'delete':
        actions.remove(sel);
        return;
      case 'selectAll':
        s.setSelection([...m.constructs.map((c) => c.id), ...m.notes.map((n) => n.id)]);
        return;
      case 'rename': {
        const c = m.constructs.find((x) => sel.has(x.id));
        if (c) actions.renameConstruct(c.id);
        return;
      }
      case 'zoomIn':
        void rf.zoomIn({ duration: 150 });
        return;
      case 'zoomOut':
        void rf.zoomOut({ duration: 150 });
        return;
      case 'fit':
        void rf.fitView({ padding: 0.15, maxZoom: 1.5, duration: 200 });
        return;
      case 'autoLayout':
        actions.layout((x) => ({ ...x, ...autoLayout(x) }));
        window.setTimeout(() => void rf.fitView({ padding: 0.15, maxZoom: 1.5, duration: 200 }), 50);
        return;
    }
  };
  const runRef = useRef(run);
  runRef.current = run;
  useEffect(() => registerEditor((c) => runRef.current(c)), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const s = useApp.getState();
      if (s.dialog) return;
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
      const mod = e.ctrlKey || e.metaKey;
      const key = e.key.toLowerCase();
      const go = (c: EditorCommand) => {
        e.preventDefault();
        runRef.current(c);
      };
      if (mod && key === 'z' && !e.shiftKey) return (e.preventDefault(), s.undo(modelId));
      if (mod && (key === 'y' || (key === 'z' && e.shiftKey))) return (e.preventDefault(), s.redo(modelId));
      if (mod && key === 'c') return go('copy');
      if (mod && key === 'x') return go('cut');
      if (mod && key === 'v') return go('paste');
      if (mod && key === 'a') return go('selectAll');
      if (mod && (key === '+' || key === '=')) return go('zoomIn');
      if (mod && key === '-') return go('zoomOut');
      if (mod && key === '0') return go('fit');
      if (mod || e.altKey) return;
      if (e.key === 'Delete' || e.key === 'Backspace') return go('delete');
      if (e.key === 'F2') return go('rename');
      if (e.key === 'Escape') {
        s.setTool('select');
        s.setSelection([]);
        return;
      }
      const tools: Record<string, Tool> = { v: 'select', l: 'construct', c: 'connect', n: 'note' };
      if (tools[key]) return s.setTool(tools[key]);
      if (e.key.startsWith('Arrow') && s.selection.length) {
        e.preventDefault();
        const step = e.shiftKey ? 50 : 10;
        const dx = e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0;
        const dy = e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0;
        const sel = new Set(s.selection);
        actions.layout((m) => ({
          ...m,
          constructs: m.constructs.map((c) => (sel.has(c.id) ? { ...c, x: c.x + dx, y: c.y + dy } : c)),
          notes: m.notes.map((n) => (sel.has(n.id) ? { ...n, x: n.x + dx, y: n.y + dy } : n)),
        }));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [modelId, actions]);

  if (!model || !content) return <div className="welcome">This model no longer exists.</div>;

  const selConstructs = model.constructs.filter((c) => selection.includes(c.id));
  // a selected path X -> Y presets the effect dialog
  const openEffect = (effect: 'interaction' | 'quadratic') => {
    const p = model.paths.find((x) => selection.includes(x.id));
    useApp.getState().openDialog({ kind: 'effect', modelId, effect, predictorId: p?.from, targetId: p?.to });
  };
  const applyPositions = (pos: Map<string, { x: number; y: number }>) => {
    if (!pos.size) return;
    actions.layout((m) => ({ ...m, constructs: m.constructs.map((c) => (pos.has(c.id) ? { ...c, ...pos.get(c.id)! } : c)) }));
  };
  const alignMenu = (el: HTMLElement) =>
    openMenuBelow(el, [
      { title: `Align (${selConstructs.length} constructs selected)` },
      ...(
        [
          ['left', 'Align left', <AlignStartVertical key="l" />],
          ['center', 'Align centers horizontally', <AlignCenterVertical key="c" />],
          ['right', 'Align right', <AlignEndVertical key="r" />],
          ['top', 'Align top', <AlignStartHorizontal key="t" />],
          ['middle', 'Align centers vertically', <AlignCenterHorizontal key="m" />],
          ['bottom', 'Align bottom', <AlignEndHorizontal key="b" />],
        ] as [AlignMode, string, React.ReactNode][]
      ).map(([mode, label, icon]) => ({ label, icon, disabled: selConstructs.length < 2, onClick: () => applyPositions(align(selConstructs, mode)) })),
      { sep: true },
      {
        label: 'Distribute horizontally',
        icon: <AlignHorizontalDistributeCenter />,
        disabled: selConstructs.length < 3,
        onClick: () => applyPositions(distribute(selConstructs, 'horizontal')),
      },
      {
        label: 'Distribute vertically',
        icon: <AlignVerticalDistributeCenter />,
        disabled: selConstructs.length < 3,
        onClick: () => applyPositions(distribute(selConstructs, 'vertical')),
      },
    ]);

  const toolBtn = (t: Tool, icon: React.ReactNode, label: string, key: string) => (
    <button type="button" className={`tb-btn ${tool === t ? 'active' : ''}`} title={`${label} (${key})`} aria-pressed={tool === t} onClick={() => useApp.getState().setTool(t)}>
      {icon}
      <span>{label}</span>
    </button>
  );

  return (
    <>
      <ToolbarPortal>
        {toolBtn('select', <MousePointer2 />, 'Select', 'V')}
        {toolBtn('construct', <CirclePlus />, 'Construct', 'L')}
        {toolBtn('connect', <Spline />, 'Connect', 'C')}
        {toolBtn('note', <StickyNote />, 'Comment', 'N')}
        <span className="tb-sep" />
        <button type="button" className="tb-btn" title="Moderating effect: add an interaction term" onClick={() => openEffect('interaction')}>
          <Merge />
        </button>
        <button type="button" className="tb-btn" title="Quadratic effect: add a squared term" onClick={() => openEffect('quadratic')}>
          <SquareFunction />
        </button>
        <button type="button" className="tb-btn" title="Gaussian copula approach (endogeneity test)" onClick={() => openCalculation('copula', modelId)}>
          <Waypoints />
        </button>
        <button
          type="button"
          className="tb-btn"
          title="Higher-order construct: combine the selected constructs"
          onClick={() => useApp.getState().openDialog({ kind: 'hoc', modelId, locIds: selConstructs.filter((c) => (c.kind ?? 'standard') === 'standard').map((c) => c.id) })}
        >
          <Layers />
        </button>
        <span className="tb-sep" />
        <button type="button" className="tb-btn" title="Undo (Ctrl+Z)" disabled={!hist?.past.length} onClick={() => useApp.getState().undo(modelId)}>
          <Undo2 />
        </button>
        <button type="button" className="tb-btn" title="Redo (Ctrl+Y)" disabled={!hist?.future.length} onClick={() => useApp.getState().redo(modelId)}>
          <Redo2 />
        </button>
        <button type="button" className="tb-btn" title="Delete selection (Del)" disabled={!selection.length} onClick={() => run('delete')}>
          <Trash2 />
        </button>
        <span className="tb-sep" />
        <button type="button" className="tb-btn" title="Align and distribute selected constructs" onClick={(e) => alignMenu(e.currentTarget)}>
          <AlignStartVertical />
          <ChevronDown size={12} />
        </button>
        <button type="button" className="tb-btn" title="Auto-layout" onClick={() => run('autoLayout')}>
          <LayoutGrid />
        </button>
        <button type="button" className="tb-btn" title="Zoom in (Ctrl++)" onClick={() => run('zoomIn')}>
          <ZoomIn />
        </button>
        <button type="button" className="tb-btn" title="Zoom out (Ctrl+-)" onClick={() => run('zoomOut')}>
          <ZoomOut />
        </button>
        <button type="button" className="tb-btn" title="Fit to screen (Ctrl+0)" onClick={() => run('fit')}>
          <Maximize />
        </button>
        <span className="tb-sep" />
        <button type="button" className="tb-btn" title="Check the model for problems" onClick={() => checkModel(modelId)}>
          <ClipboardCheck /> <span>Check</span>
        </button>
        <button type="button" className="tb-btn primary" onClick={(e) => openMenuBelow(e.currentTarget, calcMenuEntries(modelId))}>
          <Play /> <span>Calculate</span> <ChevronDown size={13} />
        </button>
        <span className="tb-sep" />
        <DisplaySelects display={display} inference={!!overlay?.inference} disabled={!overlay} onChange={(d) => useApp.getState().setDisplay(modelId, d)} />
      </ToolbarPortal>
      <ModelCanvas content={content} display={display} overlay={overlay} editable modelId={modelId} viewKey={`model:${modelId}`} />
      {report && (
        <div className="results-badge">
          {valid ? (
            <>
              Showing results: <b>{report.name}</b>
              <button type="button" className="link" onClick={() => openItem('report', report.id)}>
                <ExternalLink size={12} /> Open report
              </button>
            </>
          ) : (
            <span className="muted">The model changed after the last calculation — calculate again to show results.</span>
          )}
        </div>
      )}
      {model.constructs.length === 0 && (
        <div className="canvas-empty">
          <b>Empty model.</b> Drag indicators from the list on the left onto the canvas to create constructs, or pick the Construct tool (L) and click on the canvas.
        </div>
      )}
    </>
  );
}

export function ModelEditor({ modelId }: { modelId: string }) {
  return (
    <ReactFlowProvider>
      <Inner modelId={modelId} />
    </ReactFlowProvider>
  );
}
