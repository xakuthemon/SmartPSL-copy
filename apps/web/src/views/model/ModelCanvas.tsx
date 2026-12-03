import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import {
  applyNodeChanges,
  Background,
  BackgroundVariant,
  ConnectionMode,
  Controls,
  MiniMap,
  ReactFlow,
  useReactFlow,
  type Connection,
  type EdgeChange,
  type NodeChange,
  type OnMove,
  type Viewport,
} from '@xyflow/react';
import { ArrowBigDown, ArrowBigLeft, ArrowBigRight, ArrowBigUp, ClipboardPaste, FlipHorizontal, Layers, LayoutGrid, Merge, Pencil, Repeat, SquareFunction, StickyNote, Trash2, X, CirclePlus } from 'lucide-react';
import { findModel, newConstruct, useApp } from '../../state/store';
import { isTermUI, type DisplayOptions, type IndicatorSide, type ModelContent, type ModelItem } from '../../state/types';
import { uid } from '../../util/id';
import { openContextMenu, type MenuEntry } from '../../shell/ContextMenu';
import { INDICATOR_MIME } from '../../shell/IndicatorList';
import { prompt } from '../../shell/actions';
import { buildGraph, type FlowEdge, type FlowNode, type OverlayCtx } from './graph';
import { ConstructNode, IndicatorNode, NoteNode, TermNode } from './nodes';
import { FloatingEdge } from './FloatingEdge';
import { autoLayout, CH, CW, suggestName } from './layout';
import { addIndicators, addPath, deleteElements, reversePath, uniqueConstructName } from './ops';
import { editorCommand } from './commands';

const nodeTypes = { construct: ConstructNode, term: TermNode, indicator: IndicatorNode, note: NoteNode };
const edgeTypes = { floating: FloatingEdge };
const viewports = new Map<string, Viewport>();
const EMPTY = new Set<string>();

interface Props {
  content: ModelContent;
  display: DisplayOptions;
  overlay: OverlayCtx | null;
  editable: boolean;
  modelId?: string;
  viewKey: string;
}

/** Helpers that act on the model being edited (always reading the latest store state). */
export function modelActions(modelId: string) {
  const get = () => findModel(useApp.getState().projects, modelId)?.model;
  const edit = (fn: (m: ModelItem) => ModelItem) => useApp.getState().updateModel(modelId, fn, { history: true });
  const layout = (fn: (m: ModelItem) => ModelItem) => {
    useApp.getState().pushHistory(modelId);
    useApp.getState().updateLayout(modelId, fn);
  };
  return {
    get,
    edit,
    layout,
    renameConstruct(id: string) {
      const c = get()?.constructs.find((x) => x.id === id);
      if (!c) return;
      prompt('Rename construct', 'Construct name', c.name, (name) => {
        const m = get();
        if (!m) return;
        if (m.constructs.some((x) => x.id !== id && x.name === name)) {
          useApp.getState().showToast(`A construct named “${name}” already exists`);
          return;
        }
        edit((x) => ({ ...x, constructs: x.constructs.map((k) => (k.id === id ? { ...k, name } : k)) }));
      });
    },
    invert(id: string) {
      edit((m) => ({ ...m, constructs: m.constructs.map((c) => (c.id === id ? { ...c, mode: c.mode === 'A' ? 'B' : 'A' } : c)) }));
    },
    side(id: string, side: IndicatorSide) {
      layout((m) => ({ ...m, constructs: m.constructs.map((c) => (c.id === id ? { ...c, side } : c)) }));
    },
    remove(ids: Iterable<string>) {
      const set = new Set(ids);
      if (!set.size) return;
      edit((m) => deleteElements(m, set));
      useApp.getState().setSelection([]);
    },
  };
}

export function ModelCanvas({ content, display, overlay, editable, modelId, viewKey }: Props) {
  const tool = useApp((s) => s.tool);
  const storeSel = useApp((s) => s.selection);
  const rf = useReactFlow<FlowNode, FlowEdge>();
  const wrapRef = useRef<HTMLDivElement>(null);
  const [dropHint, setDropHint] = useState<string | null>(null);
  const actions = useMemo(() => (modelId ? modelActions(modelId) : null), [modelId]);
  const selSet = useMemo(() => (editable ? new Set(storeSel) : EMPTY), [editable, storeSel]);

  const onNoteCommit = useCallback(
    (id: string, text: string) => actions?.edit((m) => ({ ...m, notes: m.notes.map((n) => (n.id === id ? { ...n, text } : n)) })),
    [actions],
  );
  const built = useMemo(() => buildGraph(content, display, overlay, selSet, editable, onNoteCommit), [content, display, overlay, selSet, editable, onNoteCommit]);
  const [nodes, setNodes] = useState<FlowNode[]>(built.nodes);
  // keep measured sizes: React Flow hides nodes whose size is unknown until it measures them again
  useEffect(
    () =>
      setNodes((prev) => {
        const old = new Map(prev.map((n) => [n.id, n]));
        return built.nodes.map((n) => {
          const p = old.get(n.id);
          return p?.measured ? ({ ...n, measured: p.measured } as FlowNode) : n;
        });
      }),
    [built.nodes],
  );

  // ---------- selection: the store is the source of truth
  const applySelect = (changes: { type: string; id?: string; selected?: boolean }[]) => {
    const sel = changes.filter((c) => c.type === 'select');
    if (!sel.length || !editable) return;
    const next = new Set(useApp.getState().selection);
    for (const c of sel) {
      if (c.selected) next.add(c.id!);
      else next.delete(c.id!);
    }
    useApp.getState().setSelection([...next]);
  };
  const onNodesChange = (changes: NodeChange<FlowNode>[]) => {
    setNodes((ns) => applyNodeChanges(changes.filter((c) => c.type !== 'remove'), ns));
    applySelect(changes);
  };
  const onEdgesChange = (changes: EdgeChange<FlowEdge>[]) => applySelect(changes);

  // ---------- dragging
  const onNodeDragStart = () => modelId && useApp.getState().pushHistory(modelId);
  const commitPositions = () => {
    if (!modelId) return;
    const pos = new Map(rf.getNodes().map((n) => [n.id, n.position]));
    useApp.getState().updateLayout(modelId, (m) => ({
      ...m,
      constructs: m.constructs.map((c) => {
        const p = pos.get(c.id);
        return p && (p.x !== c.x || p.y !== c.y) ? { ...c, x: Math.round(p.x), y: Math.round(p.y) } : c;
      }),
      notes: m.notes.map((n) => {
        const p = pos.get(n.id);
        return p && (p.x !== n.x || p.y !== n.y) ? { ...n, x: Math.round(p.x), y: Math.round(p.y) } : n;
      }),
    }));
  };

  // ---------- creating elements
  const isConstruct = (id: string | null) => !!id && content.constructs.some((c) => c.id === id);
  const createConstructAt = (x: number, y: number, indicators: string[] = []) => {
    if (!actions) return;
    const m = actions.get();
    if (!m) return;
    const names = m.constructs.map((c) => c.name);
    const name = indicators.length ? suggestName(indicators, names) : uniqueConstructName('Construct', names);
    const c = newConstruct(name, Math.round(x - CW / 2), Math.round(y - CH / 2), indicators);
    actions.edit((mm) => ({ ...mm, constructs: [...mm.constructs, c] }));
    useApp.getState().setSelection([c.id]);
  };
  const createNoteAt = (x: number, y: number) => {
    const id = uid('n');
    actions?.edit((m) => ({ ...m, notes: [...m.notes, { id, x: Math.round(x), y: Math.round(y), text: '' }] }));
    useApp.getState().setSelection([id]);
  };

  const onPaneClick = (e: React.MouseEvent) => {
    if (!editable) return;
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    if (tool === 'construct') createConstructAt(p.x, p.y);
    else if (tool === 'note') createNoteAt(p.x, p.y);
  };

  const onConnect = (c: Connection) => {
    if (!actions || !isConstruct(c.source) || !isConstruct(c.target)) return;
    const m = actions.get();
    if (!m) return;
    const target = m.constructs.find((x) => x.id === c.target);
    if (target && isTermUI(target)) {
      useApp.getState().showToast('Interaction and quadratic terms cannot have incoming paths.');
      return;
    }
    const r = addPath(m, c.source, c.target);
    if (r.error) useApp.getState().showToast(r.error);
    else if (r.model) {
      const next = r.model;
      actions.edit(() => next);
    }
  };

  // ---------- drag and drop of indicators from the sidebar
  const onDragOver = (e: DragEvent) => {
    if (!editable || !e.dataTransfer.types.includes(INDICATOR_MIME)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    const hit = constructAt(p.x, p.y);
    setDropHint(hit ? `Add to ${hit.name}` : 'Create a new construct');
  };
  // indicators attach to standard constructs only (terms and HOCs get theirs from other constructs)
  const constructAt = (x: number, y: number) =>
    content.constructs.find((c) => {
      if ((c.kind ?? 'standard') !== 'standard') return false;
      const dx = (x - (c.x + CW / 2)) / (CW / 2 + 10);
      const dy = (y - (c.y + CH / 2)) / (CH / 2 + 10);
      return dx * dx + dy * dy <= 1;
    });
  const onDrop = (e: DragEvent) => {
    setDropHint(null);
    if (!editable || !actions) return;
    const raw = e.dataTransfer.getData(INDICATOR_MIME);
    if (!raw) return;
    e.preventDefault();
    const names: string[] = JSON.parse(raw);
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    const hit = constructAt(p.x, p.y);
    const m = actions.get();
    if (!m) return;
    if (hit) {
      const r = addIndicators(m, hit.id, names);
      if (!r.added.length) {
        useApp.getState().showToast(`${hit.name} already contains ${names.length > 1 ? 'these indicators' : names[0]}`);
        return;
      }
      actions.edit(() => r.model);
      useApp.getState().setSelection([hit.id]);
    } else createConstructAt(p.x, p.y, names);
    const elsewhere = names.filter((n) => m.constructs.some((c) => c.id !== hit?.id && c.indicators.includes(n)));
    if (elsewhere.length) useApp.getState().showToast(`Also used in another construct: ${elsewhere.join(', ')}`);
  };

  // ---------- context menus
  const constructMenu = (id: string): MenuEntry[] => {
    const c = content.constructs.find((x) => x.id === id);
    if (!c || !actions) return [];
    const props: MenuEntry = { label: 'Properties…', icon: <Pencil />, onClick: () => modelId && useApp.getState().openDialog({ kind: 'construct', modelId, constructId: id }) };
    const del: MenuEntry = { label: 'Delete', icon: <Trash2 />, shortcut: 'Del', onClick: () => actions.remove(storeSel.includes(id) ? storeSel : [id]) };
    if (isTermUI(c)) return [{ title: c.name }, props, { label: 'Rename…', shortcut: 'F2', onClick: () => actions.renameConstruct(id) }, { sep: true }, del];
    // standard constructs selected together with this one become the lower-order constructs
    const locIds = [...new Set([id, ...storeSel])].filter((x) => content.constructs.some((k) => k.id === x && (k.kind ?? 'standard') === 'standard'));
    const hocEntry: MenuEntry =
      c.kind === 'hoc'
        ? { label: 'Higher-order construct settings…', icon: <Layers />, onClick: () => modelId && useApp.getState().openDialog({ kind: 'construct', modelId, constructId: id }) }
        : {
            label: locIds.length > 1 ? `Create higher-order construct (${locIds.length} lower-order)` : 'Create higher-order construct…',
            icon: <Layers />,
            onClick: () => modelId && useApp.getState().openDialog({ kind: 'hoc', modelId, locIds }),
          };
    if (c.kind === 'hoc')
      return [
        { title: c.name },
        props,
        { label: 'Rename…', shortcut: 'F2', onClick: () => actions.renameConstruct(id) },
        {
          label: c.mode === 'A' ? 'Invert measurement model (to formative)' : 'Invert measurement model (to reflective)',
          icon: <FlipHorizontal />,
          onClick: () => actions.invert(id),
        },
        { sep: true },
        hocEntry,
        { sep: true },
        del,
      ];
    return [
      { title: c.name },
      props,
      { label: 'Rename…', shortcut: 'F2', onClick: () => actions.renameConstruct(id) },
      {
        label: c.mode === 'A' ? 'Invert measurement model (to formative)' : 'Invert measurement model (to reflective)',
        icon: <FlipHorizontal />,
        onClick: () => actions.invert(id),
      },
      { sep: true },
      { label: 'Indicators left', icon: <ArrowBigLeft />, checked: c.side === 'left', onClick: () => actions.side(id, 'left') },
      { label: 'Indicators right', icon: <ArrowBigRight />, checked: c.side === 'right', onClick: () => actions.side(id, 'right') },
      { label: 'Indicators top', icon: <ArrowBigUp />, checked: c.side === 'top', onClick: () => actions.side(id, 'top') },
      { label: 'Indicators bottom', icon: <ArrowBigDown />, checked: c.side === 'bottom', onClick: () => actions.side(id, 'bottom') },
      { sep: true },
      hocEntry,
      { sep: true },
      del,
    ];
  };
  const onNodeContextMenu = (e: React.MouseEvent, n: FlowNode) => {
    if (!editable || !actions) return;
    if (!storeSel.includes(n.id)) useApp.getState().setSelection([n.id]);
    if (n.type === 'construct' || n.type === 'term') openContextMenu(e, constructMenu(n.id));
    else if (n.type === 'indicator')
      openContextMenu(e, [
        { title: n.data.name },
        { label: 'Remove from construct', icon: <X />, shortcut: 'Del', onClick: () => actions.remove([n.id]) },
        { sep: true },
        ...constructMenu(n.data.constructId).slice(1),
      ]);
    else openContextMenu(e, [{ label: 'Delete comment', icon: <Trash2 />, onClick: () => actions.remove([n.id]) }]);
  };
  const onEdgeContextMenu = (e: React.MouseEvent, edge: FlowEdge) => {
    if (!editable || !actions || edge.data?.kind !== 'path') return;
    useApp.getState().setSelection([edge.id]);
    openContextMenu(e, [
      {
        label: 'Add moderating effect…',
        icon: <Merge />,
        onClick: () => modelId && useApp.getState().openDialog({ kind: 'effect', modelId, effect: 'interaction', predictorId: edge.source, targetId: edge.target }),
      },
      {
        label: 'Add quadratic effect…',
        icon: <SquareFunction />,
        onClick: () => modelId && useApp.getState().openDialog({ kind: 'effect', modelId, effect: 'quadratic', predictorId: edge.source, targetId: edge.target }),
      },
      {
        label: 'Reverse direction',
        icon: <Repeat />,
        onClick: () => {
          const m = actions.get();
          if (!m) return;
          const r = reversePath(m, edge.id);
          if (r.error) useApp.getState().showToast(r.error);
          else if (r.model) {
            const next = r.model;
            actions.edit(() => next);
          }
        },
      },
      { sep: true },
      { label: 'Delete path', icon: <Trash2 />, shortcut: 'Del', onClick: () => actions.remove([edge.id]) },
    ]);
  };
  const onPaneContextMenu = (e: React.MouseEvent | MouseEvent) => {
    if (!editable || !actions || !modelId) return;
    const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    const clip = useApp.getState().clipboard;
    openContextMenu(e, [
      { label: 'Add construct here', icon: <CirclePlus />, onClick: () => createConstructAt(p.x, p.y) },
      { label: 'Add comment here', icon: <StickyNote />, onClick: () => createNoteAt(p.x, p.y) },
      { sep: true },
      { label: 'Paste', icon: <ClipboardPaste />, shortcut: 'Ctrl+V', disabled: !clip, onClick: () => editorCommand('paste') },
      {
        label: 'Select all',
        shortcut: 'Ctrl+A',
        onClick: () => useApp.getState().setSelection([...content.constructs.map((c) => c.id), ...content.notes.map((n) => n.id)]),
      },
      { label: 'Auto-layout', icon: <LayoutGrid />, onClick: () => actions.layout((m) => ({ ...m, ...autoLayout(m) })) },
    ]);
  };

  const onNodeDoubleClick = (_: React.MouseEvent, n: FlowNode) => {
    if (!editable || !modelId) return;
    if (n.type === 'construct' || n.type === 'term') useApp.getState().openDialog({ kind: 'construct', modelId, constructId: n.id });
    else if (n.type === 'indicator') useApp.getState().openDialog({ kind: 'construct', modelId, constructId: n.data.constructId });
  };

  // ---------- viewport memory per model / report
  // fit once on open, but never zoom onto the first element of an empty model
  const [initial] = useState(() => {
    const saved = viewports.get(viewKey);
    return { viewport: saved ?? { x: 0, y: 0, zoom: 1 }, fit: !saved && (content.constructs.length > 0 || content.notes.length > 0) };
  });
  const onMoveEnd: OnMove = (_, vp) => viewports.set(viewKey, vp);

  const cls = `flow-wrap ${editable && tool === 'connect' ? 'flow-connect' : 'flow-select'} ${editable ? `tool-${tool}` : 'readonly'}`;
  return (
    <div className={cls} ref={wrapRef} onDragOver={onDragOver} onDragLeave={() => setDropHint(null)} onDrop={onDrop}>
      {dropHint && <div className="drop-hint">{dropHint}</div>}
      <ReactFlow<FlowNode, FlowEdge>
        nodes={nodes}
        edges={built.edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeDragStart={onNodeDragStart}
        onNodeDragStop={commitPositions}
        onSelectionDragStart={onNodeDragStart}
        onSelectionDragStop={commitPositions}
        onConnect={onConnect}
        isValidConnection={(c) => c.source !== c.target && isConstruct(c.source) && isConstruct(c.target)}
        onPaneClick={onPaneClick}
        onNodeDoubleClick={onNodeDoubleClick}
        onNodeContextMenu={onNodeContextMenu}
        onEdgeContextMenu={onEdgeContextMenu}
        onPaneContextMenu={onPaneContextMenu}
        onMoveEnd={onMoveEnd}
        connectionMode={ConnectionMode.Loose}
        connectionRadius={36}
        nodesDraggable={editable && tool === 'select'}
        nodesConnectable={editable && tool === 'connect'}
        elementsSelectable={editable}
        selectNodesOnDrag={false}
        panOnDrag={editable && tool === 'select' ? [1] : true}
        selectionOnDrag={editable && tool === 'select'}
        deleteKeyCode={null}
        snapToGrid
        snapGrid={[10, 10]}
        minZoom={0.15}
        maxZoom={3}
        defaultViewport={initial.viewport}
        fitView={initial.fit}
        fitViewOptions={{ padding: 0.15, maxZoom: 1.25 }}
        proOptions={{ hideAttribution: false }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1} />
        <MiniMap pannable zoomable nodeStrokeWidth={2} nodeColor={(n) => (n.type === 'construct' ? 'var(--construct-stroke)' : n.type === 'term' ? 'var(--term-stroke)' : n.type === 'note' ? 'var(--note-stroke)' : 'var(--indicator-stroke)')} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
}

