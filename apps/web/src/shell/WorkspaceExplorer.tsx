import { useState, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileSpreadsheet,
  FileText,
  FileUp,
  Folder,
  FolderOpen,
  FolderPlus,
  Network,
  Pencil,
  Play,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import { activeTab, useApp } from '../state/store';
import { MODEL_TYPE_LABEL, modelTypeOf, type Project, type ReportItem } from '../state/types';
import { openContextMenu, type MenuEntry } from './ContextMenu';
import {
  deleteItem,
  duplicateItem,
  exportProject,
  exportReportAs,
  importDataFiles,
  importProject,
  newModel,
  newProject,
  openCalculation,
  openItem,
  renameItem,
  type ItemKind,
} from './actions';
import { parsedDataset } from '../data/datasets';

interface Sel {
  kind: ItemKind;
  id: string;
}

export function WorkspaceExplorer() {
  const projects = useApp((s) => s.projects);
  const reports = useApp((s) => s.reports);
  const activeProjectId = useApp((s) => s.activeProjectId);
  const openRef = useApp((s) => activeTab(s)?.refId ?? null);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [sel, setSel] = useState<Sel | null>(null);

  const toggle = (id: string) =>
    setCollapsed((c) => {
      const n = new Set(c);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const select = (kind: ItemKind, id: string, projectId: string) => {
    setSel({ kind, id });
    useApp.getState().setActiveProject(projectId);
  };

  const menuFor = (kind: ItemKind, id: string, projectId: string): MenuEntry[] => {
    const common: MenuEntry[] = [
      { label: 'Rename…', icon: <Pencil />, shortcut: 'F2', onClick: () => renameItem(kind, id) },
      { label: 'Duplicate', icon: <Copy />, onClick: () => duplicateItem(kind, id) },
      { label: 'Delete…', icon: <Trash2 />, shortcut: 'Del', onClick: () => deleteItem(kind, id) },
    ];
    if (kind === 'project')
      return [
        { label: 'New model…', icon: <Network />, onClick: () => newModel(projectId) },
        { label: 'Import data file…', icon: <FileUp />, onClick: () => void importDataFiles(projectId) },
        { sep: true },
        { label: 'Export project…', icon: <Download />, onClick: () => exportProject(id) },
        { sep: true },
        ...common,
      ];
    if (kind === 'model')
      return [
        { label: 'Open', onClick: () => openItem('model', id) },
        { sep: true },
        { label: 'Calculate: PLS-SEM algorithm', icon: <Play />, onClick: () => openCalculation('pls', id) },
        { label: 'Calculate: Bootstrapping', icon: <Play />, onClick: () => openCalculation('bootstrap', id) },
        { label: 'Calculate: Consistent PLS-SEM algorithm', icon: <Play />, onClick: () => openCalculation('plsc', id) },
        { label: 'Calculate: Consistent bootstrapping', icon: <Play />, onClick: () => openCalculation('cbootstrap', id) },
        { sep: true },
        ...common,
      ];
    if (kind === 'data')
      return [
        { label: 'Open', onClick: () => openItem('data', id) },
        { label: 'New model with this dataset…', icon: <Network />, onClick: () => newModel(projectId, id) },
        { sep: true },
        ...common,
      ];
    return [
      { label: 'Open', onClick: () => openItem('report', id) },
      { label: 'Export to Excel', icon: <Download />, onClick: () => void exportReportAs(id, 'xlsx') },
      { label: 'Export to HTML', icon: <Download />, onClick: () => void exportReportAs(id, 'html') },
      { sep: true },
      ...common,
    ];
  };

  const onKey = (e: KeyboardEvent) => {
    if (!sel) return;
    if (e.key === 'F2') {
      e.preventDefault();
      renameItem(sel.kind, sel.id);
    } else if (e.key === 'Delete') {
      e.preventDefault();
      deleteItem(sel.kind, sel.id);
    } else if (e.key === 'Enter' && sel.kind !== 'project') openItem(sel.kind, sel.id);
  };

  const row = (opts: {
    kind: ItemKind;
    id: string;
    projectId: string;
    depth: number;
    icon: ReactNode;
    label: string;
    extra?: string;
    expandable?: boolean;
    expanded?: boolean;
    bold?: boolean;
  }) => {
    const isSel = sel?.id === opts.id;
    const isOpen = openRef === opts.id;
    return (
      <div
        key={opts.id}
        className={`tree-item ${isSel ? 'selected' : ''}`}
        style={{ paddingLeft: 6 + opts.depth * 14, fontWeight: opts.bold ? 600 : undefined }}
        title={opts.label}
        onClick={() => select(opts.kind, opts.id, opts.projectId)}
        onDoubleClick={() => (opts.kind === 'project' ? toggle(opts.id) : openItem(opts.kind, opts.id))}
        onContextMenu={(e: MouseEvent) => {
          select(opts.kind, opts.id, opts.projectId);
          openContextMenu(e, menuFor(opts.kind, opts.id, opts.projectId));
        }}
      >
        {opts.expandable ? (
          <span
            className="chev"
            onClick={(e) => {
              e.stopPropagation();
              toggle(opts.id);
            }}
          >
            {opts.expanded ? <ChevronDown className="chev" /> : <ChevronRight className="chev" />}
          </span>
        ) : (
          <span style={{ width: 14, flex: 'none' }} />
        )}
        {opts.icon}
        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', textDecoration: isOpen ? 'underline' : undefined, textUnderlineOffset: 3 }}>
          {opts.label}
        </span>
        {opts.extra && <span className="count">{opts.extra}</span>}
      </div>
    );
  };

  const projectRows = (p: Project) => {
    const open = !collapsed.has(p.id);
    const out: ReactNode[] = [
      row({ kind: 'project', id: p.id, projectId: p.id, depth: 0, icon: open ? <FolderOpen /> : <Folder />, label: p.name, expandable: true, expanded: open, bold: p.id === activeProjectId }),
    ];
    if (!open) return out;
    const reportsOf = (modelId: string) => p.reportIds.map((r) => reports[r]).filter((r): r is ReportItem => !!r && r.modelId === modelId);
    for (const m of p.models) {
      const reps = reportsOf(m.id);
      const mOpen = !collapsed.has(m.id);
      out.push(row({ kind: 'model', id: m.id, projectId: p.id, depth: 1, icon: <Network />, label: m.name, extra: MODEL_TYPE_LABEL[modelTypeOf(m)], expandable: reps.length > 0, expanded: mOpen }));
      if (mOpen) reps.forEach((r) => out.push(row({ kind: 'report', id: r.id, projectId: p.id, depth: 2, icon: <FileText />, label: r.name })));
    }
    for (const d of p.datasets) {
      let extra = '';
      try {
        const pd = parsedDataset(d);
        extra = `${pd.n}×${pd.names.length}`;
      } catch {
        extra = 'error';
      }
      out.push(row({ kind: 'data', id: d.id, projectId: p.id, depth: 1, icon: <FileSpreadsheet />, label: d.name, extra }));
    }
    const modelIds = new Set(p.models.map((m) => m.id));
    p.reportIds
      .map((r) => reports[r])
      .filter((r): r is ReportItem => !!r && !modelIds.has(r.modelId))
      .forEach((r) => out.push(row({ kind: 'report', id: r.id, projectId: p.id, depth: 1, icon: <FileText />, label: r.name })));
    if (!p.models.length && !p.datasets.length)
      out.push(
        <div key={`${p.id}-empty`} className="tree-empty">
          Empty — import data or create a model
        </div>,
      );
    return out;
  };

  return (
    <div className="panel">
      <div className="panel-head">
        <span>Workspace</span>
        <span className="spacer" />
        <button type="button" className="tb-btn" title="New project" onClick={newProject}>
          <FolderPlus />
        </button>
        <button type="button" className="tb-btn" title="New model" onClick={() => newModel()}>
          <Plus />
        </button>
        <button type="button" className="tb-btn" title="Import data file (CSV, TXT, XLSX)" onClick={() => void importDataFiles()}>
          <FileUp />
        </button>
        <button type="button" className="tb-btn" title="Import project (.json)" onClick={() => void importProject()}>
          <Upload />
        </button>
        <button
          type="button"
          className="tb-btn"
          title="Export active project (.json)"
          disabled={!activeProjectId}
          onClick={() => activeProjectId && exportProject(activeProjectId)}
        >
          <Download />
        </button>
      </div>
      <div className="panel-body" tabIndex={0} onKeyDown={onKey} aria-label="Workspace">
        {projects.length === 0 && <div className="tree-empty" style={{ paddingLeft: 12 }}>No projects. Create one with the folder button.</div>}
        {projects.map(projectRows)}
      </div>
    </div>
  );
}
