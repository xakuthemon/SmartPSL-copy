import { useEffect, useRef, useState } from 'react';
import {
  CircleHelp,
  ClipboardPaste,
  Copy,
  Download,
  FileUp,
  FolderPlus,
  Keyboard,
  Network,
  PanelRight,
  Pencil,
  Play,
  Redo2,
  Trash2,
  Undo2,
  Upload,
  X,
} from 'lucide-react';
import { Logo } from '../brand/Logo';
import { activeTab, findModel, useApp } from '../state/store';
import { useTheme } from '../util/theme';
import { MenuItems, type MenuEntry } from './ContextMenu';
import {
  currentModelId,
  ensureProject,
  exportProject,
  exportReportAs,
  importDataFiles,
  importProject,
  newModel,
  newProject,
  openCalculation,
  renameItem,
} from './actions';
import { editorCommand } from '../views/model/commands';
import type { ProcedureId } from '@latentis/engine';
import { MODEL_TYPE_LABEL, modelTypeOf, type ModelType } from '../state/types';

interface CalcEntry {
  label: string;
  proc?: ProcedureId;
  phase?: number;
}

/** Procedures of a PLS-SEM model, grouped as in sections 3–13 of the specification. */
const PLS_GROUPS: { title: string; items: CalcEntry[] }[] = [
  { title: 'PLS-SEM', items: [{ label: 'PLS-SEM algorithm', proc: 'pls' }, { label: 'Bootstrapping', proc: 'bootstrap' }] },
  {
    title: 'Consistent PLS-SEM',
    items: [
      { label: 'Consistent PLS-SEM algorithm (PLSc)', proc: 'plsc' },
      { label: 'Consistent bootstrapping', proc: 'cbootstrap' },
      { label: 'Consistent bootstrap multigroup analysis', proc: 'cmga' },
      { label: 'Consistent permutation multigroup analysis', proc: 'cpermutation' },
    ],
  },
  {
    title: 'Prediction',
    items: [
      { label: 'PLSpredict', proc: 'predict' },
      { label: 'Cross-validated predictive ability test (CVPAT)', proc: 'cvpat' },
      { label: 'Model comparison', proc: 'modelComparison' },
    ],
  },
  { title: 'Endogeneity', items: [{ label: 'Gaussian copula approach', proc: 'copula' }] },
  {
    title: 'Validity',
    items: [
      { label: 'Confirmatory tetrad analysis (CTA-PLS)', proc: 'cta' },
      { label: 'Confirmatory composite analysis (checklist)' },
    ],
  },
  {
    title: 'Groups and heterogeneity',
    items: [
      { label: 'Bootstrap multigroup analysis (MGA)', proc: 'mga' },
      { label: 'Permutation multigroup analysis', proc: 'permutation' },
      { label: 'Measurement invariance of composites (MICOM)', proc: 'permutation' },
      { label: 'Finite mixture segmentation (FIMIX-PLS)', proc: 'fimix' },
      { label: 'Prediction-oriented segmentation (PLS-POS)', proc: 'pos' },
    ],
  },
  { title: 'Importance-performance', items: [{ label: 'Importance-performance map analysis (IPMA)', proc: 'ipma' }] },
  { title: 'Necessary conditions', items: [{ label: 'Necessary condition analysis (NCA)', proc: 'nca' }] },
  {
    title: 'Other methods',
    items: [
      { label: 'Generalized structured component analysis (GSCA)', proc: 'gsca' },
      { label: 'GSCA bootstrapping', proc: 'gscaBoot' },
      { label: 'Principal component analysis (PCA)', proc: 'pca' },
    ],
  },
  { title: 'Sample size', items: [{ label: 'Minimum sample size (inverse square root)', proc: 'sampleSize' }] },
];

const PCA_GROUP = { title: 'Other methods', items: [{ label: 'Principal component analysis (PCA)', proc: 'pca' as ProcedureId }] };

/** Procedures offered for each model type. */
export const CALC_GROUPS: Record<ModelType, { title: string; items: CalcEntry[] }[]> = {
  pls: PLS_GROUPS,
  regression: [
    {
      title: 'Regression',
      items: [
        { label: 'Regression (OLS)', proc: 'regression' },
        { label: 'Regression bootstrapping', proc: 'regressionBoot' },
        { label: 'Logistic regression', proc: 'logistic' },
        { label: 'Logistic regression bootstrapping', proc: 'logisticBoot' },
      ],
    },
    PCA_GROUP,
  ],
  process: [{ title: 'PROCESS', items: [{ label: 'PROCESS (path analysis, mediation, moderation)', proc: 'process' }] }, PCA_GROUP],
  cbsem: [
    {
      title: 'CB-SEM',
      items: [
        { label: 'CB-SEM algorithm (SEM / CFA)', proc: 'cbsem' },
        { label: 'CB-SEM bootstrapping', proc: 'cbsemBoot' },
      ],
    },
    { title: 'Groups', items: [{ label: 'Multigroup CB-SEM and measurement invariance', proc: 'cbsemInvariance' }] },
    { title: 'Model comparison', items: [{ label: 'Chi-square difference test', proc: 'cbsemCompare' }] },
    PCA_GROUP,
  ],
};

export function calcMenuEntries(modelId: string | null): MenuEntry[] {
  const out: MenuEntry[] = [];
  const model = modelId ? findModel(useApp.getState().projects, modelId)?.model : undefined;
  const type = modelTypeOf(model);
  out.push({ title: `${MODEL_TYPE_LABEL[type]} model${model ? ` · ${model.name}` : ''}` });
  CALC_GROUPS[type].forEach((g) => {
    out.push({ sep: true });
    out.push({ title: g.title });
    g.items.forEach((it) =>
      out.push({
        label: it.label,
        icon: it.proc ? <Play /> : undefined,
        disabled: !it.proc || !modelId,
        note: it.proc ? undefined : it.phase ? `phase ${it.phase}` : 'planned',
        hint: it.proc ? undefined : 'Not available in this version',
        onClick: it.proc ? () => openCalculation(it.proc!, modelId) : undefined,
      }),
    );
  });
  return out;
}

const MENUS = ['File', 'Edit', 'View', 'Calculate', 'Help'] as const;
type MenuId = (typeof MENUS)[number];

export function MenuBar() {
  const [open, setOpen] = useState<MenuId | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const s = useApp();
  const theme = useTheme();
  const tab = activeTab(s);
  const modelTab = tab?.kind === 'model' ? tab.refId : null;
  const reportTab = tab?.kind === 'report' ? tab.refId : null;
  const project = s.projects.find((p) => p.id === s.activeProjectId);
  const hist = modelTab ? s.history[modelTab] : undefined;
  const hasSel = !!modelTab && s.selection.length > 0;

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(null);
    };
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(null);
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const items = (m: MenuId): MenuEntry[] => {
    switch (m) {
      case 'File':
        return [
          { label: 'New project…', icon: <FolderPlus />, onClick: newProject },
          { label: 'New model…', icon: <Network />, onClick: () => newModel(ensureProject()) },
          { sep: true },
          { label: 'Import data file…', icon: <FileUp />, hint: 'CSV, TXT or XLSX', onClick: () => void importDataFiles() },
          { label: 'Import project…', icon: <Upload />, onClick: () => void importProject() },
          { label: 'Export project…', icon: <Download />, disabled: !project, onClick: () => project && exportProject(project.id) },
          { sep: true },
          { label: 'Export report to Excel', disabled: !reportTab, onClick: () => reportTab && void exportReportAs(reportTab, 'xlsx') },
          { label: 'Export report to HTML', disabled: !reportTab, onClick: () => reportTab && void exportReportAs(reportTab, 'html') },
          { sep: true },
          { label: 'Close tab', icon: <X />, disabled: !tab, onClick: () => tab && s.closeTab(tab.id) },
          { label: 'Close all tabs', disabled: !s.tabs.length, onClick: () => [...s.tabs].forEach((t) => useApp.getState().closeTab(t.id)) },
        ];
      case 'Edit':
        return [
          { label: 'Undo', icon: <Undo2 />, shortcut: 'Ctrl+Z', disabled: !hist?.past.length, onClick: () => modelTab && s.undo(modelTab) },
          { label: 'Redo', icon: <Redo2 />, shortcut: 'Ctrl+Y', disabled: !hist?.future.length, onClick: () => modelTab && s.redo(modelTab) },
          { sep: true },
          { label: 'Copy', icon: <Copy />, shortcut: 'Ctrl+C', disabled: !hasSel, onClick: () => editorCommand('copy') },
          { label: 'Paste', icon: <ClipboardPaste />, shortcut: 'Ctrl+V', disabled: !modelTab || !s.clipboard, onClick: () => editorCommand('paste') },
          { label: 'Delete', icon: <Trash2 />, shortcut: 'Del', disabled: !hasSel, onClick: () => editorCommand('delete') },
          { label: 'Select all', shortcut: 'Ctrl+A', disabled: !modelTab, onClick: () => editorCommand('selectAll') },
          { sep: true },
          {
            label: 'Rename…',
            icon: <Pencil />,
            shortcut: 'F2',
            disabled: !tab,
            onClick: () => {
              if (!tab) return;
              if (tab.kind === 'model' && s.selection.length === 1 && findModel(s.projects, tab.refId)?.model.constructs.some((c) => c.id === s.selection[0]))
                editorCommand('rename');
              else renameItem(tab.kind, tab.refId);
            },
          },
        ];
      case 'View':
        return [
          { label: 'Properties panel', icon: <PanelRight />, checked: s.propsOpen, onClick: s.toggleProps },
          { sep: true },
          { label: 'Zoom in', shortcut: 'Ctrl++', disabled: !modelTab, onClick: () => editorCommand('zoomIn') },
          { label: 'Zoom out', shortcut: 'Ctrl+-', disabled: !modelTab, onClick: () => editorCommand('zoomOut') },
          { label: 'Fit to screen', shortcut: 'Ctrl+0', disabled: !modelTab, onClick: () => editorCommand('fit') },
          { sep: true },
          { title: 'Theme' },
          { label: 'System', checked: theme.theme === 'system', onClick: () => theme.setTheme('system') },
          { label: 'Light', checked: theme.theme === 'light', onClick: () => theme.setTheme('light') },
          { label: 'Dark', checked: theme.theme === 'dark', onClick: () => theme.setTheme('dark') },
        ];
      case 'Calculate':
        return calcMenuEntries(currentModelId());
      case 'Help':
        return [
          { label: 'Keyboard shortcuts', icon: <Keyboard />, onClick: () => s.openDialog({ kind: 'shortcuts' }) },
          { label: 'About Latentis', icon: <CircleHelp />, onClick: () => s.openDialog({ kind: 'about' }) },
        ];
    }
  };

  return (
    <div className="menubar" ref={ref}>
      <div className="brand">
        <Logo />
        <span>Latentis</span>
      </div>
      {MENUS.map((m) => (
        <div className="menu-root" key={m}>
          <button
            type="button"
            className={`menu-button ${open === m ? 'open' : ''}`}
            onMouseDown={(e) => {
              e.preventDefault();
              setOpen(open === m ? null : m);
            }}
            onMouseEnter={() => open && setOpen(m)}
          >
            {m}
          </button>
          {open === m && (
            <div className="menu-pop" role="menu">
              <MenuItems items={items(m)} onDone={() => setOpen(null)} />
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
