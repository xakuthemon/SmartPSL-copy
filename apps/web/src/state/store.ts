import { create } from 'zustand';
import {
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_CTA_SETTINGS,
  DEFAULT_FIMIX_SETTINGS,
  DEFAULT_NCA_SETTINGS,
  DEFAULT_PERMUTATION_SETTINGS,
  DEFAULT_POS_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  DEFAULT_PREDICT_SETTINGS,
  DEFAULT_SAMPLE_SIZE_SETTINGS,
  type ImportSettings,
  type ProcedureId,
  DEFAULT_REGRESSION_SETTINGS,
  DEFAULT_LOGISTIC_SETTINGS,
  DEFAULT_PROCESS_SETTINGS,
  DEFAULT_GSCA_SETTINGS,
  DEFAULT_PCA_SETTINGS,
  DEFAULT_CBSEM_SETTINGS,
} from '@latentis/engine';
import { hasDiagramResults } from '../calc/procedures';
import { uid } from '../util/id';
import type { CalcSettings, DatasetItem, DisplayOptions, ModelContent, ModelItem, ModelType, Project, ReportItem, Tab, TabKind, UIConstruct } from './types';
import { DEFAULT_DISPLAY } from './types';

export type Tool = 'select' | 'construct' | 'connect' | 'note';

export type DialogState =
  | { kind: 'calc'; procedure: ProcedureId; modelId: string }
  | { kind: 'newModel'; projectId: string; datasetId?: string }
  | { kind: 'effect'; modelId: string; effect: 'interaction' | 'quadratic'; predictorId?: string; targetId?: string }
  | { kind: 'hoc'; modelId: string; locIds: string[] }
  | { kind: 'progress'; title: string; done: number; total: number; phase: string; onCancel: () => void }
  | { kind: 'prompt'; title: string; label: string; value: string; onOk: (v: string) => void }
  | { kind: 'confirm'; title: string; message: string; okLabel?: string; onOk: () => void }
  | { kind: 'construct'; modelId: string; constructId: string }
  | { kind: 'issues'; title: string; issues: { level: string; message: string }[] }
  | { kind: 'error'; title: string; message: string }
  | { kind: 'about' }
  | { kind: 'shortcuts' }
  | { kind: 'group'; datasetId: string };

interface History {
  past: ModelContent[];
  future: ModelContent[];
}

export interface AppState {
  loaded: boolean;
  projects: Project[];
  reports: Record<string, ReportItem>;
  tabs: Tab[];
  activeTabId: string | null;
  activeProjectId: string | null;
  selection: string[];
  tool: Tool;
  display: Record<string, DisplayOptions>;
  history: Record<string, History>;
  clipboard: ModelContent | null;
  dialog: DialogState | null;
  toast: string | null;
  propsOpen: boolean;

  hydrate: (projects: Project[], reports: Record<string, ReportItem>) => void;
  createProject: (name?: string) => string;
  renameProject: (id: string, name: string) => void;
  deleteProject: (id: string) => void;
  duplicateProject: (id: string) => void;
  addProject: (p: Project, reports: ReportItem[]) => void;
  setActiveProject: (id: string) => void;

  addDataset: (projectId: string, d: Omit<DatasetItem, 'id' | 'createdAt' | 'scale' | 'groups'>) => string;
  updateDataset: (id: string, patch: Partial<DatasetItem>) => void;
  deleteDataset: (id: string) => void;
  duplicateDataset: (id: string) => void;

  createModel: (projectId: string, name?: string, datasetId?: string | null, type?: ModelType) => string;
  renameItem: (kind: TabKind, id: string, name: string) => void;
  deleteModel: (id: string) => void;
  duplicateModel: (id: string) => void;
  updateModel: (id: string, fn: (m: ModelItem) => ModelItem, opts?: { history?: boolean }) => void;
  /** Layout-only change (positions, indicator side): keeps the model version, so results stay on the diagram. */
  updateLayout: (id: string, fn: (m: ModelItem) => ModelItem) => void;
  pushHistory: (id: string) => void;
  undo: (id: string) => void;
  redo: (id: string) => void;
  setModelSettings: (id: string, s: Partial<CalcSettings>) => void;

  addReport: (r: ReportItem) => void;
  deleteReport: (id: string) => void;
  duplicateReport: (id: string) => void;

  openTab: (kind: TabKind, refId: string, projectId: string) => void;
  closeTab: (id: string) => void;
  setActiveTab: (id: string) => void;
  setSelection: (ids: string[]) => void;
  setTool: (t: Tool) => void;
  setDisplay: (modelId: string, d: Partial<DisplayOptions>) => void;
  setClipboard: (c: ModelContent | null) => void;
  openDialog: (d: DialogState) => void;
  closeDialog: () => void;
  showToast: (msg: string) => void;
  toggleProps: () => void;
}

const now = () => new Date().toISOString();

export const DEFAULT_CALC: CalcSettings = {
  pls: { ...DEFAULT_PLS_SETTINGS },
  missing: 'mean',
  bootstrap: { ...DEFAULT_BOOTSTRAP_SETTINGS },
  initialWeightsMode: 'all',
  openReport: true,
  ipma: { target: '', scope: 'all' },
  copula: { targets: [] },
  sampleSize: { ...DEFAULT_SAMPLE_SIZE_SETTINGS },
  predict: { ...DEFAULT_PREDICT_SETTINGS, seedMode: 'fixed' },
  cvpat: { compareWith: '', alpha: 0.05 },
  modelComparison: { others: [], target: '' },
  groups: { selected: [] },
  permutation: { ...DEFAULT_PERMUTATION_SETTINGS },
  weighting: { variable: '' },
  nca: { ...DEFAULT_NCA_SETTINGS, target: '', seedMode: 'fixed' },
  cta: { ...DEFAULT_CTA_SETTINGS, seedMode: 'fixed' },
  fimix: { ...DEFAULT_FIMIX_SETTINGS, seedMode: 'fixed' },
  pos: { ...DEFAULT_POS_SETTINGS, seedMode: 'fixed', target: '', variable: '' },
  regression: { ...DEFAULT_REGRESSION_SETTINGS },
  logistic: { ...DEFAULT_LOGISTIC_SETTINGS },
  process: { ...DEFAULT_PROCESS_SETTINGS, seedMode: 'fixed', metric: 'unstandardized', composite: 'mean' },
  gsca: { ...DEFAULT_GSCA_SETTINGS },
  pca: { ...DEFAULT_PCA_SETTINGS },
  cbsem: { ...DEFAULT_CBSEM_SETTINGS },
  invariance: { selected: [], levels: ['configural', 'metric', 'scalar'] },
  cbsemCompare: { other: '' },
};

/** Defaults overlaid with the settings remembered for a model. */
export function mergeCalcSettings(last?: Partial<CalcSettings>): CalcSettings {
  return {
    pls: { ...DEFAULT_CALC.pls, ...last?.pls },
    missing: last?.missing ?? DEFAULT_CALC.missing,
    bootstrap: { ...DEFAULT_CALC.bootstrap, ...last?.bootstrap },
    initialWeightsMode: last?.initialWeightsMode ?? DEFAULT_CALC.initialWeightsMode,
    openReport: last?.openReport ?? DEFAULT_CALC.openReport,
    ipma: { ...DEFAULT_CALC.ipma, ...last?.ipma },
    copula: { ...DEFAULT_CALC.copula, ...last?.copula },
    sampleSize: { ...DEFAULT_CALC.sampleSize, ...last?.sampleSize },
    predict: { ...DEFAULT_CALC.predict, ...last?.predict },
    cvpat: { ...DEFAULT_CALC.cvpat, ...last?.cvpat },
    modelComparison: { ...DEFAULT_CALC.modelComparison, ...last?.modelComparison },
    groups: { ...DEFAULT_CALC.groups, ...last?.groups },
    permutation: { ...DEFAULT_CALC.permutation, ...last?.permutation },
    weighting: { ...DEFAULT_CALC.weighting, ...last?.weighting },
    nca: { ...DEFAULT_CALC.nca, ...last?.nca },
    cta: { ...DEFAULT_CALC.cta, ...last?.cta },
    fimix: { ...DEFAULT_CALC.fimix, ...last?.fimix },
    pos: { ...DEFAULT_CALC.pos, ...last?.pos },
    regression: { ...DEFAULT_CALC.regression, ...last?.regression },
    logistic: { ...DEFAULT_CALC.logistic, ...last?.logistic },
    process: { ...DEFAULT_CALC.process, ...last?.process },
    gsca: { ...DEFAULT_CALC.gsca, ...last?.gsca },
    pca: { ...DEFAULT_CALC.pca, ...last?.pca },
    cbsem: { ...DEFAULT_CALC.cbsem, ...last?.cbsem },
    invariance: { ...DEFAULT_CALC.invariance, ...last?.invariance },
    cbsemCompare: { ...DEFAULT_CALC.cbsemCompare, ...last?.cbsemCompare },
  };
}

export const DEFAULT_IMPORT: ImportSettings = { delimiter: 'auto', decimalSeparator: '.', missingMarker: '', hasHeader: true };

const content = (m: ModelItem): ModelContent => ({ constructs: m.constructs, paths: m.paths, notes: m.notes });

const mapModels = (projects: Project[], id: string, fn: (m: ModelItem) => ModelItem): Project[] =>
  projects.map((p) => (p.models.some((m) => m.id === id) ? { ...p, models: p.models.map((m) => (m.id === id ? fn(m) : m)) } : p));

export function findModel(projects: Project[], id: string): { project: Project; model: ModelItem } | null {
  for (const p of projects) {
    const m = p.models.find((x) => x.id === id);
    if (m) return { project: p, model: m };
  }
  return null;
}

export function findDataset(projects: Project[], id: string | null | undefined): { project: Project; dataset: DatasetItem } | null {
  if (!id) return null;
  for (const p of projects) {
    const d = p.datasets.find((x) => x.id === id);
    if (d) return { project: p, dataset: d };
  }
  return null;
}

function uniqueName(base: string, existing: string[]): string {
  if (!existing.includes(base)) return base;
  let i = 2;
  while (existing.includes(`${base} (${i})`)) i++;
  return `${base} (${i})`;
}

export const useApp = create<AppState>((set, get) => ({
  loaded: false,
  projects: [],
  reports: {},
  tabs: [],
  activeTabId: null,
  activeProjectId: null,
  selection: [],
  tool: 'select',
  display: {},
  history: {},
  clipboard: null,
  dialog: null,
  toast: null,
  propsOpen: true,

  hydrate: (projects, reports) => set({ projects, reports, loaded: true, activeProjectId: projects[0]?.id ?? null }),

  createProject: (name) => {
    const id = uid('prj');
    const p: Project = { id, name: uniqueName(name ?? 'New project', get().projects.map((x) => x.name)), createdAt: now(), datasets: [], models: [], reportIds: [] };
    set((s) => ({ projects: [...s.projects, p], activeProjectId: id }));
    return id;
  },
  renameProject: (id, name) => set((s) => ({ projects: s.projects.map((p) => (p.id === id ? { ...p, name } : p)) })),
  deleteProject: (id) =>
    set((s) => {
      const p = s.projects.find((x) => x.id === id);
      const reports = { ...s.reports };
      p?.reportIds.forEach((r) => delete reports[r]);
      const tabs = s.tabs.filter((t) => t.projectId !== id);
      return {
        projects: s.projects.filter((x) => x.id !== id),
        reports,
        tabs,
        activeTabId: tabs.some((t) => t.id === s.activeTabId) ? s.activeTabId : (tabs[0]?.id ?? null),
        activeProjectId: s.activeProjectId === id ? (s.projects.find((x) => x.id !== id)?.id ?? null) : s.activeProjectId,
      };
    }),
  duplicateProject: (id) => {
    const s = get();
    const p = s.projects.find((x) => x.id === id);
    if (!p) return;
    const json = JSON.parse(JSON.stringify({ project: p, reports: p.reportIds.map((r) => s.reports[r]).filter(Boolean) }));
    const remapped = remapProject(json.project, json.reports);
    remapped.project.name = uniqueName(`${p.name} (copy)`, s.projects.map((x) => x.name));
    get().addProject(remapped.project, remapped.reports);
  },
  addProject: (p, reports) =>
    set((s) => {
      const rep = { ...s.reports };
      reports.forEach((r) => (rep[r.id] = r));
      return { projects: [...s.projects, p], reports: rep, activeProjectId: p.id };
    }),
  setActiveProject: (id) => set({ activeProjectId: id }),

  addDataset: (projectId, d) => {
    const id = uid('ds');
    set((s) => ({
      projects: s.projects.map((p) =>
        p.id === projectId
          ? { ...p, datasets: [...p.datasets, { ...d, id, createdAt: now(), scale: {}, groups: [], name: uniqueName(d.name, p.datasets.map((x) => x.name)) }] }
          : p,
      ),
    }));
    return id;
  },
  updateDataset: (id, patch) => set((s) => ({ projects: s.projects.map((p) => ({ ...p, datasets: p.datasets.map((d) => (d.id === id ? { ...d, ...patch } : d)) })) })),
  deleteDataset: (id) =>
    set((s) => ({
      projects: s.projects.map((p) => ({ ...p, datasets: p.datasets.filter((d) => d.id !== id), models: p.models.map((m) => (m.datasetId === id ? { ...m, datasetId: null } : m)) })),
      tabs: s.tabs.filter((t) => t.refId !== id),
      activeTabId: s.tabs.find((t) => t.id === s.activeTabId)?.refId === id ? null : s.activeTabId,
    })),
  duplicateDataset: (id) =>
    set((s) => ({
      projects: s.projects.map((p) => {
        const d = p.datasets.find((x) => x.id === id);
        if (!d) return p;
        return { ...p, datasets: [...p.datasets, { ...JSON.parse(JSON.stringify(d)), id: uid('ds'), name: uniqueName(`${d.name} (copy)`, p.datasets.map((x) => x.name)), createdAt: now() }] };
      }),
    })),

  createModel: (projectId, name, datasetId, type) => {
    const id = uid('mdl');
    set((s) => ({
      projects: s.projects.map((p) =>
        p.id === projectId
          ? {
              ...p,
              models: [
                ...p.models,
                { id, name: uniqueName(name ?? 'Model', p.models.map((m) => m.name)), type: type ?? 'pls', datasetId: datasetId ?? p.datasets[0]?.id ?? null, constructs: [], paths: [], notes: [], version: 1, createdAt: now() },
              ],
            }
          : p,
      ),
    }));
    return id;
  },
  renameItem: (kind, id, name) =>
    set((s) => {
      if (kind === 'report') return { reports: s.reports[id] ? { ...s.reports, [id]: { ...s.reports[id], name } } : s.reports };
      return {
        projects: s.projects.map((p) => ({
          ...p,
          models: kind === 'model' ? p.models.map((m) => (m.id === id ? { ...m, name } : m)) : p.models,
          datasets: kind === 'data' ? p.datasets.map((d) => (d.id === id ? { ...d, name } : d)) : p.datasets,
        })),
      };
    }),
  deleteModel: (id) =>
    set((s) => {
      const tabs = s.tabs.filter((t) => t.refId !== id);
      return {
        projects: s.projects.map((p) => ({ ...p, models: p.models.filter((m) => m.id !== id) })),
        tabs,
        activeTabId: tabs.some((t) => t.id === s.activeTabId) ? s.activeTabId : (tabs[tabs.length - 1]?.id ?? null),
      };
    }),
  duplicateModel: (id) =>
    set((s) => ({
      projects: s.projects.map((p) => {
        const m = p.models.find((x) => x.id === id);
        if (!m) return p;
        const copy: ModelItem = { ...JSON.parse(JSON.stringify(m)), id: uid('mdl'), name: uniqueName(`${m.name} (copy)`, p.models.map((x) => x.name)), lastReportId: undefined, createdAt: now() };
        return { ...p, models: [...p.models, copy] };
      }),
    })),
  updateModel: (id, fn, opts) => {
    if (opts?.history) get().pushHistory(id);
    set((s) => ({ projects: mapModels(s.projects, id, (m) => ({ ...fn(m), version: m.version + 1 })) }));
  },
  updateLayout: (id, fn) => set((s) => ({ projects: mapModels(s.projects, id, fn) })),
  pushHistory: (id) =>
    set((s) => {
      const found = findModel(s.projects, id);
      if (!found) return {};
      const h = s.history[id] ?? { past: [], future: [] };
      return { history: { ...s.history, [id]: { past: [...h.past.slice(-99), content(found.model)], future: [] } } };
    }),
  undo: (id) =>
    set((s) => {
      const h = s.history[id];
      const found = findModel(s.projects, id);
      if (!h || !h.past.length || !found) return {};
      const prev = h.past[h.past.length - 1];
      return {
        history: { ...s.history, [id]: { past: h.past.slice(0, -1), future: [content(found.model), ...h.future] } },
        projects: mapModels(s.projects, id, (m) => ({ ...m, ...prev, version: m.version + 1 })),
        selection: [],
      };
    }),
  redo: (id) =>
    set((s) => {
      const h = s.history[id];
      const found = findModel(s.projects, id);
      if (!h || !h.future.length || !found) return {};
      const next = h.future[0];
      return {
        history: { ...s.history, [id]: { past: [...h.past, content(found.model)], future: h.future.slice(1) } },
        projects: mapModels(s.projects, id, (m) => ({ ...m, ...next, version: m.version + 1 })),
        selection: [],
      };
    }),
  setModelSettings: (id, st) => set((s) => ({ projects: mapModels(s.projects, id, (m) => ({ ...m, lastSettings: { ...m.lastSettings, ...st } })) })),

  addReport: (r) =>
    set((s) => ({
      reports: { ...s.reports, [r.id]: r },
      projects: s.projects.map((p) =>
        p.id === r.projectId ? { ...p, reportIds: [...p.reportIds, r.id], models: p.models.map((m) => (m.id === r.modelId && hasDiagramResults(r.procedure) ? { ...m, lastReportId: r.id } : m)) } : p,
      ),
    })),
  deleteReport: (id) =>
    set((s) => {
      const reports = { ...s.reports };
      delete reports[id];
      const tabs = s.tabs.filter((t) => t.refId !== id);
      return {
        reports,
        projects: s.projects.map((p) => ({ ...p, reportIds: p.reportIds.filter((r) => r !== id), models: p.models.map((m) => (m.lastReportId === id ? { ...m, lastReportId: undefined } : m)) })),
        tabs,
        activeTabId: tabs.some((t) => t.id === s.activeTabId) ? s.activeTabId : (tabs[tabs.length - 1]?.id ?? null),
      };
    }),
  duplicateReport: (id) =>
    set((s) => {
      const r = s.reports[id];
      if (!r) return {};
      const copy: ReportItem = { ...r, id: uid('rep'), name: `${r.name} (copy)`, createdAt: now() };
      return { reports: { ...s.reports, [copy.id]: copy }, projects: s.projects.map((p) => (p.id === r.projectId ? { ...p, reportIds: [...p.reportIds, copy.id] } : p)) };
    }),

  openTab: (kind, refId, projectId) =>
    set((s) => {
      const existing = s.tabs.find((t) => t.refId === refId);
      if (existing) return { activeTabId: existing.id, activeProjectId: projectId, selection: [] };
      const tab: Tab = { id: uid('tab'), kind, refId, projectId };
      return { tabs: [...s.tabs, tab], activeTabId: tab.id, activeProjectId: projectId, selection: [] };
    }),
  closeTab: (id) =>
    set((s) => {
      const i = s.tabs.findIndex((t) => t.id === id);
      const tabs = s.tabs.filter((t) => t.id !== id);
      const active = s.activeTabId === id ? (tabs[Math.min(i, tabs.length - 1)]?.id ?? null) : s.activeTabId;
      return { tabs, activeTabId: active, selection: [] };
    }),
  setActiveTab: (id) => set((s) => ({ activeTabId: id, activeProjectId: s.tabs.find((t) => t.id === id)?.projectId ?? s.activeProjectId, selection: [] })),
  setSelection: (ids) => set({ selection: ids }),
  setTool: (t) => set({ tool: t }),
  setDisplay: (modelId, d) => set((s) => ({ display: { ...s.display, [modelId]: { ...(s.display[modelId] ?? DEFAULT_DISPLAY), ...d } } })),
  setClipboard: (c) => set({ clipboard: c }),
  openDialog: (d) => set({ dialog: d }),
  closeDialog: () => set({ dialog: null }),
  showToast: (msg) => {
    set({ toast: msg });
    window.setTimeout(() => {
      if (get().toast === msg) set({ toast: null });
    }, 2600);
  },
  toggleProps: () => set((s) => ({ propsOpen: !s.propsOpen })),
}));

/** Give a project (and its reports) fresh ids, e.g. on import or duplication. */
export function remapProject(project: Project, reports: ReportItem[]): { project: Project; reports: ReportItem[] } {
  const ids = new Map<string, string>();
  const map = (old: string, prefix: string) => {
    if (!ids.has(old)) ids.set(old, uid(prefix));
    return ids.get(old)!;
  };
  const pid = uid('prj');
  const datasets = project.datasets.map((d) => ({ ...d, id: map(d.id, 'ds') }));
  const reportsOut = reports.map((r) => ({ ...r, id: map(r.id, 'rep'), projectId: pid }));
  const models = project.models.map((m) => ({
    ...m,
    id: map(m.id, 'mdl'),
    datasetId: m.datasetId ? (ids.get(m.datasetId) ?? null) : null,
    lastReportId: m.lastReportId ? ids.get(m.lastReportId) : undefined,
  }));
  reportsOut.forEach((r) => (r.modelId = ids.get(r.modelId) ?? r.modelId));
  return { project: { ...project, id: pid, datasets, models, reportIds: reportsOut.map((r) => r.id) }, reports: reportsOut };
}

export function activeTab(s: AppState): Tab | null {
  return s.tabs.find((t) => t.id === s.activeTabId) ?? null;
}

export function newConstruct(name: string, x: number, y: number, indicators: string[] = []): UIConstruct {
  return { id: uid('c'), name, mode: 'A', indicators, x, y, side: 'left', notes: '' };
}
