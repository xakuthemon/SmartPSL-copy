import { activeTab, findDataset, findModel, remapProject, useApp } from '../state/store';
import type { ProcedureId } from '@latentis/engine';
import { needsData } from '../calc/procedures';
import type { Project, ReportItem, TabKind } from '../state/types';
import { readDataFile } from '../data/importFile';
import { downloadBlob, safeFileName } from '../util/format';
import { preflight } from '../calc/runner';
import { exportReport } from '../export/exportTable';

export type ItemKind = 'project' | TabKind;

const PROJECT_FORMAT = 'latentis-project';

export function pickFiles(accept: string, multiple = false): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = accept;
    input.multiple = multiple;
    input.onchange = () => resolve(Array.from(input.files ?? []));
    input.addEventListener('cancel', () => resolve([]));
    input.click();
  });
}

function errorDialog(title: string, e: unknown): void {
  useApp.getState().openDialog({ kind: 'error', title, message: e instanceof Error ? e.message : String(e) });
}

/** The project new items go to: the active one, else the first, else a new one. */
export function ensureProject(): string {
  const s = useApp.getState();
  if (s.activeProjectId && s.projects.some((p) => p.id === s.activeProjectId)) return s.activeProjectId;
  return s.projects[0]?.id ?? s.createProject();
}

export function prompt(title: string, label: string, value: string, onOk: (v: string) => void): void {
  useApp.getState().openDialog({
    kind: 'prompt',
    title,
    label,
    value,
    onOk: (v) => {
      const t = v.trim();
      if (t) onOk(t);
    },
  });
}

export function confirm(title: string, message: string, okLabel: string, onOk: () => void): void {
  useApp.getState().openDialog({ kind: 'confirm', title, message, okLabel, onOk });
}

export function newProject(): void {
  prompt('New project', 'Project name', 'New project', (name) => useApp.getState().createProject(name));
}

export function newModel(projectId?: string, datasetId?: string): void {
  const pid = projectId ?? ensureProject();
  prompt('New model', 'Model name', 'Model', (name) => {
    const s = useApp.getState();
    const id = s.createModel(pid, name, datasetId);
    s.openTab('model', id, pid);
  });
}

export async function importDataFiles(projectId?: string): Promise<void> {
  const files = await pickFiles('.csv,.txt,.tsv,.dat,.xlsx', true);
  if (!files.length) return;
  const pid = projectId ?? ensureProject();
  for (const f of files) {
    try {
      const d = await readDataFile(f);
      const s = useApp.getState();
      const id = s.addDataset(pid, d);
      // models of this project without data are linked to the new dataset
      const p = useApp.getState().projects.find((x) => x.id === pid);
      p?.models.filter((m) => !m.datasetId).forEach((m) => s.updateModel(m.id, (x) => ({ ...x, datasetId: id })));
      s.openTab('data', id, pid);
    } catch (e) {
      errorDialog(`Could not read ${f.name}`, e);
    }
  }
}

export async function importProject(): Promise<void> {
  const files = await pickFiles('.json,application/json');
  for (const f of files) {
    try {
      const json = JSON.parse(await f.text());
      if (json?.format !== PROJECT_FORMAT || !json.project) throw new Error('This file is not a Latentis project export.');
      const { project, reports } = remapProject(json.project as Project, (json.reports ?? []) as ReportItem[]);
      useApp.getState().addProject(project, reports);
      useApp.getState().showToast(`Imported project “${project.name}”`);
    } catch (e) {
      errorDialog(`Could not import ${f.name}`, e);
    }
  }
}

export function exportProject(projectId: string): void {
  const s = useApp.getState();
  const p = s.projects.find((x) => x.id === projectId);
  if (!p) return;
  const reports = p.reportIds.map((r) => s.reports[r]).filter(Boolean);
  const json = JSON.stringify({ format: PROJECT_FORMAT, version: 1, exportedAt: new Date().toISOString(), project: p, reports });
  downloadBlob(new Blob([json], { type: 'application/json' }), `${safeFileName(p.name)}.latentis.json`);
}

export function itemName(kind: ItemKind, id: string): string {
  const s = useApp.getState();
  if (kind === 'project') return s.projects.find((p) => p.id === id)?.name ?? '';
  if (kind === 'model') return findModel(s.projects, id)?.model.name ?? '';
  if (kind === 'data') return findDataset(s.projects, id)?.dataset.name ?? '';
  return s.reports[id]?.name ?? '';
}

export function renameItem(kind: ItemKind, id: string): void {
  const label = { project: 'Project', model: 'Model', data: 'Dataset', report: 'Report' }[kind];
  prompt(`Rename ${label.toLowerCase()}`, `${label} name`, itemName(kind, id), (name) => {
    if (kind === 'project') useApp.getState().renameProject(id, name);
    else useApp.getState().renameItem(kind, id, name);
  });
}

export function duplicateItem(kind: ItemKind, id: string): void {
  const s = useApp.getState();
  if (kind === 'project') s.duplicateProject(id);
  else if (kind === 'model') s.duplicateModel(id);
  else if (kind === 'data') s.duplicateDataset(id);
  else s.duplicateReport(id);
}

export function deleteItem(kind: ItemKind, id: string): void {
  const name = itemName(kind, id);
  const what = { project: 'project', model: 'model', data: 'dataset', report: 'report' }[kind];
  const extra =
    kind === 'project'
      ? ' All its models, datasets and reports are removed from this browser.'
      : kind === 'data'
        ? ' Models that use it will have no dataset.'
        : kind === 'model'
          ? ' Its reports are kept.'
          : '';
  confirm(`Delete ${what}`, `Delete the ${what} “${name}”?${extra} This cannot be undone.`, 'Delete', () => {
    const s = useApp.getState();
    if (kind === 'project') s.deleteProject(id);
    else if (kind === 'model') s.deleteModel(id);
    else if (kind === 'data') s.deleteDataset(id);
    else s.deleteReport(id);
  });
}

export function openItem(kind: TabKind, id: string): void {
  const s = useApp.getState();
  const projectId =
    kind === 'model' ? findModel(s.projects, id)?.project.id : kind === 'data' ? findDataset(s.projects, id)?.project.id : s.reports[id]?.projectId;
  if (projectId) s.openTab(kind, id, projectId);
}

/** Model the Calculate menu acts on: the open model, the model of the open report, or the project's only model. */
export function currentModelId(): string | null {
  const s = useApp.getState();
  const t = activeTab(s);
  if (t?.kind === 'model') return t.refId;
  if (t?.kind === 'report') {
    const r = s.reports[t.refId];
    if (r && findModel(s.projects, r.modelId)) return r.modelId;
  }
  const p = s.projects.find((x) => x.id === s.activeProjectId);
  if (p?.models.length === 1) return p.models[0].id;
  return null;
}

/** Model check, then the setup dialog of the procedure. */
export function openCalculation(procedure: ProcedureId, modelId?: string | null): void {
  const s = useApp.getState();
  const id = modelId ?? currentModelId();
  if (!id) {
    s.openDialog({ kind: 'error', title: 'No model selected', message: 'Open the model you want to estimate (double-click it in the workspace), then start the calculation.' });
    return;
  }
  if (!needsData(procedure)) {
    s.openDialog({ kind: 'calc', procedure, modelId: id });
    return;
  }
  const issues = preflight(id);
  if (issues.some((i) => i.level === 'error')) {
    s.openDialog({ kind: 'issues', title: 'The model cannot be estimated', issues });
    return;
  }
  s.openDialog({ kind: 'calc', procedure, modelId: id });
}

export function checkModel(modelId: string): void {
  const issues = preflight(modelId);
  useApp.getState().openDialog({ kind: 'issues', title: 'Model check', issues });
}

export async function exportReportAs(reportId: string, format: 'xlsx' | 'html', decimals = 3): Promise<void> {
  const r = useApp.getState().reports[reportId];
  if (!r) return;
  try {
    await exportReport(r.data, r.name, format, decimals);
  } catch (e) {
    errorDialog('Export failed', e);
  }
}
