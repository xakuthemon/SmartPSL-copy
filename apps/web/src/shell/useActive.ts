import { activeTab, findDataset, findModel, useApp, type AppState } from '../state/store';
import type { DatasetItem, ModelItem } from '../state/types';

function modelOf(s: AppState): ModelItem | null {
  const t = activeTab(s);
  if (!t) return null;
  if (t.kind === 'model') return findModel(s.projects, t.refId)?.model ?? null;
  if (t.kind === 'report') {
    const r = s.reports[t.refId];
    return r ? (findModel(s.projects, r.modelId)?.model ?? null) : null;
  }
  return null;
}

function datasetOf(s: AppState): DatasetItem | null {
  const t = activeTab(s);
  if (t?.kind === 'data') return findDataset(s.projects, t.refId)?.dataset ?? null;
  const m = modelOf(s);
  if (m) return findDataset(s.projects, m.datasetId)?.dataset ?? null;
  const p = s.projects.find((x) => x.id === s.activeProjectId);
  return p?.datasets[0] ?? null;
}

/** Model of the active tab (a model tab, or the model a report belongs to). */
export const useActiveModel = () => useApp(modelOf);
/** Dataset shown in the indicator list: the open dataset, or the dataset of the active model. */
export const useActiveDataset = () => useApp(datasetOf);
