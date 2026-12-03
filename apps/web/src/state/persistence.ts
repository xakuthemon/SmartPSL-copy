import { createStore, del, get, keys, set } from 'idb-keyval';
import { create } from 'zustand';
import type { Project, ReportItem } from './types';

/** IndexedDB persistence. Data never leave the browser. */
const store = createStore('latentis', 'workspace');
const WS_KEY = 'projects';
const REPORT_PREFIX = 'report:';

export const useSaveState = create<{ state: 'idle' | 'saving' | 'saved' | 'error' }>(() => ({ state: 'idle' }));

export async function loadWorkspace(): Promise<{ projects: Project[]; reports: Record<string, ReportItem> } | null> {
  try {
    const projects = (await get<Project[]>(WS_KEY, store)) ?? null;
    if (!projects) return null;
    const reports: Record<string, ReportItem> = {};
    for (const k of await keys(store)) {
      if (typeof k === 'string' && k.startsWith(REPORT_PREFIX)) {
        const r = await get<ReportItem>(k, store);
        if (r) reports[r.id] = r;
      }
    }
    return { projects, reports };
  } catch {
    return null;
  }
}

/** Reports are stored one per key; only reports whose object changed are rewritten. */
let savedReports: Record<string, ReportItem> = {};

export function markReportsSaved(reports: Record<string, ReportItem>): void {
  savedReports = { ...reports };
}

export async function saveWorkspace(projects: Project[], reports: Record<string, ReportItem>): Promise<boolean> {
  useSaveState.setState({ state: 'saving' });
  try {
    await set(WS_KEY, projects, store);
    for (const [id, r] of Object.entries(reports)) if (savedReports[id] !== r) await set(REPORT_PREFIX + id, r, store);
    for (const id of Object.keys(savedReports)) if (!reports[id]) await del(REPORT_PREFIX + id, store);
    savedReports = { ...reports };
    useSaveState.setState({ state: 'saved' });
    return true;
  } catch (e) {
    console.warn('Saving the workspace failed', e);
    useSaveState.setState({ state: 'error' });
    return false;
  }
}
