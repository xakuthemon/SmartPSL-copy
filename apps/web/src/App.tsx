import { useEffect, useState } from 'react';
import { FileUp, FolderPlus, Network, Upload } from 'lucide-react';
import { activeTab, useApp } from './state/store';
import { loadWorkspace, markReportsSaved, saveWorkspace } from './state/persistence';
import { exampleProject } from './state/example';
import { MenuBar } from './shell/MenuBar';
import { WorkspaceExplorer } from './shell/WorkspaceExplorer';
import { IndicatorList } from './shell/IndicatorList';
import { EditorTabs } from './shell/EditorTabs';
import { PropertiesPanel } from './shell/PropertiesPanel';
import { StatusBar } from './shell/StatusBar';
import { ContextMenuHost } from './shell/ContextMenu';
import { ToolbarSlotContext } from './shell/ToolbarSlot';
import { DialogHost } from './dialogs/DialogHost';
import { ModelEditor } from './views/model/ModelEditor';
import { DataView } from './views/data/DataView';
import { ReportView } from './views/report/ReportView';
import { ensureProject, importDataFiles, importProject, newModel, newProject } from './shell/actions';
import { Logo } from './brand/Logo';

let started = false;

/** Load the workspace from IndexedDB (or create the example project) and save changes, debounced. */
function useWorkspacePersistence() {
  useEffect(() => {
    if (started) return;
    started = true;
    void (async () => {
      const ws = await loadWorkspace();
      const s = useApp.getState();
      if (ws && ws.projects.length) {
        markReportsSaved(ws.reports);
        s.hydrate(ws.projects, ws.reports);
      } else s.hydrate([exampleProject()], {});
      const p = useApp.getState().projects[0];
      if (p?.models[0]) useApp.getState().openTab('model', p.models[0].id, p.id);
      try {
        await navigator.storage?.persist?.();
      } catch {
        /* persistence is best-effort */
      }
    })();
  }, []);

  useEffect(() => {
    let timer: number | undefined;
    const unsub = useApp.subscribe((s, prev) => {
      if (!s.loaded || (s.projects === prev.projects && s.reports === prev.reports)) return;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        const cur = useApp.getState();
        void saveWorkspace(cur.projects, cur.reports);
      }, 500);
    });
    const flush = () => {
      const cur = useApp.getState();
      if (cur.loaded) void saveWorkspace(cur.projects, cur.reports);
    };
    window.addEventListener('pagehide', flush);
    return () => {
      unsub();
      window.removeEventListener('pagehide', flush);
    };
  }, []);
}

function Welcome() {
  return (
    <div className="welcome">
      <Logo size={56} />
      <h1>Latentis</h1>
      <p style={{ margin: 0 }}>PLS-SEM in your browser. Open a model, dataset or report from the workspace, or start here:</p>
      <div className="actions">
        <button type="button" className="btn" onClick={newProject}>
          <FolderPlus /> New project
        </button>
        <button type="button" className="btn" onClick={() => void importDataFiles()}>
          <FileUp /> Import data
        </button>
        <button type="button" className="btn" onClick={() => newModel(ensureProject())}>
          <Network /> New model
        </button>
        <button type="button" className="btn" onClick={() => void importProject()}>
          <Upload /> Import project
        </button>
      </div>
    </div>
  );
}

function Editor() {
  const tab = useApp(activeTab);
  return (
    <section className="editor">
      <EditorTabs />
      <div className="tab-body">
        {!tab && <Welcome />}
        {tab?.kind === 'model' && <ModelEditor key={tab.refId} modelId={tab.refId} />}
        {tab?.kind === 'data' && <DataView key={tab.refId} datasetId={tab.refId} />}
        {tab?.kind === 'report' && <ReportView key={tab.refId} reportId={tab.refId} />}
      </div>
    </section>
  );
}

function Toast() {
  const toast = useApp((s) => s.toast);
  return toast ? (
    <div className="toast" role="status">
      {toast}
    </div>
  ) : null;
}

export function App() {
  useWorkspacePersistence();
  const loaded = useApp((s) => s.loaded);
  const [slot, setSlot] = useState<HTMLDivElement | null>(null);
  return (
    <ToolbarSlotContext.Provider value={slot}>
      <div className="app">
        <MenuBar />
        <div className="toolbar" role="toolbar">
          <button type="button" className="tb-btn" title="New project" onClick={newProject}>
            <FolderPlus />
          </button>
          <button type="button" className="tb-btn" title="Import data file (CSV, TXT, XLSX)" onClick={() => void importDataFiles()}>
            <FileUp />
          </button>
          <span className="tb-sep" />
          <div className="toolbar-slot" ref={setSlot} />
        </div>
        <div className="main">
          <aside className="sidebar">
            <WorkspaceExplorer />
            <IndicatorList />
          </aside>
          {loaded ? <Editor /> : <section className="editor" />}
          <PropertiesPanel />
        </div>
        <StatusBar />
      </div>
      <DialogHost />
      <ContextMenuHost />
      <Toast />
    </ToolbarSlotContext.Provider>
  );
}
