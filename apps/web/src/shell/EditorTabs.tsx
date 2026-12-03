import { FileSpreadsheet, FileText, Network, X } from 'lucide-react';
import { findDataset, findModel, useApp } from '../state/store';
import type { Tab } from '../state/types';
import { openContextMenu } from './ContextMenu';

function TabTitle({ tab }: { tab: Tab }) {
  const name = useApp((s) =>
    tab.kind === 'model'
      ? (findModel(s.projects, tab.refId)?.model.name ?? '(deleted)')
      : tab.kind === 'data'
        ? (findDataset(s.projects, tab.refId)?.dataset.name ?? '(deleted)')
        : (s.reports[tab.refId]?.name ?? '(deleted)'),
  );
  return (
    <span className="tab-title" title={name}>
      {name}
    </span>
  );
}

const ICON = { model: Network, data: FileSpreadsheet, report: FileText };

export function EditorTabs() {
  const tabs = useApp((s) => s.tabs);
  const activeId = useApp((s) => s.activeTabId);
  const { setActiveTab, closeTab } = useApp.getState();
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => {
        const Icon = ICON[t.kind];
        return (
          <div
            key={t.id}
            role="tab"
            aria-selected={t.id === activeId}
            className={`tab ${t.id === activeId ? 'active' : ''}`}
            onMouseDown={(e) => {
              if (e.button === 1) {
                e.preventDefault();
                closeTab(t.id);
              } else if (e.button === 0) setActiveTab(t.id);
            }}
            onContextMenu={(e) =>
              openContextMenu(e, [
                { label: 'Close', onClick: () => closeTab(t.id) },
                { label: 'Close others', onClick: () => useApp.getState().tabs.filter((x) => x.id !== t.id).forEach((x) => closeTab(x.id)) },
                { label: 'Close all', onClick: () => [...useApp.getState().tabs].forEach((x) => closeTab(x.id)) },
              ])
            }
          >
            <Icon />
            <TabTitle tab={t} />
            <button
              type="button"
              className="close"
              title="Close"
              onMouseDown={(e) => e.stopPropagation()}
              onClick={(e) => {
                e.stopPropagation();
                closeTab(t.id);
              }}
            >
              <X size={13} />
            </button>
          </div>
        );
      })}
    </div>
  );
}
