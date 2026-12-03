import { Cpu, HardDrive, Lock } from 'lucide-react';
import { useApp } from '../state/store';
import { useSaveState } from '../state/persistence';
import { parsedDataset } from '../data/datasets';
import { useActiveDataset, useActiveModel } from './useActive';

export function StatusBar() {
  const project = useApp((s) => s.projects.find((p) => p.id === s.activeProjectId));
  const model = useActiveModel();
  const dataset = useActiveDataset();
  const save = useSaveState((s) => s.state);
  let dsText = '';
  if (dataset) {
    try {
      const p = parsedDataset(dataset);
      dsText = `${dataset.name}: ${p.n} observations, ${p.names.length} variables`;
    } catch {
      dsText = `${dataset.name}: cannot be read`;
    }
  }
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 1 : 1;
  return (
    <div className="statusbar">
      {project && <span>Project: {project.name}</span>}
      {dsText && <span>{dsText}</span>}
      {model && (
        <span>
          {model.name}: {model.constructs.length} constructs, {model.paths.length} paths, {new Set(model.constructs.flatMap((c) => c.indicators)).size} indicators
        </span>
      )}
      <span className="spacer" />
      <span title="Resampling runs in one Web Worker per CPU core" className="row" style={{ gap: 4 }}>
        <Cpu size={13} /> {cores} cores
      </span>
      <span title="Projects are stored in this browser (IndexedDB)" className="row" style={{ gap: 4 }}>
        <HardDrive size={13} /> {save === 'saving' ? 'Saving…' : save === 'error' ? 'Not saved: browser storage unavailable' : 'Saved in this browser'}
      </span>
      <span title="All calculations run locally; data never leave this device" className="row" style={{ gap: 4 }}>
        <Lock size={13} /> Local only
      </span>
    </div>
  );
}
