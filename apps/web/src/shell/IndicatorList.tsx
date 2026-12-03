import { useMemo, useState, type DragEvent, type MouseEvent } from 'react';
import { FileUp } from 'lucide-react';
import { useApp } from '../state/store';
import { parsedDataset } from '../data/datasets';
import { useActiveDataset, useActiveModel } from './useActive';
import { importDataFiles } from './actions';

export const INDICATOR_MIME = 'application/x-latentis-indicators';

export function IndicatorList() {
  const model = useActiveModel();
  const dataset = useActiveDataset();
  const selection = useApp((s) => s.selection);
  const [q, setQ] = useState('');
  const [sel, setSel] = useState<string[]>([]);
  const [anchor, setAnchor] = useState(-1);

  const parsed = useMemo(() => {
    try {
      return dataset ? parsedDataset(dataset) : null;
    } catch {
      return null;
    }
  }, [dataset]);
  const names = parsed?.names ?? [];
  const filtered = names.filter((n) => n.toLowerCase().includes(q.trim().toLowerCase()));
  const used = new Set(model?.constructs.flatMap((c) => c.indicators) ?? []);
  const selectedConstruct = model && selection.length === 1 ? model.constructs.find((c) => c.id === selection[0]) : undefined;

  const click = (e: MouseEvent, name: string, i: number) => {
    if (e.shiftKey && anchor >= 0) {
      const [a, b] = [Math.min(anchor, i), Math.max(anchor, i)];
      setSel(filtered.slice(a, b + 1));
      return;
    }
    if (e.ctrlKey || e.metaKey) setSel((s) => (s.includes(name) ? s.filter((x) => x !== name) : [...s, name]));
    else setSel([name]);
    setAnchor(i);
  };

  const dragStart = (e: DragEvent, name: string) => {
    const list = sel.includes(name) ? names.filter((n) => sel.includes(n)) : [name];
    if (!sel.includes(name)) setSel([name]);
    e.dataTransfer.setData(INDICATOR_MIME, JSON.stringify(list));
    e.dataTransfer.setData('text/plain', list.join(', '));
    e.dataTransfer.effectAllowed = 'copy';
  };

  const addToSelected = (name: string) => {
    if (!model || !selectedConstruct) return;
    const list = sel.includes(name) ? names.filter((n) => sel.includes(n)) : [name];
    const add = list.filter((n) => !selectedConstruct.indicators.includes(n));
    if (!add.length) return;
    useApp
      .getState()
      .updateModel(model.id, (m) => ({ ...m, constructs: m.constructs.map((c) => (c.id === selectedConstruct.id ? { ...c, indicators: [...c.indicators, ...add] } : c)) }), { history: true });
  };

  return (
    <div className="panel">
      <div className="panel-head">
        <span>Indicators</span>
        {dataset && (
          <span className="faint" style={{ textTransform: 'none', letterSpacing: 0, fontWeight: 400, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            · {dataset.name}
          </span>
        )}
        <span className="spacer" />
        {parsed && <span className="faint" style={{ fontWeight: 400 }}>{names.length}</span>}
      </div>
      {!dataset ? (
        <div className="panel-body">
          <div className="tree-empty" style={{ paddingLeft: 12, fontStyle: 'normal' }}>
            No dataset. Import a CSV, TXT or XLSX file to list its indicators here.
            <div style={{ marginTop: 8 }}>
              <button type="button" className="btn" onClick={() => void importDataFiles()}>
                <FileUp /> Import data
              </button>
            </div>
          </div>
        </div>
      ) : (
        <>
          <input className="ind-search" placeholder="Filter indicators" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter indicators" />
          <div className="panel-body" style={{ paddingTop: 0 }}>
            {!parsed && <div className="tree-empty">The dataset could not be read. Check its settings in the data view.</div>}
            {filtered.map((n, i) => {
              const k = names.indexOf(n);
              const miss = parsed ? parsed.missing[k] + parsed.nonNumeric[k] : 0;
              return (
                <div
                  key={n}
                  className={`ind-item ${sel.includes(n) ? 'sel' : ''} ${used.has(n) ? 'used' : ''}`}
                  draggable
                  onDragStart={(e) => dragStart(e, n)}
                  onClick={(e) => click(e, n, i)}
                  onDoubleClick={() => addToSelected(n)}
                  title={
                    (used.has(n) ? 'Used in the model. ' : '') +
                    (selectedConstruct ? `Double-click to add to ${selectedConstruct.name}. ` : '') +
                    'Drag onto the model to attach it to a construct.'
                  }
                >
                  <span className="dot" />
                  <span>{n}</span>
                  {miss > 0 && <span className="miss">{miss} missing</span>}
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
