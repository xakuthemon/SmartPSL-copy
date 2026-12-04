import { useMemo, useState } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import { ArrowLeft, ChartBarBig, ChevronDown, ChevronRight, Copy, Download, FileDown, Grid3x3, List, TriangleAlert } from 'lucide-react';
import { matrixToList, type NavNode, type ResultTable } from '@latentis/engine';
import { findModel, useApp } from '../../state/store';
import { DEFAULT_DISPLAY } from '../../state/types';
import { ToolbarPortal } from '../../shell/ToolbarSlot';
import { openMenuBelow } from '../../shell/ContextMenu';
import { exportReportAs, openItem } from '../../shell/actions';
import { exportTable, tableToTsv } from '../../export/exportTable';
import { RULE_TEXT } from '../../util/format';
import { ModelCanvas } from '../model/ModelCanvas';
import { DisplaySelects } from '../model/ModelEditor';
import type { OverlayCtx } from '../model/graph';
import { BarChart, ResultGrid, sortedOrder, type SortState } from './ResultGrid';
import { Histograms } from './Histograms';
import { IpmaMapView, NcaPlotsView, SimpleSlopesView } from './Charts';
import { hasInference, PROCEDURE_LABEL } from '../../calc/procedures';

interface ViewState {
  key: string;
  decimals: number;
  asList: boolean;
  chart: boolean;
  chartCol: number;
  collapsed: string[];
}

/** Per-report UI state survives switching tabs. */
const memory = new Map<string, ViewState>();

const keyOf = (path: string[]) => path.join(' / ');

function firstLeaf(nodes: NavNode[], path: string[] = []): string {
  for (const n of nodes) {
    const p = [...path, n.label];
    if (n.tableId || n.view) return keyOf(p);
    if (n.children) {
      const k = firstLeaf(n.children, p);
      if (k) return k;
    }
  }
  return '';
}

function findNode(nodes: NavNode[], key: string, path: string[] = []): NavNode | null {
  for (const n of nodes) {
    const p = [...path, n.label];
    if (keyOf(p) === key) return n;
    if (n.children) {
      const r = findNode(n.children, key, p);
      if (r) return r;
    }
  }
  return null;
}

function NavTree({ nodes, path, sel, onSelect, collapsed, toggle }: { nodes: NavNode[]; path: string[]; sel: string; onSelect: (k: string) => void; collapsed: Set<string>; toggle: (k: string) => void }) {
  return (
    <>
      {nodes.map((n) => {
        const p = [...path, n.label];
        const k = keyOf(p);
        const leaf = !n.children?.length;
        const open = !collapsed.has(k);
        return (
          <div key={k}>
            <div
              className={`tree-item ${sel === k ? 'selected' : ''}`}
              style={{ paddingLeft: 8 + path.length * 14, fontWeight: path.length === 0 ? 600 : undefined }}
              onClick={() => (n.tableId || n.view ? onSelect(k) : toggle(k))}
              title={n.label}
            >
              {leaf ? (
                <span style={{ width: 14, flex: 'none' }} />
              ) : (
                <span
                  className="chev"
                  onClick={(e) => {
                    e.stopPropagation();
                    toggle(k);
                  }}
                >
                  {open ? <ChevronDown className="chev" /> : <ChevronRight className="chev" />}
                </span>
              )}
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{n.label}</span>
            </div>
            {!leaf && open && <NavTree nodes={n.children!} path={p} sel={sel} onSelect={onSelect} collapsed={collapsed} toggle={toggle} />}
          </div>
        );
      })}
    </>
  );
}

function Legend({ t, alpha }: { t: ResultTable; alpha: number }) {
  const rules = [...new Set((Array.isArray(t.threshold) ? t.threshold : [t.threshold]).filter((r): r is NonNullable<typeof r> => !!r && r !== 'none'))];
  if (!rules.length) return null;
  return (
    <div className="legend">
      <span>
        <span className="sw" style={{ background: 'var(--good-bg)', border: '1px solid var(--good-fg)' }} />
        meets
      </span>
      <span>
        <span className="sw" style={{ background: 'var(--bad-bg)', border: '1px solid var(--bad-fg)' }} />
        does not meet
      </span>
      <span>{rules.map((r) => (r === 'pvalue' ? `p < ${alpha}` : r === 'pmga' ? `1-tailed p < ${alpha} or > ${1 - alpha}` : r === 'srmr' ? 'SRMR < 0.08' : RULE_TEXT[r])).join(' · ')}</span>
    </div>
  );
}

export function ReportView({ reportId }: { reportId: string }) {
  const rep = useApp((s) => s.reports[reportId]);
  const model = useApp((s) => (rep ? findModel(s.projects, rep.modelId)?.model : undefined));
  const display = useApp((s) => (rep ? s.display[`report:${reportId}`] : undefined)) ?? DEFAULT_DISPLAY;
  const [st, setSt] = useState<ViewState>(
    () => memory.get(reportId) ?? { key: rep ? firstLeaf(rep.data.nav) : '', decimals: 3, asList: false, chart: false, chartCol: 0, collapsed: [] },
  );
  const [sort, setSort] = useState<SortState | null>(null);
  const update = (patch: Partial<ViewState>) =>
    setSt((s) => {
      const n = { ...s, ...patch };
      memory.set(reportId, n);
      return n;
    });
  const collapsed = useMemo(() => new Set(st.collapsed), [st.collapsed]);
  const overlay = useMemo<OverlayCtx | null>(
    () => (rep ? { ov: rep.data.overlay, alpha: rep.data.alpha ?? 0.05, inference: hasInference(rep.procedure) } : null),
    [rep],
  );

  if (!rep) return <div className="welcome">This report no longer exists.</div>;
  const node = findNode(rep.data.nav, st.key) ?? findNode(rep.data.nav, firstLeaf(rep.data.nav));
  const base = node?.tableId ? rep.data.tables[node.tableId] : undefined;
  const table = base && st.asList && base.matrix ? matrixToList(base) : base;
  const alpha = rep.data.alpha ?? 0.05;
  const numericCols = table ? table.cols.map((_, j) => j).filter((j) => table.data.some((r) => typeof r[j] === 'number')) : [];
  const chartCol = numericCols.includes(st.chartCol) ? st.chartCol : (numericCols[0] ?? 0);
  const changed = model && model.version !== rep.modelVersion;

  const select = (k: string) => {
    update({ key: k });
    setSort(null);
  };
  const toggle = (k: string) => update({ collapsed: collapsed.has(k) ? st.collapsed.filter((x) => x !== k) : [...st.collapsed, k] });
  const copy = () => {
    if (!table) return;
    void navigator.clipboard
      ?.writeText(tableToTsv(table, st.decimals))
      .then(() => useApp.getState().showToast('Table copied — paste it into a spreadsheet'))
      .catch(() => useApp.getState().showToast('Copying is not allowed in this browser context'));
  };

  return (
    <div className="report">
      <ToolbarPortal>
        <button type="button" className="tb-btn" disabled={!model} title={model ? 'Back to the model' : 'The model was deleted'} onClick={() => model && openItem('model', model.id)}>
          <ArrowLeft /> <span>Edit model</span>
        </button>
        <span className="tb-sep" />
        <button
          type="button"
          className="tb-btn"
          title="Export the whole report"
          onClick={(e) =>
            openMenuBelow(e.currentTarget, [
              { label: 'Excel workbook (one sheet per table)', onClick: () => void exportReportAs(rep.id, 'xlsx', st.decimals) },
              { label: 'HTML page', onClick: () => void exportReportAs(rep.id, 'html', st.decimals) },
            ])
          }
        >
          <FileDown /> <span>Export report</span> <ChevronDown size={12} />
        </button>
        <span className="tb-sep" />
        <span className="tb-label">Decimals</span>
        <select className="tb-select" value={st.decimals} onChange={(e) => update({ decimals: Number(e.target.value) })}>
          {[0, 1, 2, 3, 4, 5, 6, 8].map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>
        {node?.view === 'diagram' && (
          <>
            <span className="tb-sep" />
            <DisplaySelects display={display} inference={hasInference(rep.procedure)} disabled={false} onChange={(d) => useApp.getState().setDisplay(`report:${reportId}`, d)} />
          </>
        )}
      </ToolbarPortal>

      <nav className="report-nav" aria-label="Report contents">
        <NavTree nodes={rep.data.nav} path={[]} sel={st.key || firstLeaf(rep.data.nav)} onSelect={select} collapsed={collapsed} toggle={toggle} />
      </nav>

      <div className="report-main">
        <div className="report-head">
          <h2>{table?.title ?? node?.label ?? rep.name}</h2>
          <span className="spacer" />
          {table && (
            <>
              {base?.matrix && (
                <div className="seg" role="group" aria-label="Table layout">
                  <button type="button" className={!st.asList ? 'on' : ''} title="Matrix" onClick={() => (update({ asList: false }), setSort(null))}>
                    <Grid3x3 size={14} />
                  </button>
                  <button type="button" className={st.asList ? 'on' : ''} title="List" onClick={() => (update({ asList: true }), setSort(null))}>
                    <List size={14} />
                  </button>
                </div>
              )}
              <button type="button" className={`btn ${st.chart ? 'primary' : ''}`} title="Bar chart" disabled={!numericCols.length} onClick={() => update({ chart: !st.chart })}>
                <ChartBarBig /> Chart
              </button>
              {st.chart && numericCols.length > 1 && (
                <select className="select" value={chartCol} onChange={(e) => update({ chartCol: Number(e.target.value) })} aria-label="Column to chart">
                  {numericCols.map((j) => (
                    <option key={j} value={j}>
                      {table.cols[j]}
                    </option>
                  ))}
                </select>
              )}
              <button type="button" className="btn" title="Copy the table (tab-separated)" onClick={copy}>
                <Copy /> Copy
              </button>
              <button
                type="button"
                className="btn"
                onClick={(e) =>
                  openMenuBelow(e.currentTarget, [
                    { label: 'Excel (.xlsx)', onClick: () => void exportTable(table, 'xlsx', st.decimals, alpha) },
                    { label: 'CSV', onClick: () => void exportTable(table, 'csv', st.decimals, alpha) },
                    { label: 'HTML', onClick: () => void exportTable(table, 'html', st.decimals, alpha) },
                  ])
                }
              >
                <Download /> Export <ChevronDown size={12} />
              </button>
            </>
          )}
        </div>
        <div className="report-note">
          {PROCEDURE_LABEL[rep.procedure] ?? rep.procedure} · model “{rep.modelSnapshot.name}” · dataset “{rep.datasetName}” · {new Date(rep.createdAt).toLocaleString()}
          {changed && (
            <span style={{ color: 'var(--mid-fg)', marginLeft: 8 }}>
              <TriangleAlert size={12} style={{ verticalAlign: -2 }} /> The model has changed since this calculation; the report shows the snapshot taken at run time.
            </span>
          )}
          {rep.data.warnings.map((w, i) => (
            <div key={i} style={{ color: 'var(--mid-fg)' }}>
              {w}
            </div>
          ))}
        </div>

        {node?.view === 'diagram' && (
          <div style={{ position: 'relative', flex: 1, minHeight: 0 }}>
            <ReactFlowProvider>
              <ModelCanvas content={rep.modelSnapshot} display={display} overlay={overlay} editable={false} viewKey={`report:${reportId}`} />
            </ReactFlowProvider>
          </div>
        )}
        {node?.view === 'histograms' && rep.data.histograms && <Histograms items={rep.data.histograms} decimals={st.decimals} />}
        {node?.view === 'simpleSlopes' && <SimpleSlopesView slopes={rep.data.slopes ?? []} decimals={st.decimals} />}
        {node?.view === 'ipmaMap' && rep.data.ipma && <IpmaMapView map={rep.data.ipma} decimals={st.decimals} />}
        {node?.view === 'ncaPlots' && rep.data.nca && <NcaPlotsView nca={rep.data.nca} decimals={st.decimals} />}
        {table && (
          <div className="table-wrap">
            {table.note && <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>{table.note}</p>}
            <Legend t={table} alpha={alpha} />
            <div style={{ marginTop: 8 }}>
              <ResultGrid key={table.id} t={table} decimals={st.decimals} alpha={alpha} sort={sort} onSort={setSort} />
            </div>
            {st.chart && <BarChart t={table} col={chartCol} decimals={st.decimals} order={sortedOrder(table, sort)} />}
          </div>
        )}
        {!table && !node?.view && <div className="welcome">Select an entry in the report navigation.</div>}
      </div>
    </div>
  );
}
