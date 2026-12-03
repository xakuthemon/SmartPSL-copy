import { useMemo, useState } from 'react';
import { Copy, Download, Network, Plus, Trash2, Users } from 'lucide-react';
import { correlation, type Delimiter, type ParsedDataset, type ResultTable } from '@latentis/engine';
import { findDataset, useApp } from '../../state/store';
import type { DatasetItem } from '../../state/types';
import { datasetDescriptives, groupRows, parsedDataset } from '../../data/datasets';
import { ToolbarPortal } from '../../shell/ToolbarSlot';
import { newModel } from '../../shell/actions';
import { openMenuBelow } from '../../shell/ContextMenu';
import { exportTable, tableToTsv } from '../../export/exportTable';
import { fmt } from '../../util/format';

type Sub = 'indicators' | 'raw' | 'corr' | 'groups';

const DELIMS: [Delimiter, string][] = [
  ['auto', 'Detect automatically'],
  [',', 'Comma (,)'],
  [';', 'Semicolon (;)'],
  ['\t', 'Tab'],
  [' ', 'Space'],
  ['|', 'Pipe (|)'],
];

const PAGE = 200;

function descriptivesTable(d: DatasetItem): ResultTable {
  const desc = datasetDescriptives(d);
  return {
    id: 'descriptives',
    title: `Indicator descriptives — ${d.name}`,
    corner: 'Name',
    rows: desc.map((x) => x.name),
    cols: ['No.', 'Missing', 'Mean', 'Median', 'Scale min', 'Scale max', 'Observed min', 'Observed max', 'Standard deviation', 'Excess kurtosis', 'Skewness', 'Cramér-von Mises test statistic', 'Cramér-von Mises p value'],
    data: desc.map((x) => [
      x.index + 1,
      x.missing,
      x.mean,
      x.median,
      d.scale[x.name]?.min ?? x.observedMin,
      d.scale[x.name]?.max ?? x.observedMax,
      x.observedMin,
      x.observedMax,
      x.sd,
      x.excessKurtosis,
      x.skewness,
      x.cvmStatistic,
      x.cvmPValue,
    ]),
    integerCols: [0, 1],
  };
}

function correlationTable(d: DatasetItem, p: ParsedDataset): ResultTable {
  const k = p.names.length;
  const data: number[][] = Array.from({ length: k }, () => new Array(k).fill(NaN));
  for (let i = 0; i < k; i++) {
    data[i][i] = 1;
    for (let j = 0; j < i; j++) {
      // pairwise complete observations
      const xs: number[] = [];
      const ys: number[] = [];
      const a = p.columns[i];
      const b = p.columns[j];
      for (let r = 0; r < p.n; r++) if (!Number.isNaN(a[r]) && !Number.isNaN(b[r])) (xs.push(a[r]), ys.push(b[r]));
      const v = xs.length > 2 ? correlation(xs, ys) : NaN;
      data[i][j] = data[j][i] = v;
    }
  }
  return { id: 'indicatorCorrelations', title: `Indicator correlations — ${d.name}`, rows: p.names, cols: p.names, data, matrix: { sep: ' <-> ', valueTitle: 'Correlation' } };
}

function exportMenu(el: HTMLElement, t: ResultTable) {
  openMenuBelow(el, [
    { label: 'Excel (.xlsx)', onClick: () => void exportTable(t, 'xlsx', 3) },
    { label: 'CSV', onClick: () => void exportTable(t, 'csv', 3) },
    { label: 'HTML', onClick: () => void exportTable(t, 'html', 3) },
  ]);
}

function ScaleInput({ value, observed, onCommit }: { value: number | undefined; observed: number; onCommit: (v: number | undefined) => void }) {
  return (
    <input
      key={String(value)}
      defaultValue={value ?? observed}
      title="Scale bound used by the importance-performance map (default: observed value)"
      onBlur={(e) => {
        const raw = e.currentTarget.value.trim();
        const v = raw === '' ? undefined : Number(raw);
        if (v !== undefined && !Number.isFinite(v)) {
          e.currentTarget.value = String(value ?? observed);
          return;
        }
        if (v !== value && !(v === observed && value === undefined)) onCommit(v === observed ? undefined : v);
      }}
      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
    />
  );
}

function IndicatorsTab({ d }: { d: DatasetItem }) {
  const desc = datasetDescriptives(d);
  const [sort, setSort] = useState<{ col: string; dir: 1 | -1 } | null>(null);
  const setScale = (name: string, key: 'min' | 'max', v: number | undefined) => {
    const cur = { ...d.scale[name] };
    if (v === undefined) delete cur[key];
    else cur[key] = v;
    useApp.getState().updateDataset(d.id, { scale: { ...d.scale, [name]: cur } });
  };
  const cols: [string, string][] = [
    ['index', 'No.'],
    ['name', 'Name'],
    ['missing', 'Missing'],
    ['mean', 'Mean'],
    ['median', 'Median'],
    ['scaleMin', 'Scale min'],
    ['scaleMax', 'Scale max'],
    ['observedMin', 'Observed min'],
    ['observedMax', 'Observed max'],
    ['sd', 'Standard deviation'],
    ['excessKurtosis', 'Excess kurtosis'],
    ['skewness', 'Skewness'],
    ['cvmStatistic', 'Cramér-von Mises test statistic'],
    ['cvmPValue', 'Cramér-von Mises p value'],
  ];
  const rows = [...desc];
  if (sort)
    rows.sort((a, b) => {
      const va = (a as unknown as Record<string, number | string>)[sort.col];
      const vb = (b as unknown as Record<string, number | string>)[sort.col];
      if (typeof va === 'string' || typeof vb === 'string') return String(va).localeCompare(String(vb)) * sort.dir;
      return ((Number.isNaN(va) ? Infinity : va) - (Number.isNaN(vb) ? Infinity : vb)) * sort.dir;
    });
  const clickSort = (col: string) => {
    if (col === 'scaleMin' || col === 'scaleMax') return;
    setSort((s) => (s?.col === col ? (s.dir === 1 ? { col, dir: -1 } : null) : { col, dir: 1 }));
  };
  return (
    <div className="scroll" style={{ padding: 12 }}>
      <table className="grid">
        <thead>
          <tr>
            {cols.map(([k, label]) => (
              <th key={k} className={k === 'scaleMin' || k === 'scaleMax' ? '' : 'sortable'} onClick={() => clickSort(k)} style={k === 'name' ? { textAlign: 'left' } : undefined}>
                {label}
                {sort?.col === k ? (sort.dir === 1 ? ' ▲' : ' ▼') : ''}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((x) => (
            <tr key={x.name}>
              <td>{x.index + 1}</td>
              <th>{x.name}</th>
              <td className={x.missing ? 'mid' : ''}>{x.missing}</td>
              <td>{fmt(x.mean)}</td>
              <td>{fmt(x.median)}</td>
              <td className="edit">
                <ScaleInput value={d.scale[x.name]?.min} observed={x.observedMin} onCommit={(v) => setScale(x.name, 'min', v)} />
              </td>
              <td className="edit">
                <ScaleInput value={d.scale[x.name]?.max} observed={x.observedMax} onCommit={(v) => setScale(x.name, 'max', v)} />
              </td>
              <td>{fmt(x.observedMin)}</td>
              <td>{fmt(x.observedMax)}</td>
              <td>{fmt(x.sd)}</td>
              <td>{fmt(x.excessKurtosis)}</td>
              <td>{fmt(x.skewness)}</td>
              <td>{fmt(x.cvmStatistic)}</td>
              <td>{fmt(x.cvmPValue)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="faint" style={{ fontSize: 11.5 }}>
        Click a column header to sort. Scale min/max default to the observed values and can be edited (used by the importance-performance map analysis).
      </p>
    </div>
  );
}

function RawTab({ p }: { p: ParsedDataset }) {
  const [limit, setLimit] = useState(PAGE);
  const n = Math.min(limit, p.n);
  return (
    <div className="scroll" style={{ padding: 12 }}>
      <table className="grid">
        <thead>
          <tr>
            <th>#</th>
            {p.names.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {Array.from({ length: n }, (_, r) => (
            <tr key={r}>
              <th>{r + 1}</th>
              {p.columns.map((col, k) => {
                const v = col[r];
                return (
                  <td key={k} className={Number.isNaN(v) ? 'mid' : ''} title={Number.isNaN(v) ? 'Missing' : undefined}>
                    {Number.isNaN(v) ? '' : Number.isInteger(v) ? v : v.toFixed(3)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {p.n > n && (
        <div className="row" style={{ marginTop: 8 }}>
          <span className="muted">
            Showing {n} of {p.n} rows.
          </span>
          <button type="button" className="btn" onClick={() => setLimit((l) => l + 1000)}>
            Show more
          </button>
          <button type="button" className="btn" onClick={() => setLimit(p.n)}>
            Show all
          </button>
        </div>
      )}
    </div>
  );
}

function CorrTab({ d, p }: { d: DatasetItem; p: ParsedDataset }) {
  const t = useMemo(() => correlationTable(d, p), [d, p]);
  return (
    <div className="scroll" style={{ padding: 12 }}>
      <div className="row" style={{ marginBottom: 8 }}>
        <span className="muted">Pearson correlations, pairwise complete observations.</span>
        <span className="spacer" />
        <button type="button" className="btn" onClick={() => void navigator.clipboard?.writeText(tableToTsv(t, 3)).then(() => useApp.getState().showToast('Correlations copied'))}>
          <Copy /> Copy
        </button>
        <button type="button" className="btn" onClick={(e) => exportMenu(e.currentTarget, t)}>
          <Download /> Export
        </button>
      </div>
      <table className="grid">
        <thead>
          <tr>
            <th />
            {t.cols.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {t.rows.map((r, i) => (
            <tr key={r}>
              <th>{r}</th>
              {t.data[i].map((v, j) => {
                const x = typeof v === 'number' ? v : NaN;
                const a = Number.isFinite(x) && i !== j ? Math.min(1, Math.abs(x)) : 0;
                return (
                  <td key={j} style={a ? { background: `color-mix(in srgb, ${x > 0 ? 'var(--primary)' : 'var(--accent)'} ${Math.round(a * 45)}%, var(--surface))` } : undefined}>
                    {fmt(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function GroupsTab({ d }: { d: DatasetItem }) {
  const sizes = d.groups.map((g) => {
    try {
      return groupRows(d, g).filter(Boolean).length;
    } catch {
      return NaN;
    }
  });
  return (
    <div className="scroll" style={{ padding: 12 }}>
      <div className="row" style={{ marginBottom: 10 }}>
        <span className="muted">Data groups are used by multigroup procedures (bootstrap MGA, permutation, MICOM).</span>
        <span className="spacer" />
        <button type="button" className="btn primary" onClick={() => useApp.getState().openDialog({ kind: 'group', datasetId: d.id })}>
          <Plus /> Add data groups
        </button>
      </div>
      {d.groups.length === 0 ? (
        <p className="faint">No data groups yet.</p>
      ) : (
        <table className="grid">
          <thead>
            <tr>
              <th>Group</th>
              <th style={{ textAlign: 'left' }}>Definition</th>
              <th>Observations</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {d.groups.map((g, i) => (
              <tr key={g.id}>
                <th>{g.name}</th>
                <td className="text mono">{g.kind === 'variable' ? `${g.column} = ${g.value}` : g.rule}</td>
                <td>{Number.isNaN(sizes[i]) ? 'invalid' : sizes[i]}</td>
                <td>
                  <button
                    type="button"
                    className="tb-btn"
                    title="Delete group"
                    onClick={() => useApp.getState().updateDataset(d.id, { groups: d.groups.filter((x) => x.id !== g.id) })}
                  >
                    <Trash2 />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

export function DataView({ datasetId }: { datasetId: string }) {
  const d = useApp((s) => findDataset(s.projects, datasetId)?.dataset);
  const projectId = useApp((s) => findDataset(s.projects, datasetId)?.project.id);
  const [sub, setSub] = useState<Sub>('indicators');
  if (!d) return <div className="welcome">This dataset no longer exists.</div>;
  let parsed: ParsedDataset | null = null;
  let error = '';
  try {
    parsed = parsedDataset(d);
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
  }
  const setSettings = (patch: Partial<DatasetItem['settings']>) => useApp.getState().updateDataset(d.id, { settings: { ...d.settings, ...patch } });
  const missingCells = parsed ? parsed.missing.reduce((a, b) => a + b, 0) : 0;
  const nonNumeric = parsed ? parsed.nonNumeric.reduce((a, b) => a + b, 0) : 0;

  return (
    <div className="data-view">
      <ToolbarPortal>
        <button type="button" className="tb-btn" onClick={() => newModel(projectId, d.id)} title="Create a model that uses this dataset">
          <Network /> New model
        </button>
        <button type="button" className="tb-btn" onClick={() => useApp.getState().openDialog({ kind: 'group', datasetId: d.id })}>
          <Users /> Add data groups
        </button>
        <span className="tb-sep" />
        <button type="button" className="tb-btn" disabled={!parsed} onClick={(e) => exportMenu(e.currentTarget, descriptivesTable(d))}>
          <Download /> Export descriptives
        </button>
      </ToolbarPortal>
      <div className="data-settings">
        <label className="lbl">
          Delimiter
          <select
            className="select"
            value={d.settings.delimiter}
            disabled={d.source.kind === 'grid'}
            onChange={(e) => setSettings({ delimiter: e.target.value as Delimiter })}
          >
            {DELIMS.map(([v, l]) => (
              <option key={l} value={v}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <label className="lbl">
          Decimal separator
          <select className="select" value={d.settings.decimalSeparator} onChange={(e) => setSettings({ decimalSeparator: e.target.value as '.' | ',' })}>
            <option value=".">Point (.)</option>
            <option value=",">Comma (,)</option>
          </select>
        </label>
        <label className="lbl">
          Missing value marker
          <input
            key={d.settings.missingMarker}
            className="input"
            style={{ width: 120 }}
            defaultValue={d.settings.missingMarker}
            placeholder="empty cells"
            onBlur={(e) => e.currentTarget.value.trim() !== d.settings.missingMarker && setSettings({ missingMarker: e.currentTarget.value.trim() })}
            onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
          />
        </label>
        <label className="check" style={{ marginBottom: 6 }}>
          <input type="checkbox" checked={d.settings.hasHeader} onChange={(e) => setSettings({ hasHeader: e.target.checked })} /> First row holds variable names
        </label>
        <span className="spacer" />
        <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
          {parsed ? (
            <>
              {d.fileName} · {parsed.n} observations · {parsed.names.length} variables · {missingCells} missing cells
              {nonNumeric > 0 && ` · ${nonNumeric} non-numeric cells (treated as missing)`}
            </>
          ) : (
            <span style={{ color: 'var(--bad-fg)' }}>{error}</span>
          )}
        </div>
      </div>
      <div className="subtabs" role="tablist">
        {(
          [
            ['indicators', 'Indicators'],
            ['raw', 'Raw data'],
            ['corr', 'Indicator correlations'],
            ['groups', `Data groups (${d.groups.length})`],
          ] as [Sub, string][]
        ).map(([id, label]) => (
          <button key={id} type="button" role="tab" className={`subtab ${sub === id ? 'active' : ''}`} onClick={() => setSub(id)}>
            {label}
          </button>
        ))}
      </div>
      {parsed && sub === 'indicators' && <IndicatorsTab d={d} />}
      {parsed && sub === 'raw' && <RawTab p={parsed} />}
      {parsed && sub === 'corr' && <CorrTab d={d} p={parsed} />}
      {parsed && sub === 'groups' && <GroupsTab d={d} />}
    </div>
  );
}
