import { useMemo, useState } from 'react';
import type { Cell, ResultTable, ThresholdRule } from '@latentis/engine';
import { fmt, thresholdClass } from '../../util/format';

export interface SortState {
  col: number; // -1 = row label
  dir: 1 | -1;
}

const ROW_PAGE = 300;

function cmp(a: Cell, b: Cell): number {
  const na = typeof a === 'number' && Number.isFinite(a);
  const nb = typeof b === 'number' && Number.isFinite(b);
  if (na && nb) return (a as number) - (b as number);
  if (na) return -1;
  if (nb) return 1;
  return String(a ?? '').localeCompare(String(b ?? ''), undefined, { numeric: true });
}

export function sortedOrder(t: ResultTable, sort: SortState | null): number[] {
  const idx = t.rows.map((_, i) => i);
  if (!sort) return idx;
  return idx.sort((i, j) => (sort.col < 0 ? t.rows[i].localeCompare(t.rows[j], undefined, { numeric: true }) : cmp(t.data[i][sort.col], t.data[j][sort.col])) * sort.dir);
}

/** Result table with threshold colouring, sortable columns and paging for long tables. */
export function ResultGrid({ t, decimals, alpha, sort, onSort }: { t: ResultTable; decimals: number; alpha: number; sort: SortState | null; onSort: (s: SortState | null) => void }) {
  const [limit, setLimit] = useState(ROW_PAGE);
  const order = useMemo(() => sortedOrder(t, sort), [t, sort]);
  const rules: (ThresholdRule | undefined)[] = Array.isArray(t.threshold) ? t.threshold : t.cols.map(() => t.threshold as ThresholdRule | undefined);
  const ints = new Set(t.integerCols ?? []);
  const click = (col: number) => onSort(sort?.col === col ? (sort.dir === 1 ? { col, dir: -1 } : null) : { col, dir: 1 });
  const arrow = (col: number) => (sort?.col === col ? (sort.dir === 1 ? ' ▲' : ' ▼') : '');
  const shown = order.slice(0, limit);
  return (
    <>
      <table className="grid">
        <thead>
          <tr>
            <th className="sortable" onClick={() => click(-1)} title="Sort">
              {t.corner ?? ''}
              {arrow(-1)}
            </th>
            {t.cols.map((c, j) => (
              <th key={j} className="sortable" onClick={() => click(j)} title="Sort">
                <span className={c.length > 24 ? 'th-label wrap' : 'th-label'}>
                  {c}
                  {arrow(j)}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {shown.map((i) => (
            <tr key={i}>
              <th>{t.rows[i]}</th>
              {t.data[i].map((v, j) => {
                const cls = typeof v === 'string' ? 'text' : thresholdClass(rules[j], v, alpha);
                return (
                  <td key={j} className={cls}>
                    {typeof v === 'number' && ints.has(j) && Number.isInteger(v) ? String(v) : fmt(v, decimals)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      {order.length > limit && (
        <div className="row" style={{ marginTop: 8 }}>
          <span className="muted">
            Showing {limit} of {order.length} rows.
          </span>
          <button type="button" className="btn" onClick={() => setLimit((l) => l + 1000)}>
            Show more
          </button>
          <button type="button" className="btn" onClick={() => setLimit(order.length)}>
            Show all
          </button>
        </div>
      )}
    </>
  );
}

/** Horizontal bar chart of one numeric column (negative values extend to the left of zero). */
export function BarChart({ t, col, decimals, order }: { t: ResultTable; col: number; decimals: number; order: number[] }) {
  const vals = order.map((i) => ({ label: t.rows[i], v: t.data[i][col] })).filter((x): x is { label: string; v: number } => typeof x.v === 'number' && Number.isFinite(x.v));
  if (!vals.length) return <p className="faint">No numeric values to chart.</p>;
  const max = Math.max(...vals.map((x) => Math.abs(x.v)), 1e-12);
  const hasNeg = vals.some((x) => x.v < 0);
  const zero = hasNeg ? 50 : 0;
  const span = hasNeg ? 50 : 100;
  return (
    <div className="bars" role="img" aria-label={`Bar chart of ${t.cols[col]}`}>
      {vals.slice(0, 400).map((x, k) => {
        const w = (Math.abs(x.v) / max) * span;
        return (
          <div className="bar-row" key={k}>
            <span className="lab" title={x.label}>
              {x.label}
            </span>
            <div className="bar-track">
              {hasNeg && <div className="bar-zero" style={{ left: `${zero}%` }} />}
              <div className={`bar-fill ${x.v < 0 ? 'neg' : ''}`} style={{ left: `${x.v < 0 ? zero - w : zero}%`, width: `${w}%` }} />
            </div>
            <span className="mono" style={{ fontSize: 11.5, textAlign: 'right' }}>
              {x.v.toFixed(decimals)}
            </span>
          </div>
        );
      })}
    </div>
  );
}
