import { useState } from 'react';
import type { Histogram } from '@latentis/engine';

function HistogramChart({ h, decimals }: { h: Histogram; decimals: number }) {
  const W = 300;
  const H = 150;
  const pad = { l: 8, r: 8, t: 10, b: 30 };
  const maxC = Math.max(...h.counts, 1);
  const k = h.counts.length;
  const bw = (W - pad.l - pad.r) / k;
  const x = (v: number) => pad.l + ((v - h.min) / (h.max - h.min || 1)) * (W - pad.l - pad.r);
  const ox = Math.min(W - pad.r, Math.max(pad.l, x(h.original)));
  return (
    <figure className="hist" style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${h.barsLabel ?? 'Bootstrap distribution'} of ${h.label}`}>
        {h.counts.map((c, i) => {
          const bh = (c / maxC) * (H - pad.t - pad.b);
          return <rect key={i} className="hist-bar" x={pad.l + i * bw + 0.5} y={H - pad.b - bh} width={Math.max(0.5, bw - 1)} height={bh} />;
        })}
        <line className="hist-axis" x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} />
        <line className="hist-orig" x1={ox} x2={ox} y1={pad.t - 4} y2={H - pad.b} />
        <text x={pad.l} y={H - 12}>
          {h.min.toFixed(decimals)}
        </text>
        <text x={W - pad.r} y={H - 12} textAnchor="end">
          {h.max.toFixed(decimals)}
        </text>
        <text x={ox} y={H - 1} textAnchor="middle" style={{ fill: 'var(--accent)' }}>
          {h.original.toFixed(decimals)}
        </text>
      </svg>
      <figcaption className="mono" style={{ fontSize: 11.5, textAlign: 'center' }} title={h.label}>
        {h.label}
      </figcaption>
    </figure>
  );
}

export function Histograms({ items, decimals }: { items: Histogram[]; decimals: number }) {
  const groups = [...new Set(items.map((h) => h.group))];
  const [group, setGroup] = useState(groups[0] ?? '');
  const shown = items.filter((h) => h.group === group);
  return (
    <div className="table-wrap">
      <div className="row" style={{ marginBottom: 10 }}>
        <span className="muted">Statistic</span>
        <select className="select" value={group} onChange={(e) => setGroup(e.target.value)}>
          {groups.map((g) => (
            <option key={g} value={g}>
              {g}
            </option>
          ))}
        </select>
        <span className="legend">
          <span>
            <span className="sw" style={{ background: 'var(--primary)' }} />
            {shown[0]?.barsLabel ?? 'bootstrap distribution'}
          </span>
          <span>
            <span className="sw" style={{ background: 'var(--accent)' }} />
            {shown[0]?.lineLabel ?? 'original estimate'}
          </span>
        </span>
      </div>
      <div className="hist-grid">
        {shown.map((h) => (
          <HistogramChart key={h.label} h={h} decimals={decimals} />
        ))}
      </div>
    </div>
  );
}
