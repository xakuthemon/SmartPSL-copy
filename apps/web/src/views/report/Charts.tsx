import { useMemo, useState, type MouseEvent } from 'react';
import type { IpmaMap, IpmaPoint, NcaPlot, NcaPlots, SimpleSlope } from '@latentis/engine';

/** Round tick positions covering [lo, hi]. */
function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function niceDomain(lo: number, hi: number, padFrac = 0.08): [number, number] {
  if (!(hi > lo)) return [lo - 1, hi + 1];
  const pad = (hi - lo) * padFrac;
  const t = niceTicks(lo - pad, hi + pad);
  const step = t.length > 1 ? t[1] - t[0] : 1;
  return [Math.min(t[0], Math.floor((lo - pad) / step) * step), Math.max(t[t.length - 1], Math.ceil((hi + pad) / step) * step)];
}

/** Spread label y positions so that neighbours keep at least `gap` px apart. */
function spread(ys: number[], gap: number): number[] {
  const order = ys.map((y, i) => [y, i] as const).sort((a, b) => a[0] - b[0]);
  const out = [...ys];
  let prev = -Infinity;
  for (const [y, i] of order) {
    const v = Math.max(y, prev + gap);
    out[i] = v;
    prev = v;
  }
  return out;
}

interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}
const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/**
 * Greedy label placement: each label takes the first of four positions around its point that
 * stays inside the plot and clears every point and every label placed before it; labels that do
 * not fit are dropped (the tooltip still names the point).
 */
function placeLabels(pts: { x: number; y: number; text: string }[], plot: Box, reserved: Box[]): ({ x: number; y: number; anchor: 'start' | 'end' } | null)[] {
  const taken: Box[] = [...reserved, ...pts.map((p) => ({ x0: p.x - 6, y0: p.y - 6, x1: p.x + 6, y1: p.y + 6 }))];
  const spots: [number, number, 'start' | 'end'][] = [
    [9, -6, 'start'],
    [9, 14, 'start'],
    [-9, -6, 'end'],
    [-9, 14, 'end'],
  ];
  return pts.map((p) => {
    const w = p.text.length * 6.3 + 2;
    for (const [dx, dy, anchor] of spots) {
      const x = p.x + dx;
      const y = p.y + dy;
      const box = { x0: anchor === 'start' ? x : x - w, x1: anchor === 'start' ? x + w : x, y0: y - 10, y1: y + 2 };
      if (box.x0 < plot.x0 || box.x1 > plot.x1 || box.y0 < plot.y0 || box.y1 > plot.y1) continue;
      if (taken.some((b) => overlaps(b, box))) continue;
      taken.push(box);
      return { x, y, anchor };
    }
    return null;
  });
}

const LEVELS = [
  { m: -1, label: 'Moderator at −1 SD', short: '−1 SD', cls: 'slope-1' },
  { m: 0, label: 'Moderator at mean', short: 'Mean', cls: 'slope-2' },
  { m: 1, label: 'Moderator at +1 SD', short: '+1 SD', cls: 'slope-3' },
] as const;

function SlopeChart({ s, decimals }: { s: SimpleSlope; decimals: number }) {
  const W = 640;
  const H = 360;
  const pad = { l: 56, r: 92, t: 16, b: 46 };
  const [hover, setHover] = useState<number | null>(null);
  const yAt = (x: number, m: number) => s.intercept + s.bM * m + (s.bX + s.bXM * m) * x;
  const ends = LEVELS.flatMap((l) => [yAt(-1, l.m), yAt(1, l.m)]);
  const [y0, y1] = niceDomain(Math.min(...ends), Math.max(...ends));
  const px = (x: number) => pad.l + ((x + 1) / 2) * (W - pad.l - pad.r);
  const py = (y: number) => H - pad.b - ((y - y0) / (y1 - y0)) * (H - pad.t - pad.b);
  const yTicks = niceTicks(y0, y1);
  const xTicks = [-1, -0.5, 0, 0.5, 1];
  const labelY = spread(
    LEVELS.map((l) => py(yAt(1, l.m))),
    13,
  );
  const onMove = (e: MouseEvent<SVGRectElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = -1 + ((e.clientX - r.left) / r.width) * 2;
    setHover(Math.max(-1, Math.min(1, x)));
  };
  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Simple slopes of ${s.predictor} on ${s.target} at three levels of ${s.moderator}`} className="chart">
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line className="chart-grid" x1={pad.l} x2={W - pad.r} y1={py(v)} y2={py(v)} />
            <text x={pad.l - 6} y={py(v) + 4} textAnchor="end">
              {v.toFixed(Math.min(decimals, 3))}
            </text>
          </g>
        ))}
        <line className="chart-axis" x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} />
        {xTicks.map((v) => (
          <text key={`x${v}`} x={px(v)} y={H - pad.b + 16} textAnchor="middle">
            {v.toFixed(1)}
          </text>
        ))}
        <text className="chart-title" x={(pad.l + W - pad.r) / 2} y={H - 6} textAnchor="middle">
          {s.predictor} (standard deviations from the mean)
        </text>
        <text className="chart-title" transform={`translate(14 ${(pad.t + H - pad.b) / 2}) rotate(-90)`} textAnchor="middle">
          {s.target}
        </text>
        {LEVELS.map((l) => (
          <line key={l.cls} className={`slope-line ${l.cls}`} x1={px(-1)} x2={px(1)} y1={py(yAt(-1, l.m))} y2={py(yAt(1, l.m))} />
        ))}
        {LEVELS.map((l, i) => (
          <text key={`lab${l.cls}`} x={px(1) + 8} y={labelY[i] + 4}>
            {l.short}
          </text>
        ))}
        {hover !== null && (
          <g pointerEvents="none">
            <line className="chart-cross" x1={px(hover)} x2={px(hover)} y1={pad.t} y2={H - pad.b} />
            {LEVELS.map((l) => (
              <circle key={`h${l.cls}`} className={`slope-dot ${l.cls}`} cx={px(hover)} cy={py(yAt(hover, l.m))} r={4} />
            ))}
          </g>
        )}
        <rect x={pad.l} y={pad.t} width={W - pad.l - pad.r} height={H - pad.t - pad.b} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      {hover !== null && (
        <div className="chart-tip" style={{ left: `${(px(hover) / W) * 100}%` }}>
          <div className="mono">
            {s.predictor} = {hover.toFixed(2)} SD
          </div>
          {[...LEVELS].reverse().map((l) => (
            <div key={l.cls} className="row" style={{ gap: 6 }}>
              <span className={`sw ${l.cls}`} />
              <span>{l.label}</span>
              <span className="spacer" />
              <span className="mono">{yAt(hover, l.m).toFixed(decimals)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function SimpleSlopesView({ slopes, decimals }: { slopes: SimpleSlope[]; decimals: number }) {
  const [k, setK] = useState(0);
  const s = slopes[Math.min(k, slopes.length - 1)];
  if (!s) return <div className="welcome">The model has no two-way interaction term.</div>;
  return (
    <div className="table-wrap">
      <div className="row" style={{ marginBottom: 10, flexWrap: 'wrap' }}>
        {slopes.length > 1 && (
          <select className="select" value={k} onChange={(e) => setK(Number(e.target.value))} aria-label="Interaction term">
            {slopes.map((x, i) => (
              <option key={`${x.term}|${x.target}`} value={i}>
                {x.term} → {x.target}
              </option>
            ))}
          </select>
        )}
        <span className="legend">
          {LEVELS.map((l) => (
            <span key={l.cls}>
              <span className={`sw ${l.cls}`} />
              {l.label}
            </span>
          ))}
        </span>
      </div>
      <SlopeChart s={s} decimals={decimals} />
      <table className="grid" style={{ marginTop: 12 }}>
        <thead>
          <tr>
            <th style={{ textAlign: 'left' }}>{s.moderator}</th>
            <th>Simple slope of {s.predictor}</th>
            <th>Intercept</th>
          </tr>
        </thead>
        <tbody>
          {LEVELS.map((l) => (
            <tr key={l.cls}>
              <th>{l.label}</th>
              <td>{(s.bX + s.bXM * l.m).toFixed(decimals)}</td>
              <td>{(s.intercept + s.bM * l.m).toFixed(decimals)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted" style={{ fontSize: 12 }}>
        Predicted {s.target} (standardized) = a + β({s.predictor})·X + β({s.moderator})·M + β({s.term})·X·M with X and M in standard deviation units; slope at M = β(
        {s.predictor}) + β({s.term})·M. Coefficients: β({s.predictor}) = {s.bX.toFixed(decimals)}, β({s.moderator}) = {s.bM.toFixed(decimals)}, β(X·M) ={' '}
        {s.bXM.toFixed(decimals)}, a = {s.intercept.toFixed(decimals)}.
      </p>
    </div>
  );
}

function IpmaChart({ points, target, kind, decimals }: { points: IpmaPoint[]; target: string; kind: 'constructs' | 'indicators'; decimals: number }) {
  const W = 680;
  const H = 420;
  const pad = { l: 56, r: 24, t: 16, b: 46 };
  const [hover, setHover] = useState<number | null>(null);
  const imps = points.map((p) => p.importance);
  const perfs = points.map((p) => p.performance);
  const [xa, x1] = niceDomain(Math.min(0, ...imps), Math.max(...imps), 0.1);
  const x0 = Math.min(...imps) >= 0 ? 0 : xa;
  const [ya, yb] = niceDomain(Math.min(...perfs), Math.max(...perfs), 0.1);
  const y0 = Math.max(0, ya);
  const y1 = Math.min(100, yb);
  const px = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
  const py = (y: number) => H - pad.b - ((y - y0) / (y1 - y0 || 1)) * (H - pad.t - pad.b);
  const mImp = imps.reduce((a, b) => a + b, 0) / imps.length;
  const mPerf = perfs.reduce((a, b) => a + b, 0) / perfs.length;
  const hp = hover !== null ? points[hover] : null;
  const notes: Box[] = [
    { x0: px(mImp), y0: pad.t, x1: px(mImp) + 100, y1: pad.t + 13 },
    { x0: W - pad.r - 110, y0: py(mPerf) - 16, x1: W - pad.r, y1: py(mPerf) - 2 },
  ];
  // larger effects first: they keep their labels when space runs out
  const order = points.map((_, i) => i).sort((a, b) => points[b].importance - points[a].importance);
  const placedSorted = placeLabels(
    order.map((i) => ({ x: px(points[i].importance), y: py(points[i].performance), text: points[i].label })),
    { x0: pad.l, y0: pad.t, x1: W - pad.r, y1: H - pad.b },
    notes,
  );
  const placed: ReturnType<typeof placeLabels> = [];
  order.forEach((i, k) => (placed[i] = placedSorted[k]));
  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Importance-performance map of ${kind} for ${target}`} className="chart">
        {niceTicks(y0, y1).map((v) => (
          <g key={`y${v}`}>
            <line className="chart-grid" x1={pad.l} x2={W - pad.r} y1={py(v)} y2={py(v)} />
            <text x={pad.l - 6} y={py(v) + 4} textAnchor="end">
              {Number(v.toFixed(2))}
            </text>
          </g>
        ))}
        {niceTicks(x0, x1).map((v) => (
          <text key={`x${v}`} x={px(v)} y={H - pad.b + 16} textAnchor="middle">
            {Number(v.toFixed(3))}
          </text>
        ))}
        <line className="chart-axis" x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} />
        {x0 < 0 && <line className="chart-axis" x1={px(0)} x2={px(0)} y1={pad.t} y2={H - pad.b} />}
        <line className="chart-mean" x1={px(mImp)} x2={px(mImp)} y1={pad.t} y2={H - pad.b} />
        <line className="chart-mean" x1={pad.l} x2={W - pad.r} y1={py(mPerf)} y2={py(mPerf)} />
        <text className="chart-note" x={px(mImp) + 4} y={pad.t + 10}>
          mean importance
        </text>
        <text className="chart-note" x={W - pad.r - 4} y={py(mPerf) - 5} textAnchor="end">
          mean performance
        </text>
        <text className="chart-title" x={(pad.l + W - pad.r) / 2} y={H - 6} textAnchor="middle">
          Importance (unstandardized total effect on {target})
        </text>
        <text className="chart-title" transform={`translate(14 ${(pad.t + H - pad.b) / 2}) rotate(-90)`} textAnchor="middle">
          Performance (0–100)
        </text>
        {points.map((p, i) => (
          <g key={p.label} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
            <circle className="ipma-hit" cx={px(p.importance)} cy={py(p.performance)} r={12} />
            <circle className={`ipma-point ${hover === i ? 'on' : ''}`} cx={px(p.importance)} cy={py(p.performance)} r={5} />
            {placed[i] && (
              <text x={placed[i]!.x} y={placed[i]!.y} textAnchor={placed[i]!.anchor} className="ipma-label">
                {p.label}
              </text>
            )}
          </g>
        ))}
      </svg>
      {hp && (
        <div
          className="chart-tip"
          style={{ left: `${(px(hp.importance) / W) * 100}%`, top: `${(py(hp.performance) / H) * 100}%`, transform: px(hp.importance) > W * 0.6 ? 'translate(calc(-100% - 14px), -50%)' : 'translate(14px, -50%)' }}
        >
          <b>{hp.label}</b>
          <div className="row" style={{ gap: 6 }}>
            <span>Importance</span>
            <span className="spacer" />
            <span className="mono">{hp.importance.toFixed(decimals)}</span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <span>Performance</span>
            <span className="spacer" />
            <span className="mono">{hp.performance.toFixed(decimals)}</span>
          </div>
        </div>
      )}
    </div>
  );
}

export function IpmaMapView({ map, decimals }: { map: IpmaMap; decimals: number }) {
  const [kind, setKind] = useState<'constructs' | 'indicators'>('constructs');
  const points = useMemo(() => (kind === 'constructs' ? map.constructs : map.indicators), [kind, map]);
  return (
    <div className="table-wrap">
      <div className="row" style={{ marginBottom: 10 }}>
        <div className="seg" role="group" aria-label="Map level">
          <button type="button" className={kind === 'constructs' ? 'on' : ''} onClick={() => setKind('constructs')}>
            Constructs
          </button>
          <button type="button" className={kind === 'indicators' ? 'on' : ''} onClick={() => setKind('indicators')}>
            Indicators
          </button>
        </div>
        <span className="muted">Target construct: {map.target}</span>
      </div>
      {points.length ? <IpmaChart points={points} target={map.target} kind={kind} decimals={decimals} /> : <div className="welcome">No {kind} to show.</div>}
      <p className="muted" style={{ fontSize: 12 }}>
        Dashed lines mark the mean importance and mean performance of the {kind} shown. The values are listed in the IPMA tables of this report.
      </p>
    </div>
  );
}

/** CE-FDH step ceiling through the peers (x ascending): horizontal to the next peer's x, then up to its y; flat to the right edge of the scope. */
function ceStepPath(p: NcaPlot, px: (x: number) => number, py: (y: number) => number): string {
  const { x, y } = p.peers;
  if (!x.length) return '';
  let d = `M${px(x[0])},${py(y[0])}`;
  for (let k = 1; k < x.length; k++) d += ` H${px(x[k])} V${py(y[k])}`;
  return `${d} H${px(p.scope.xHigh)}`;
}

/** The CR-FDH line clipped to the scope rectangle (null when it does not cross it). */
function crSegment(p: NcaPlot): [number, number, number, number] | null {
  if (!p.cr) return null;
  const { slope: a, intercept: b } = p.cr;
  const s = p.scope;
  let lo = s.xLow;
  let hi = s.xHigh;
  if (a > 0) {
    lo = Math.max(lo, (s.yLow - b) / a);
    hi = Math.min(hi, (s.yHigh - b) / a);
  } else if (a < 0) {
    lo = Math.max(lo, (s.yHigh - b) / a);
    hi = Math.min(hi, (s.yLow - b) / a);
  } else if (b < s.yLow || b > s.yHigh) return null;
  return hi > lo ? [lo, b + a * lo, hi, b + a * hi] : null;
}

function NcaChart({ p, target, metric, decimals }: { p: NcaPlot; target: string; metric: string; decimals: number }) {
  const W = 640;
  const H = 420;
  const pad = { l: 58, r: 20, t: 16, b: 46 };
  const [hover, setHover] = useState<number | null>(null);
  const s = p.scope;
  const [x0, x1] = niceDomain(s.xLow, s.xHigh, 0.04);
  const [y0, y1] = niceDomain(s.yLow, s.yHigh, 0.04);
  const px = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
  const py = (y: number) => H - pad.b - ((y - y0) / (y1 - y0)) * (H - pad.t - pad.b);
  const cr = crSegment(p);
  const peers = new Set(p.peers.x.map((x, k) => `${x}|${p.peers.y[k]}`));
  const fmt = (v: number) => Number(v.toFixed(Math.min(decimals, 3)));
  const hx = hover !== null ? p.x[hover] : 0;
  const hy = hover !== null ? p.y[hover] : 0;
  return (
    <div className="chart-box">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`NCA scatter plot of ${target} against ${p.condition} with CE-FDH and CR-FDH ceiling lines`} className="chart">
        {niceTicks(y0, y1).map((v) => (
          <g key={`y${v}`}>
            <line className="chart-grid" x1={pad.l} x2={W - pad.r} y1={py(v)} y2={py(v)} />
            <text x={pad.l - 6} y={py(v) + 4} textAnchor="end">
              {fmt(v)}
            </text>
          </g>
        ))}
        {niceTicks(x0, x1).map((v) => (
          <text key={`x${v}`} x={px(v)} y={H - pad.b + 16} textAnchor="middle">
            {fmt(v)}
          </text>
        ))}
        <line className="chart-axis" x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} />
        <rect className="chart-scope" x={px(s.xLow)} y={py(s.yHigh)} width={px(s.xHigh) - px(s.xLow)} height={py(s.yLow) - py(s.yHigh)} />
        <text className="chart-title" x={(pad.l + W - pad.r) / 2} y={H - 6} textAnchor="middle">
          {p.condition} ({metric} scores)
        </text>
        <text className="chart-title" transform={`translate(14 ${(pad.t + H - pad.b) / 2}) rotate(-90)`} textAnchor="middle">
          {target} ({metric} scores)
        </text>
        {p.x.map((x, i) => (
          <circle key={i} className={`nca-point ${peers.has(`${x}|${p.y[i]}`) ? 'peer' : ''} ${hover === i ? 'on' : ''}`} cx={px(x)} cy={py(p.y[i])} r={4} />
        ))}
        <path className="nca-ce" d={ceStepPath(p, px, py)} />
        {cr && <line className="nca-cr" x1={px(cr[0])} y1={py(cr[1])} x2={px(cr[2])} y2={py(cr[3])} />}
        {p.x.map((x, i) => (
          <circle key={`h${i}`} className="ipma-hit" cx={px(x)} cy={py(p.y[i])} r={7} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)} />
        ))}
      </svg>
      {hover !== null && (
        <div
          className="chart-tip"
          style={{ left: `${(px(hx) / W) * 100}%`, top: `${(py(hy) / H) * 100}%`, transform: px(hx) > W * 0.6 ? 'translate(calc(-100% - 14px), -50%)' : 'translate(14px, -50%)' }}
        >
          <b>Case {hover + 1}</b>
          <div className="row" style={{ gap: 6 }}>
            <span>{p.condition}</span>
            <span className="spacer" />
            <span className="mono">{hx.toFixed(decimals)}</span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <span>{target}</span>
            <span className="spacer" />
            <span className="mono">{hy.toFixed(decimals)}</span>
          </div>
        </div>
      )}
    </div>
  );
}

export function NcaPlotsView({ nca, decimals }: { nca: NcaPlots; decimals: number }) {
  const [k, setK] = useState(0);
  const p = nca.plots[Math.min(k, nca.plots.length - 1)];
  if (!p) return <div className="welcome">No condition to show.</div>;
  return (
    <div className="table-wrap">
      <div className="row" style={{ marginBottom: 10, flexWrap: 'wrap', gap: 12 }}>
        {nca.plots.length <= 8 ? (
          <div className="seg" role="group" aria-label="Condition">
            {nca.plots.map((x, i) => (
              <button key={x.condition} type="button" className={i === k ? 'on' : ''} onClick={() => setK(i)}>
                {x.condition}
              </button>
            ))}
          </div>
        ) : (
          <select className="select" value={k} onChange={(e) => setK(Number(e.target.value))} aria-label="Condition">
            {nca.plots.map((x, i) => (
              <option key={x.condition} value={i}>
                {x.condition}
              </option>
            ))}
          </select>
        )}
        <span className="legend">
          <span>
            <span className="sw nca-ce" />
            CE-FDH (d = {Number.isFinite(p.dCe) ? p.dCe.toFixed(decimals) : '–'})
          </span>
          <span>
            <span className="sw nca-cr" />
            CR-FDH (d = {Number.isFinite(p.dCr) ? p.dCr.toFixed(decimals) : '–'})
          </span>
        </span>
      </div>
      <NcaChart p={p} target={nca.target} metric={nca.metric} decimals={decimals} />
      <p className="muted" style={{ fontSize: 12 }}>
        Each point is a case. The dotted rectangle is the scope (observed minimum and maximum of {p.condition} and {nca.target}); the empty area above the ceiling line is the ceiling
        zone, and d = ceiling zone / scope. Filled points are the CE-FDH peers. Values are listed in the tables of this report.
      </p>
    </div>
  );
}
