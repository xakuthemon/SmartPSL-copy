import type { IndicatorSide, ModelContent, UIConstruct } from '../../state/types';

export const CW = 112;
export const CH = 66;
export const IW = 70;
export const IH = 26;
const GAP_V = 8;
const GAP_H = 10;
const DIST_X = 48;
const DIST_Y = 40;

/** Indicator position relative to its construct's top-left corner. */
export function indicatorOffset(side: IndicatorSide, i: number, m: number): { x: number; y: number } {
  if (side === 'left' || side === 'right') {
    const total = m * IH + (m - 1) * GAP_V;
    const y = CH / 2 - total / 2 + i * (IH + GAP_V);
    return { x: side === 'left' ? -(DIST_X + IW) : CW + DIST_X, y };
  }
  const total = m * IW + (m - 1) * GAP_H;
  const x = CW / 2 - total / 2 + i * (IW + GAP_H);
  return { x, y: side === 'top' ? -(DIST_Y + IH) : CH + DIST_Y };
}

/** Layered auto-layout: exogenous constructs left, successors to the right by causal depth. */
export function autoLayout(m: ModelContent): ModelContent {
  const depth = new Map<string, number>();
  const preds = (id: string) => m.paths.filter((p) => p.to === id).map((p) => p.from);
  const visit = (id: string, stack: Set<string>): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (stack.has(id)) return 0;
    stack.add(id);
    const d = Math.max(-1, ...preds(id).map((p) => visit(p, stack))) + 1;
    depth.set(id, d);
    return d;
  };
  m.constructs.forEach((c) => visit(c.id, new Set()));
  const layers = new Map<number, UIConstruct[]>();
  m.constructs.forEach((c) => {
    const d = depth.get(c.id) ?? 0;
    layers.set(d, [...(layers.get(d) ?? []), c]);
  });
  const maxD = Math.max(0, ...layers.keys());
  const pos = new Map<string, { x: number; y: number; side: IndicatorSide }>();
  for (const [d, cs] of layers) {
    // keep the current vertical order within a layer
    cs.sort((a, b) => a.y - b.y);
    const heights = cs.map((c) => Math.max(CH, c.indicators.length * (IH + GAP_V)) + 70);
    const total = heights.reduce((a, b) => a + b, 0);
    let y = -total / 2;
    cs.forEach((c, i) => {
      const side: IndicatorSide = d === 0 ? 'left' : d === maxD ? 'right' : i % 2 === 0 ? 'top' : 'bottom';
      pos.set(c.id, { x: 200 + d * 300, y: 300 + y + heights[i] / 2 - CH / 2, side });
      y += heights[i];
    });
  }
  return { ...m, constructs: m.constructs.map((c) => ({ ...c, ...pos.get(c.id)! })) };
}

export type AlignMode = 'left' | 'center' | 'right' | 'top' | 'middle' | 'bottom';

export function align(cs: UIConstruct[], mode: AlignMode): Map<string, { x: number; y: number }> {
  const out = new Map<string, { x: number; y: number }>();
  if (cs.length < 2) return out;
  const xs = cs.map((c) => c.x);
  const ys = cs.map((c) => c.y);
  for (const c of cs) {
    let { x, y } = c;
    if (mode === 'left') x = Math.min(...xs);
    if (mode === 'right') x = Math.max(...xs);
    if (mode === 'center') x = xs.reduce((a, b) => a + b, 0) / xs.length;
    if (mode === 'top') y = Math.min(...ys);
    if (mode === 'bottom') y = Math.max(...ys);
    if (mode === 'middle') y = ys.reduce((a, b) => a + b, 0) / ys.length;
    out.set(c.id, { x, y });
  }
  return out;
}

export function distribute(cs: UIConstruct[], axis: 'horizontal' | 'vertical'): Map<string, { x: number; y: number }> {
  const out = new Map<string, { x: number; y: number }>();
  if (cs.length < 3) return out;
  const key = axis === 'horizontal' ? 'x' : 'y';
  const sorted = [...cs].sort((a, b) => a[key] - b[key]);
  const first = sorted[0][key];
  const step = (sorted[sorted.length - 1][key] - first) / (sorted.length - 1);
  sorted.forEach((c, i) => out.set(c.id, { x: key === 'x' ? first + i * step : c.x, y: key === 'y' ? first + i * step : c.y }));
  return out;
}

/** Suggest a construct name from dropped indicators (common prefix before "_" / digits). */
export function suggestName(indicators: string[], existing: string[]): string {
  const stem = (s: string) => s.replace(/[_\-.\s]*\d+$/, '');
  const stems = [...new Set(indicators.map(stem))];
  let base = stems.length === 1 && stems[0] ? stems[0].toUpperCase() : 'Construct';
  if (base.length > 18) base = base.slice(0, 18);
  if (!existing.includes(base)) return base;
  let i = 2;
  while (existing.includes(`${base} ${i}`)) i++;
  return `${base} ${i}`;
}
