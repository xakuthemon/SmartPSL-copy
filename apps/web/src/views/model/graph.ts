import type { Edge, Node } from '@xyflow/react';
import type { DiagramOverlay } from '@latentis/engine';
import { isTermUI, type DisplayOptions, type ModelContent, type UIConstruct } from '../../state/types';
import { indicatorOffset } from './layout';

export type ConstructData = { c: UIConstruct; value: string | null; /** Term label, e.g. "SAT × TRUST". */ detail?: string };
export type IndicatorData = { name: string; constructId: string };
export type NoteData = { text: string; editable: boolean; onCommit?: (id: string, text: string) => void };
export type EdgeData = { kind: 'path' | 'outer' | 'hoc'; label: string | null; width: number; tone: '' | 'sig' | 'nonsig' };

export type ConstructNodeT = Node<ConstructData, 'construct'>;
export type TermNodeT = Node<ConstructData, 'term'>;
export type IndicatorNodeT = Node<IndicatorData, 'indicator'>;
export type NoteNodeT = Node<NoteData, 'note'>;
export type FlowNode = ConstructNodeT | TermNodeT | IndicatorNodeT | NoteNodeT;
export type FlowEdge = Edge<EdgeData, 'floating'>;

/** Results shown on the diagram. `inference` = t and p values are available (resampling report). */
export interface OverlayCtx {
  ov: DiagramOverlay;
  alpha: number;
  inference: boolean;
}

const f3 = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? null : v.toFixed(3));

export function constructValue(c: UIConstruct, ctx: OverlayCtx | null, d: DisplayOptions): string | null {
  if (!ctx || d.constructs === 'none') return null;
  return f3(ctx.ov.constructs[c.name]?.[d.constructs]);
}

export function pathLabel(v: Record<string, number> | undefined, mode: DisplayOptions['paths'], inference: boolean): string | null {
  if (!v || mode === 'none') return null;
  const c = f3(v.coef);
  if (!inference || mode === 'coef') return c;
  if (mode === 't') return f3(v.t);
  if (mode === 'p') return f3(v.p);
  if (mode === 'coef_p') return c && `${c} (${f3(v.p) ?? '–'})`;
  return c && `${c} (${f3(v.t) ?? '–'})`;
}

function outerLabel(v: Record<string, number> | undefined, mode: DisplayOptions['outer'], reflective: boolean, inference: boolean): { label: string | null; size: number; p?: number } {
  if (!v || mode === 'none') return { label: null, size: 0 };
  const est = reflective ? v.loading : v.weight;
  const t = reflective ? v.tLoading : v.tWeight;
  const p = reflective ? v.pLoading : v.pWeight;
  const size = Math.abs(mode === 'weight' ? v.weight : mode === 'loading' ? v.loading : est) || 0;
  if (mode === 'loading') return { label: f3(v.loading), size, p: reflective ? p : undefined };
  if (mode === 'weight') return { label: f3(v.weight), size, p: reflective ? undefined : p };
  if (mode === 't' && inference) return { label: f3(t), size, p };
  if (mode === 'p' && inference) return { label: f3(p), size, p };
  return { label: f3(est), size, p };
}

const tone = (p: number | undefined, ctx: OverlayCtx | null): EdgeData['tone'] =>
  ctx?.inference && p !== undefined && Number.isFinite(p) ? (p < ctx.alpha ? 'sig' : 'nonsig') : '';

/** Build React Flow nodes and edges. Indicators are child nodes placed around their construct. */
export function buildGraph(
  m: ModelContent,
  d: DisplayOptions,
  ctx: OverlayCtx | null,
  sel: ReadonlySet<string>,
  editable: boolean,
  onNoteCommit?: (id: string, text: string) => void,
): { nodes: FlowNode[]; edges: FlowEdge[] } {
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  const byId = new Map(m.constructs.map((c) => [c.id, c]));
  for (const c of m.constructs) {
    if (isTermUI(c)) {
      const f = (c.factors ?? []).map((id) => byId.get(id)?.name ?? '?');
      nodes.push({
        id: c.id,
        type: 'term',
        position: { x: c.x, y: c.y },
        data: { c, value: null, detail: c.kind === 'quadratic' ? `${f[0] ?? '?'}²` : f.join(' × ') },
        selected: sel.has(c.id),
        draggable: editable,
        connectable: editable,
        selectable: editable,
      });
      continue;
    }
    nodes.push({
      id: c.id,
      type: 'construct',
      position: { x: c.x, y: c.y },
      data: { c, value: constructValue(c, ctx, d) },
      selected: sel.has(c.id),
      draggable: editable,
      connectable: editable,
      selectable: editable,
    });
    if (c.kind === 'hoc')
      for (const lid of c.factors ?? []) {
        const loc = byId.get(lid);
        if (!loc) continue;
        const reflective = c.mode === 'A';
        const key = reflective ? `${c.name} -> ${loc.name}` : `${loc.name} -> ${c.name}`;
        // repeated indicators: a path coefficient; two-stage: an outer loading / weight of the LOC score
        const pv = ctx?.ov.paths[key];
        const ov = ctx?.ov.outer[`${c.name}|${loc.name}`];
        const v = pv && (pv.t !== undefined || !ov) ? pv : pv && ov ? { ...pv, t: reflective ? ov.tLoading : ov.tWeight, p: reflective ? ov.pLoading : ov.pWeight } : pv;
        edges.push({
          id: `h::${c.id}::${lid}`,
          type: 'floating',
          source: reflective ? c.id : lid,
          target: reflective ? lid : c.id,
          selectable: false,
          data: {
            kind: 'hoc',
            label: pathLabel(v, d.paths, !!ctx?.inference),
            width: v && Number.isFinite(v.coef) ? 1.4 + 4 * Math.min(1, Math.abs(v.coef)) : 1.6,
            tone: tone(v?.p, ctx),
          },
        });
      }
    c.indicators.forEach((ind, i) => {
      const nid = `${c.id}::${ind}`;
      nodes.push({
        id: nid,
        type: 'indicator',
        parentId: c.id,
        position: indicatorOffset(c.side, i, c.indicators.length),
        data: { name: ind, constructId: c.id },
        draggable: false,
        connectable: false,
        selectable: editable,
        selected: sel.has(nid),
      });
      const o = outerLabel(ctx?.ov.outer[`${c.name}|${ind}`], d.outer, c.mode === 'A', !!ctx?.inference);
      edges.push({
        id: `o::${nid}`,
        type: 'floating',
        source: c.mode === 'A' ? c.id : nid,
        target: c.mode === 'A' ? nid : c.id,
        selectable: false,
        data: { kind: 'outer', label: o.label, width: ctx ? 1 + 2.2 * Math.min(1, o.size) : 1.3, tone: tone(o.p, ctx) },
      });
    });
  }
  for (const p of m.paths) {
    const a = byId.get(p.from);
    const b = byId.get(p.to);
    if (!a || !b) continue;
    const v = ctx?.ov.paths[`${a.name} -> ${b.name}`];
    edges.push({
      id: p.id,
      type: 'floating',
      source: p.from,
      target: p.to,
      selected: sel.has(p.id),
      selectable: editable,
      data: {
        kind: 'path',
        label: pathLabel(v, d.paths, !!ctx?.inference),
        width: v && Number.isFinite(v.coef) ? 1.4 + 5 * Math.min(1, Math.abs(v.coef)) : 1.7,
        tone: tone(v?.p, ctx),
      },
    });
  }
  for (const n of m.notes)
    nodes.push({
      id: n.id,
      type: 'note',
      position: { x: n.x, y: n.y },
      data: { text: n.text, editable, onCommit: onNoteCommit },
      selected: sel.has(n.id),
      draggable: editable,
      selectable: editable,
    });
  return { nodes, edges };
}
