import { EdgeLabelRenderer, useInternalNode, type EdgeProps, type InternalNode } from '@xyflow/react';
import type { FlowEdge } from './graph';
import { ellipseBorder, rectBorder, roundRectBorder } from './geometry';

function box(n: InternalNode) {
  const w = n.measured.width ?? 0;
  const h = n.measured.height ?? 0;
  return { x: n.internals.positionAbsolute.x + w / 2, y: n.internals.positionAbsolute.y + h / 2, w, h };
}

function border(n: InternalNode, toward: { x: number; y: number }) {
  const b = box(n);
  if (n.type === 'term') return roundRectBorder(b.x, b.y, b.w / 2, b.h / 2, toward.x, toward.y);
  return n.type === 'construct' ? ellipseBorder(b.x, b.y, b.w / 2, b.h / 2, toward.x, toward.y) : rectBorder(b.x, b.y, b.w / 2, b.h / 2, toward.x, toward.y);
}

/** Straight arrow between the shape borders (ellipse or rectangle), with its own arrowhead. */
export function FloatingEdge({ source, target, data, selected }: EdgeProps<FlowEdge>) {
  const s = useInternalNode(source);
  const t = useInternalNode(target);
  if (!s || !t || !s.measured.width || !t.measured.width) return null;
  const a = border(s, box(t));
  const b = border(t, box(s));
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 1) return null;
  const ux = dx / len;
  const uy = dy / len;
  const w = data?.width ?? 1.5;
  const L = 7 + w * 1.8;
  const H = 3.5 + w * 1.1;
  const bx = b.x - ux * L;
  const by = b.y - uy * L;
  const lineEnd = { x: b.x - ux * L * 0.8, y: b.y - uy * L * 0.8 };
  const cls = `${data?.kind ?? ''} ${selected ? 'selected' : (data?.tone ?? '')}`;
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  return (
    <>
      <path className={`edge-line ${cls}`} d={`M${a.x},${a.y} L${lineEnd.x},${lineEnd.y}`} style={{ strokeWidth: w }} />
      <path className={`edge-arrow ${cls}`} d={`M${b.x},${b.y} L${bx - uy * H},${by + ux * H} L${bx + uy * H},${by - ux * H} Z`} />
      <path d={`M${a.x},${a.y} L${b.x},${b.y}`} fill="none" stroke="transparent" strokeWidth={14} />
      {data?.label && (
        <EdgeLabelRenderer>
          <div className={`edge-label ${data.kind} ${data.tone} nodrag nopan`} style={{ transform: `translate(-50%, -50%) translate(${mx}px, ${my}px)` }}>
            {data.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}
