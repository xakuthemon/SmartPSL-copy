/** Point where the ray from the shape centre towards (px, py) leaves an ellipse / rectangle. */
export function ellipseBorder(cx: number, cy: number, a: number, b: number, px: number, py: number): { x: number; y: number } {
  const dx = px - cx;
  const dy = py - cy;
  if (dx === 0 && dy === 0) return { x: cx, y: cy };
  const t = 1 / Math.sqrt((dx * dx) / (a * a) + (dy * dy) / (b * b));
  return { x: cx + t * dx, y: cy + t * dy };
}

export function rectBorder(cx: number, cy: number, hw: number, hh: number, px: number, py: number): { x: number; y: number } {
  const dx = px - cx;
  const dy = py - cy;
  if (dx === 0 && dy === 0) return { x: cx, y: cy };
  const t = Math.min(dx !== 0 ? hw / Math.abs(dx) : Infinity, dy !== 0 ? hh / Math.abs(dy) : Infinity);
  return { x: cx + t * dx, y: cy + t * dy };
}

/** Pill shape (rectangle with semicircular ends): the ray exit point. */
export function roundRectBorder(cx: number, cy: number, hw: number, hh: number, px: number, py: number): { x: number; y: number } {
  const r = Math.min(hw, hh);
  const p = rectBorder(cx, cy, hw, hh, px, py);
  const inner = hw - r;
  if (Math.abs(p.x - cx) <= inner) return p;
  // the exit lies on one of the end caps: intersect the ray with the circle of that cap
  const ccx = cx + Math.sign(p.x - cx) * inner;
  const dx = px - cx;
  const dy = py - cy;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const ox = cx - ccx;
  const b = ox * ux;
  const c = ox * ox - r * r;
  const t = -b + Math.sqrt(Math.max(0, b * b - c));
  return { x: cx + t * ux, y: cy + t * uy };
}
