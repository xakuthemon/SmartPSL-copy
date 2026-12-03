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
