import { isTermUI, type ModelContent, type ModelItem, type UIConstruct } from '../../state/types';
import { uid } from '../../util/id';

export function uniqueConstructName(base: string, existing: string[]): string {
  if (!existing.includes(base)) return base;
  const stem = base.replace(/\s+\d+$/, '');
  let i = 2;
  while (existing.includes(`${stem} ${i}`)) i++;
  return `${stem} ${i}`;
}

/** Remove selected constructs (with their paths), paths, comments and indicators (`constructId::indicator`). */
export function deleteElements<T extends ModelContent>(m: T, ids: ReadonlySet<string>): T {
  const removeInd = new Map<string, Set<string>>();
  for (const id of ids) {
    const k = id.indexOf('::');
    if (k > 0) {
      const cid = id.slice(0, k);
      if (!removeInd.has(cid)) removeInd.set(cid, new Set());
      removeInd.get(cid)!.add(id.slice(k + 2));
    }
  }
  // effect terms lose their meaning when one of their constructs goes: remove them as well
  const removed = new Set(m.constructs.filter((c) => ids.has(c.id)).map((c) => c.id));
  const constructs = m.constructs
    .filter((c) => !removed.has(c.id) && !(isTermUI(c) && (c.factors ?? []).some((f) => removed.has(f))))
    .map((c) => (removeInd.has(c.id) ? { ...c, indicators: c.indicators.filter((i) => !removeInd.get(c.id)!.has(i)) } : c))
    .map((c) => (c.factors?.some((f) => removed.has(f)) ? { ...c, factors: c.factors.filter((f) => !removed.has(f)) } : c));
  const alive = new Set(constructs.map((c) => c.id));
  return {
    ...m,
    constructs,
    paths: m.paths.filter((p) => !ids.has(p.id) && alive.has(p.from) && alive.has(p.to)),
    notes: m.notes.filter((n) => !ids.has(n.id)),
  };
}

export function copyElements(m: ModelContent, ids: ReadonlySet<string>): ModelContent | null {
  const constructs = m.constructs.filter((c) => ids.has(c.id));
  const inSel = new Set(constructs.map((c) => c.id));
  const paths = m.paths.filter((p) => inSel.has(p.from) && inSel.has(p.to));
  const notes = m.notes.filter((n) => ids.has(n.id));
  if (!constructs.length && !notes.length) return null;
  return JSON.parse(JSON.stringify({ constructs, paths, notes }));
}

export function pasteElements(m: ModelItem, clip: ModelContent, offset: number): { model: ModelItem; ids: string[] } {
  const idMap = new Map<string, string>();
  const names = m.constructs.map((c) => c.name);
  const constructs: UIConstruct[] = clip.constructs.map((c) => {
    const id = uid('c');
    idMap.set(c.id, id);
    const name = uniqueConstructName(c.name, names);
    names.push(name);
    return { ...c, id, name, x: c.x + offset, y: c.y + offset };
  });
  // constituents / lower-order constructs: copied ones get their new id, others must exist in the target model
  const existing = new Set(m.constructs.map((c) => c.id));
  for (const c of constructs) if (c.factors) c.factors = c.factors.map((f) => idMap.get(f) ?? f).filter((f) => idMap.has(f) || existing.has(f) || constructs.some((x) => x.id === f));
  const paths = clip.paths.map((p) => ({ id: uid('p'), from: idMap.get(p.from)!, to: idMap.get(p.to)! }));
  const notes = clip.notes.map((n) => ({ ...n, id: uid('n'), x: n.x + offset, y: n.y + offset }));
  return {
    model: { ...m, constructs: [...m.constructs, ...constructs], paths: [...m.paths, ...paths], notes: [...m.notes, ...notes] },
    ids: [...constructs.map((c) => c.id), ...notes.map((n) => n.id)],
  };
}

/** Add a structural path after checking that the model stays recursive. */
export function addPath(m: ModelItem, from: string, to: string): { model?: ModelItem; error?: string } {
  if (from === to) return { error: 'A construct cannot have a path to itself.' };
  if (m.paths.some((p) => p.from === from && p.to === to)) return { error: 'This path already exists.' };
  if (m.paths.some((p) => p.from === to && p.to === from)) return { error: 'The opposite path already exists. PLS-SEM path models must be recursive.' };
  // would `from` become reachable from `to`?
  const succ = new Map<string, string[]>();
  m.paths.forEach((p) => succ.set(p.from, [...(succ.get(p.from) ?? []), p.to]));
  const stack = [to];
  const seen = new Set<string>();
  while (stack.length) {
    const x = stack.pop()!;
    if (x === from) return { error: 'This path would create a feedback loop. PLS-SEM path models must be recursive (no cycles).' };
    if (seen.has(x)) continue;
    seen.add(x);
    stack.push(...(succ.get(x) ?? []));
  }
  return { model: { ...m, paths: [...m.paths, { id: uid('p'), from, to }] } };
}

export function addIndicators(m: ModelItem, constructId: string, names: string[]): { model: ModelItem; added: string[] } {
  const c = m.constructs.find((x) => x.id === constructId);
  if (!c) return { model: m, added: [] };
  const added = names.filter((n) => !c.indicators.includes(n));
  return { model: { ...m, constructs: m.constructs.map((x) => (x.id === constructId ? { ...x, indicators: [...x.indicators, ...added] } : x)) }, added };
}

export function reversePath(m: ModelItem, pathId: string): { model?: ModelItem; error?: string } {
  const p = m.paths.find((x) => x.id === pathId);
  if (!p) return {};
  const without = { ...m, paths: m.paths.filter((x) => x.id !== pathId) };
  return addPath(without, p.to, p.from);
}
