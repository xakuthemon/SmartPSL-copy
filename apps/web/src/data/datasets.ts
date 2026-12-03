import { describe as describeColumn, gridToDataset, parseDelimitedText, textToGrid, detectDelimiter, type IndicatorDescriptives, type ParsedDataset } from '@latentis/engine';
import type { DataGroup, DatasetItem } from '../state/types';

interface CacheEntry {
  key: string;
  parsed: ParsedDataset;
  descriptives?: IndicatorDescriptives[];
}
const cache = new Map<string, CacheEntry>();

function cacheKey(d: DatasetItem): string {
  const s = d.settings;
  const len = d.source.kind === 'text' ? d.source.text.length : d.source.grid.length;
  return `${s.delimiter}|${s.decimalSeparator}|${s.missingMarker}|${s.hasHeader}|${len}|${d.createdAt}`;
}

/** Parse (memoized) a dataset item with its current import settings. */
export function parsedDataset(d: DatasetItem): ParsedDataset {
  const key = cacheKey(d);
  const hit = cache.get(d.id);
  if (hit && hit.key === key) return hit.parsed;
  let parsed: ParsedDataset;
  if (d.source.kind === 'text') parsed = parseDelimitedText(d.source.text, d.settings);
  else parsed = gridToDataset(d.source.grid, d.settings);
  cache.set(d.id, { key, parsed });
  return parsed;
}

export function datasetDescriptives(d: DatasetItem): IndicatorDescriptives[] {
  const parsed = parsedDataset(d);
  const hit = cache.get(d.id)!;
  if (!hit.descriptives) hit.descriptives = parsed.names.map((n, i) => describeColumn(n, i, parsed.columns[i]));
  return hit.descriptives;
}

export function previewGrid(d: DatasetItem, maxRows = 200): (string | number | null)[][] {
  if (d.source.kind === 'grid') return d.source.grid.slice(0, maxRows + 1);
  const delim = d.settings.delimiter === 'auto' ? detectDelimiter(d.source.text) : d.settings.delimiter;
  return textToGrid(d.source.text.slice(0, 200000), delim).slice(0, maxRows + 1);
}

/** Row membership of a data group. */
export function groupRows(d: DatasetItem, g: DataGroup): boolean[] {
  const p = parsedDataset(d);
  if (g.kind === 'variable' && g.column !== undefined) {
    const k = p.names.indexOf(g.column);
    if (k < 0) return new Array(p.n).fill(false);
    return Array.from(p.columns[k], (v) => v === g.value);
  }
  const fn = compileRule(g.rule ?? '', p.names);
  return Array.from({ length: p.n }, (_, i) => {
    try {
      return fn((name) => {
        const k = p.names.indexOf(name);
        return k < 0 ? NaN : p.columns[k][i];
      });
    } catch {
      return false;
    }
  });
}

/**
 * Tiny, safe rule language: comparisons (=, !=, <, <=, >, >=) between a column and a number,
 * combined with AND / OR and parentheses, e.g. `gender = 1 AND age >= 30`.
 */
export function compileRule(rule: string, names: string[]): (get: (name: string) => number) => boolean {
  const tokens = rule.match(/\s*(>=|<=|!=|<>|==|=|<|>|\(|\)|AND\b|OR\b|and\b|or\b|[-+]?\d*\.?\d+|[A-Za-z_][\w.]*|"[^"]*")\s*/g)?.map((t) => t.trim()) ?? [];
  let pos = 0;
  const peek = () => tokens[pos];
  const next = () => tokens[pos++];
  type Fn = (get: (name: string) => number) => boolean;
  const parseOr = (): Fn => {
    let left = parseAnd();
    while (peek() && peek().toUpperCase() === 'OR') {
      next();
      const r = parseAnd();
      const l = left;
      left = (g) => l(g) || r(g);
    }
    return left;
  };
  const parseAnd = (): Fn => {
    let left = parseAtom();
    while (peek() && peek().toUpperCase() === 'AND') {
      next();
      const r = parseAtom();
      const l = left;
      left = (g) => l(g) && r(g);
    }
    return left;
  };
  const parseAtom = (): Fn => {
    if (peek() === '(') {
      next();
      const e = parseOr();
      if (next() !== ')') throw new Error('Missing )');
      return e;
    }
    let name = next();
    if (name?.startsWith('"')) name = name.slice(1, -1);
    if (!name || !names.includes(name)) throw new Error(`Unknown variable ${name ?? ''}`);
    const op = next();
    const val = Number(next());
    if (!Number.isFinite(val)) throw new Error('Expected a number');
    switch (op) {
      case '=':
      case '==':
        return (g) => g(name) === val;
      case '!=':
      case '<>':
        return (g) => g(name) !== val && !Number.isNaN(g(name));
      case '<':
        return (g) => g(name) < val;
      case '<=':
        return (g) => g(name) <= val;
      case '>':
        return (g) => g(name) > val;
      case '>=':
        return (g) => g(name) >= val;
      default:
        throw new Error(`Unknown operator ${op}`);
    }
  };
  const fn = parseOr();
  if (pos < tokens.length) throw new Error(`Unexpected "${tokens[pos]}"`);
  return fn;
}
