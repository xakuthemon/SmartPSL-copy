/**
 * Delimited text import (CSV / TXT) with configurable delimiter, decimal
 * separator and missing-value marker.
 */

export type Delimiter = 'auto' | ',' | ';' | '\t' | ' ' | '|';
export type DecimalSeparator = '.' | ',';

export interface ImportSettings {
  delimiter: Delimiter;
  decimalSeparator: DecimalSeparator;
  /** Cell content treated as missing (besides empty cells), e.g. "-99". Empty string = only empty cells. */
  missingMarker: string;
  hasHeader: boolean;
}

export const DEFAULT_IMPORT_SETTINGS: ImportSettings = {
  delimiter: 'auto',
  decimalSeparator: '.',
  missingMarker: '',
  hasHeader: true,
};

/** Raw cell grid: first row may be the header. Values are strings or numbers (from XLSX). */
export type CellGrid = (string | number | null)[][];

export interface ParsedDataset {
  names: string[];
  /** Column-major numeric data; NaN = missing. */
  columns: Float64Array[];
  n: number;
  /** Count of non-numeric (non-missing-marker) cells per column; such cells are treated as missing. */
  nonNumeric: number[];
  /** Count of cells that matched the missing marker or were empty, per column. */
  missing: number[];
  delimiter: Exclude<Delimiter, 'auto'>;
}

export function detectDelimiter(text: string): Exclude<Delimiter, 'auto'> {
  const lines = text.split(/\r\n|\n|\r/).filter((l) => l.trim().length > 0).slice(0, 20);
  const candidates: Exclude<Delimiter, 'auto'>[] = ['\t', ';', ',', '|', ' '];
  let best: Exclude<Delimiter, 'auto'> = ',';
  let bestScore = -1;
  for (const d of candidates) {
    const counts = lines.map((l) => splitLine(l, d).length);
    if (counts.length === 0) continue;
    const first = counts[0];
    if (first < 2) continue;
    const consistent = counts.filter((c) => c === first).length / counts.length;
    const score = consistent * 1000 + first;
    if (score > bestScore) {
      bestScore = score;
      best = d;
    }
  }
  return best;
}

function splitLine(line: string, delimiter: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i++;
        } else inQuotes = false;
      } else cur += ch;
    } else if (ch === '"' && cur.trim() === '') {
      inQuotes = true;
      cur = '';
    } else if (ch === delimiter) {
      out.push(cur);
      cur = '';
    } else cur += ch;
  }
  out.push(cur);
  if (delimiter === ' ') return out.filter((c) => c.length > 0);
  return out;
}

/** Split delimited text into a string grid (handles quotes, CRLF, BOM). */
export function textToGrid(text: string, delimiter: Exclude<Delimiter, 'auto'>): CellGrid {
  const clean = text.replace(/^﻿/, '');
  const grid: CellGrid = [];
  // Records may contain quoted newlines: scan character-wise.
  let line = '';
  let inQuotes = false;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === '"') inQuotes = !inQuotes;
    if (!inQuotes && (ch === '\n' || ch === '\r')) {
      if (ch === '\r' && clean[i + 1] === '\n') i++;
      if (line.trim().length > 0) grid.push(splitLine(line, delimiter));
      line = '';
    } else line += ch;
  }
  if (line.trim().length > 0) grid.push(splitLine(line, delimiter));
  return grid;
}

export function parseNumber(cell: string | number | null | undefined, decimal: DecimalSeparator): number {
  if (cell === null || cell === undefined) return NaN;
  if (typeof cell === 'number') return cell;
  let s = cell.trim();
  if (s === '') return NaN;
  if (decimal === ',') s = s.replace(/\./g, '').replace(',', '.');
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return NaN;
  return Number(s);
}

function isMissingCell(cell: string | number | null | undefined, marker: string, decimal: DecimalSeparator): boolean {
  if (cell === null || cell === undefined) return true;
  const s = typeof cell === 'number' ? String(cell) : cell.trim();
  if (s === '') return true;
  const m = marker.trim();
  if (m === '') return false;
  if (s === m) return true;
  const nm = parseNumber(m, decimal);
  const ns = typeof cell === 'number' ? cell : parseNumber(s, decimal);
  return Number.isFinite(nm) && Number.isFinite(ns) && nm === ns;
}

/** Convert a cell grid into a numeric dataset. */
export function gridToDataset(grid: CellGrid, settings: ImportSettings, delimiter: Exclude<Delimiter, 'auto'> = ','): ParsedDataset {
  const rows = grid.filter((r) => r.some((c) => c !== null && String(c).trim() !== ''));
  let names: string[];
  let body: CellGrid;
  const width = rows.reduce((w, r) => Math.max(w, r.length), 0);
  if (settings.hasHeader && rows.length > 0) {
    names = rows[0].map((c, i) => (c === null || String(c).trim() === '' ? `Var${i + 1}` : String(c).trim()));
    while (names.length < width) names.push(`Var${names.length + 1}`);
    body = rows.slice(1);
  } else {
    names = Array.from({ length: width }, (_, i) => `Var${i + 1}`);
    body = rows;
  }
  names = dedupeNames(names);
  const n = body.length;
  const p = names.length;
  const columns = Array.from({ length: p }, () => new Float64Array(n));
  const nonNumeric = new Array(p).fill(0);
  const missing = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const r = body[i];
    for (let j = 0; j < p; j++) {
      const cell = r[j];
      if (isMissingCell(cell, settings.missingMarker, settings.decimalSeparator)) {
        columns[j][i] = NaN;
        missing[j]++;
        continue;
      }
      const v = parseNumber(cell, settings.decimalSeparator);
      if (!Number.isFinite(v)) nonNumeric[j]++;
      columns[j][i] = v;
    }
  }
  return { names, columns, n, nonNumeric, missing, delimiter };
}

export function parseDelimitedText(text: string, settings: ImportSettings = DEFAULT_IMPORT_SETTINGS): ParsedDataset {
  const delimiter = settings.delimiter === 'auto' ? detectDelimiter(text) : settings.delimiter;
  const grid = textToGrid(text, delimiter);
  return gridToDataset(grid, settings, delimiter);
}

function dedupeNames(names: string[]): string[] {
  const seen = new Map<string, number>();
  return names.map((n) => {
    const c = seen.get(n) ?? 0;
    seen.set(n, c + 1);
    return c === 0 ? n : `${n}_${c + 1}`;
  });
}
