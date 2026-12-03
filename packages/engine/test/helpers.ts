import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { parseDelimitedText, type ModelSpec } from '../src';

export const here = dirname(fileURLToPath(import.meta.url));
export const fixture = (name: string) => join(here, 'fixtures', name);

export function loadRetail() {
  return parseDelimitedText(readFileSync(fixture('retail_loyalty.csv'), 'utf8'), {
    delimiter: 'auto',
    decimalSeparator: '.',
    missingMarker: '-99',
    hasHeader: true,
  });
}

export const retailModel = (mode?: 'A'): ModelSpec => ({
  constructs: [
    { name: 'SERV', mode: mode ?? 'B', indicators: ['serv_1', 'serv_2', 'serv_3', 'serv_4', 'serv_5'] },
    { name: 'PRICE', mode: mode ?? 'B', indicators: ['price_1', 'price_2', 'price_3', 'price_4'] },
    { name: 'IMAGE', mode: mode ?? 'B', indicators: ['img_1', 'img_2', 'img_3'] },
    { name: 'TRUST', mode: 'A', indicators: ['trust_1', 'trust_2', 'trust_3', 'trust_4'] },
    { name: 'SAT', mode: 'A', indicators: ['sat_1', 'sat_2', 'sat_3'] },
    { name: 'VAL', mode: 'A', indicators: ['val_1'] },
    { name: 'LOY', mode: 'A', indicators: ['loy_1', 'loy_2', 'loy_3'] },
  ],
  paths: [
    { from: 'SERV', to: 'TRUST' },
    { from: 'IMAGE', to: 'TRUST' },
    { from: 'SERV', to: 'SAT' },
    { from: 'PRICE', to: 'SAT' },
    { from: 'TRUST', to: 'SAT' },
    { from: 'PRICE', to: 'VAL' },
    { from: 'SAT', to: 'VAL' },
    { from: 'TRUST', to: 'LOY' },
    { from: 'SAT', to: 'LOY' },
    { from: 'VAL', to: 'LOY' },
  ],
});

/** Collects absolute differences for a readable assertion message. */
export class DiffCollector {
  rows: { key: string; ours: number; ref: number; diff: number }[] = [];
  constructor(private tol: number) {}
  add(key: string, ours: number, ref: number) {
    const diff = Number.isNaN(ours) && Number.isNaN(ref) ? 0 : Math.abs(ours - ref);
    this.rows.push({ key, ours, ref, diff });
  }
  failures() {
    return this.rows.filter((r) => !(r.diff <= this.tol));
  }
  maxDiff() {
    return this.rows.reduce((m, r) => Math.max(m, r.diff), 0);
  }
}
