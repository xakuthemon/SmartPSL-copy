/**
 * Golden-file harness: runs a procedure on a /golden/<case>/ project and compares every
 * number of the SmartPLS 4 Excel export(s) with our report tables.
 *
 * Layout of a case folder (see golden/README.md):
 *   data.csv | data.txt | data.xlsx   dataset exactly as used in SmartPLS
 *   model.json                       model + settings (Latentis format)
 *   *.xlsx (other than data.xlsx)    SmartPLS 4 Excel export(s)
 */
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import ExcelJS from 'exceljs';
import {
  DEFAULT_BOOTSTRAP_SETTINGS,
  DEFAULT_PLS_SETTINGS,
  buildBootstrapReport,
  buildPlsReport,
  gridToDataset,
  matrixToList,
  parseDelimitedText,
  runBootstrapSync,
  runPlsAlgorithm,
  type BootstrapSettings,
  type CellGrid,
  type ImportSettings,
  type MissingTreatment,
  type ModelSpec,
  type ParsedDataset,
  type PlsAlgorithmSettings,
  type ReportData,
  type ResultTable,
} from '../../src';

export interface GoldenConfig {
  procedure: 'pls' | 'bootstrap';
  data?: string;
  import?: Partial<ImportSettings>;
  missingTreatment?: MissingTreatment;
  model: ModelSpec;
  pls?: Partial<PlsAlgorithmSettings>;
  bootstrap?: Partial<BootstrapSettings>;
  /** Map SmartPLS table title (normalized or verbatim) -> our table id. */
  tableMap?: Record<string, string>;
  /** Golden tables to ignore (title substrings). */
  ignore?: string[];
}

export interface GoldenTable {
  file: string;
  sheet: string;
  title: string;
  rows: string[];
  cols: string[];
  data: (number | string | null)[][];
}

export interface ComparisonRow {
  table: string;
  ourTable: string;
  row: string;
  col: string;
  ours: number | null;
  smartpls: number;
  diff: number | null;
  ok: boolean;
  rule: string;
}

export interface CaseResult {
  name: string;
  rows: ComparisonRow[];
  unmatchedTables: string[];
  unmatchedCells: { table: string; row: string; col: string }[];
  warnings: string[];
}

export const norm = (s: string) =>
  s
    .replace(/[→⟶]/g, '->')
    .replace(/[←⟵]/g, '<-')
    .replace(/[↔⟷]/g, '<->')
    .replace(/\s+/g, ' ')
    .trim();

const key = (s: string) => norm(s).toLowerCase().replace(/[^a-z0-9<>\-|%.]/g, '');

export function findCases(root: string): string[] {
  if (!existsSync(root)) return [];
  return readdirSync(root)
    .map((d) => join(root, d))
    .filter((d) => statSync(d).isDirectory() && existsSync(join(d, 'model.json')));
}

async function readGrid(path: string): Promise<{ sheet: string; grid: CellGrid }[]> {
  const wb = new ExcelJS.Workbook();
  await wb.xlsx.readFile(path);
  const out: { sheet: string; grid: CellGrid }[] = [];
  wb.eachSheet((ws) => {
    const grid: CellGrid = [];
    ws.eachRow({ includeEmpty: true }, (row, r) => {
      const vals: (string | number | null)[] = [];
      row.eachCell({ includeEmpty: true }, (cell, c) => {
        let v: unknown = cell.value;
        if (v && typeof v === 'object') {
          const o = v as { result?: unknown; richText?: { text: string }[]; text?: string };
          if ('result' in o) v = o.result;
          else if (o.richText) v = o.richText.map((t) => t.text).join('');
          else if (o.text) v = o.text;
        }
        vals[c - 1] = typeof v === 'number' || typeof v === 'string' ? v : v === null || v === undefined ? null : String(v);
      });
      grid[r - 1] = vals;
    });
    out.push({ sheet: ws.name, grid: Array.from(grid, (r) => r ?? []) });
  });
  return out;
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const numLike = (v: unknown) => isNum(v) || (typeof v === 'string' && /^[-+]?\d*\.?\d+(e[-+]?\d+)?$/i.test(v.trim()));
const isText = (v: unknown) => typeof v === 'string' && v.trim() !== '' && !numLike(v);
const toNum = (v: unknown) => (isNum(v) ? v : typeof v === 'string' && numLike(v) ? Number(v) : null);

/** Extract rectangular label/number blocks from a sheet. */
export function extractTables(file: string, sheet: string, grid: CellGrid): GoldenTable[] {
  const tables: GoldenTable[] = [];
  let r = 0;
  while (r < grid.length - 1) {
    const row = grid[r] ?? [];
    const next = grid[r + 1] ?? [];
    const c0 = firstIndex(row, next);
    if (c0 < 0) {
      r++;
      continue;
    }
    const headerCells = row.slice(c0 + 1);
    const colIdx = headerCells.map((v, i) => (isText(v) ? c0 + 1 + i : -1)).filter((i) => i >= 0);
    const nextHasNum = colIdx.some((c) => numLike(next[c]));
    if (colIdx.length === 0 || !isText(next[c0]) || !nextHasNum) {
      r++;
      continue;
    }
    const rows: string[] = [];
    const data: (number | string | null)[][] = [];
    let k = r + 1;
    while (k < grid.length && isText(grid[k]?.[c0])) {
      const g = grid[k];
      rows.push(norm(String(g[c0])));
      data.push(colIdx.map((c) => {
        const v = g[c];
        return toNum(v) ?? (typeof v === 'string' && v.trim() !== '' ? v.trim() : null);
      }));
      k++;
    }
    let title = sheet;
    for (let t = r - 1; t >= Math.max(0, r - 3); t--) {
      const cells = (grid[t] ?? []).filter((v) => v !== null && v !== undefined && String(v).trim() !== '');
      if (cells.length === 1 && isText(cells[0])) {
        title = norm(String(cells[0]));
        break;
      }
    }
    const corner = row[c0];
    tables.push({ file, sheet, title: isText(corner) && title === sheet ? `${sheet}` : title, rows, cols: colIdx.map((c) => norm(String(row[c]))), data });
    r = k;
  }
  return tables;
}

function firstIndex(row: (string | number | null)[], next: (string | number | null)[]): number {
  for (let c = 0; c < Math.max(row.length, next.length); c++) {
    if (isText(next[c])) return c;
    if (next[c] !== null && next[c] !== undefined && String(next[c]).trim() !== '') return -1;
  }
  return -1;
}

export async function loadDataset(dir: string, cfg: GoldenConfig): Promise<ParsedDataset> {
  const files = readdirSync(dir);
  const name = cfg.data ?? files.find((f) => /^data\.(csv|txt|xlsx)$/i.test(f));
  if (!name) throw new Error(`No data file in ${dir}`);
  const settings: ImportSettings = { delimiter: 'auto', decimalSeparator: '.', missingMarker: '', hasHeader: true, ...cfg.import };
  if (/\.xlsx$/i.test(name)) {
    const sheets = await readGrid(join(dir, name));
    return gridToDataset(sheets[0].grid, settings);
  }
  return parseDelimitedText(readFileSync(join(dir, name), 'utf8'), settings);
}

export async function runCase(dir: string): Promise<{ cfg: GoldenConfig; report: ReportData }> {
  const cfg = JSON.parse(readFileSync(join(dir, 'model.json'), 'utf8')) as GoldenConfig;
  const data = await loadDataset(dir, cfg);
  const settings = { ...DEFAULT_PLS_SETTINGS, ...cfg.pls };
  const run = runPlsAlgorithm({ data, model: cfg.model, settings, missing: cfg.missingTreatment ?? 'mean' });
  if (cfg.procedure === 'bootstrap') {
    const bs = { ...DEFAULT_BOOTSTRAP_SETTINGS, ...cfg.bootstrap };
    const raw = runBootstrapSync(run, bs);
    const report = buildBootstrapReport(run, raw, bs, 'golden');
    // include the PLS tables too (bootstrap exports often contain them)
    const pls = buildPlsReport(run, 'golden');
    for (const [id, t] of Object.entries(pls.tables)) if (!report.tables[id]) report.tables[`pls:${id}`] = t;
    return { cfg, report };
  }
  return { cfg, report: buildPlsReport(run, 'golden') };
}

/** Candidate tables of our report for a golden table (by title, then by label overlap). */
function candidates(g: GoldenTable, report: ReportData, cfg: GoldenConfig): ResultTable[] {
  const all = Object.values(report.tables).flatMap((t) => (t.matrix ? [t, matrixToList(t)] : [t]));
  const mapped = cfg.tableMap?.[g.title] ?? cfg.tableMap?.[key(g.title)];
  if (mapped) return all.filter((t) => t.id === mapped || t.id === `${mapped}:list`);
  const gk = key(g.title);
  const byTitle = all.filter((t) => key(t.title) === gk || key(t.title).includes(gk) || gk.includes(key(t.title)));
  const pool = byTitle.length ? byTitle : all;
  const score = (t: ResultTable) => {
    const rs = new Set(t.rows.map(key));
    const cs = new Set(t.cols.map(key));
    return g.rows.filter((r) => rs.has(key(r))).length * g.cols.filter((c) => cs.has(key(c))).length;
  };
  return pool
    .map((t) => ({ t, s: score(t) }))
    .filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s)
    .map((x) => x.t);
}

function ruleFor(procedure: string, col: string): { rule: string; check: (ours: number, sp: number) => boolean } {
  const c = col.toLowerCase();
  if (procedure === 'bootstrap') {
    if (c.includes('original')) return { rule: '|d|<=0.0005', check: (o, s) => Math.abs(o - s) <= 0.0005 };
    if (c.includes('standard deviation') || c.includes('stdev')) return { rule: 'SD ±3%', check: (o, s) => Math.abs(o - s) <= 0.03 * Math.abs(s) + 1e-9 };
    if (c.startsWith('t ') || c.includes('t statistic')) return { rule: 't ±5%', check: (o, s) => Math.abs(o - s) <= 0.05 * Math.abs(s) + 0.05 };
    if (c.includes('p value')) return { rule: 'same decision (α=0.05)', check: (o, s) => o < 0.05 === s < 0.05 };
    if (c.includes('mean')) return { rule: '|d|<=0.01', check: (o, s) => Math.abs(o - s) <= 0.01 };
    if (c.includes('bias')) return { rule: '|d|<=0.01', check: (o, s) => Math.abs(o - s) <= 0.01 };
    if (/%$/.test(c)) return { rule: 'CI bound |d|<=0.01', check: (o, s) => Math.abs(o - s) <= 0.01 };
    return { rule: '|d|<=0.01', check: (o, s) => Math.abs(o - s) <= 0.01 };
  }
  return { rule: '|d|<=0.0005', check: (o, s) => Math.abs(o - s) <= 0.0005 };
}

export function compare(name: string, golden: GoldenTable[], report: ReportData, cfg: GoldenConfig): CaseResult {
  const res: CaseResult = { name, rows: [], unmatchedTables: [], unmatchedCells: [], warnings: [] };
  for (const g of golden) {
    if (cfg.ignore?.some((s) => g.title.toLowerCase().includes(s.toLowerCase()))) continue;
    const numeric = g.data.some((r) => r.some((v) => typeof v === 'number'));
    if (!numeric) continue;
    const cands = candidates(g, report, cfg);
    if (cands.length === 0) {
      res.unmatchedTables.push(`${g.file} / ${g.sheet} / ${g.title}`);
      continue;
    }
    const t = cands[0];
    const rIdx = new Map(t.rows.map((r, i) => [key(r), i]));
    const cIdx = new Map(t.cols.map((c, i) => [key(c), i]));
    g.rows.forEach((rl, i) =>
      g.cols.forEach((cl, j) => {
        const sp = g.data[i][j];
        if (typeof sp !== 'number') return;
        const ri = rIdx.get(key(rl));
        const ci = cIdx.get(key(cl)) ?? (t.cols.length === 1 && g.cols.length === 1 ? 0 : undefined);
        if (ri === undefined || ci === undefined) {
          res.unmatchedCells.push({ table: g.title, row: rl, col: cl });
          return;
        }
        const v = t.data[ri][ci];
        const ours = typeof v === 'number' ? v : null;
        const { rule, check } = ruleFor(cfg.procedure, cl);
        const ok = ours !== null && check(ours, sp);
        res.rows.push({ table: g.title, ourTable: t.id, row: rl, col: cl, ours, smartpls: sp, diff: ours === null ? null : ours - sp, ok, rule });
      }),
    );
  }
  return res;
}

export async function readGoldenTables(dir: string, cfg: GoldenConfig): Promise<GoldenTable[]> {
  const files = readdirSync(dir).filter((f) => /\.xlsx$/i.test(f) && f !== cfg.data && !/^data\.xlsx$/i.test(f));
  const out: GoldenTable[] = [];
  for (const f of files) for (const { sheet, grid } of await readGrid(join(dir, f))) out.push(...extractTables(f, sheet, grid));
  return out;
}

export function writeComparison(dir: string, res: CaseResult): void {
  const lines = [
    `# Golden comparison: ${res.name}`,
    '',
    `Cells compared: ${res.rows.length}; failed: ${res.rows.filter((r) => !r.ok).length}; unmatched tables: ${res.unmatchedTables.length}; unmatched cells: ${res.unmatchedCells.length}`,
    '',
    '| Table | Row | Column | Ours | SmartPLS | Difference | Rule | OK |',
    '|---|---|---|---:|---:|---:|---|---|',
    ...res.rows.map((r) => `| ${r.table} | ${r.row} | ${r.col} | ${r.ours?.toFixed(6) ?? '—'} | ${r.smartpls.toFixed(6)} | ${r.diff === null ? '—' : r.diff.toExponential(2)} | ${r.rule} | ${r.ok ? '✓' : '✗'} |`),
    '',
    ...(res.unmatchedTables.length ? ['## Golden tables without a counterpart (missing statistics)', ...res.unmatchedTables.map((t) => `- ${t}`), ''] : []),
    ...(res.unmatchedCells.length ? ['## Unmatched cells', ...res.unmatchedCells.slice(0, 200).map((c) => `- ${c.table}: ${c.row} / ${c.col}`)] : []),
  ];
  writeFileSync(join(dir, 'comparison.md'), lines.join('\n'));
  const csv = ['table,row,column,ours,smartpls,difference,rule,ok', ...res.rows.map((r) => [r.table, r.row, r.col, r.ours ?? '', r.smartpls, r.diff ?? '', r.rule, r.ok].map((v) => `"${String(v).replace(/"/g, '""')}"`).join(','))];
  writeFileSync(join(dir, 'comparison.csv'), csv.join('\n'));
}
