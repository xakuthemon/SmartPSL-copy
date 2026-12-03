/**
 * Golden tests: every number of the SmartPLS 4 exports in /golden/<case>/ must match.
 * Run: npm run test:golden
 */
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import ExcelJS from 'exceljs';
import { describe, expect, it } from 'vitest';
import { DEFAULT_PLS_SETTINGS, buildPlsReport, matrixToList, runPlsAlgorithm } from '../src';
import { compare, findCases, readGoldenTables, runCase, writeComparison, type GoldenConfig } from './golden/harness';
import { here, loadRetail, retailModel } from './helpers';

const GOLDEN_ROOT = join(here, '..', '..', '..', 'golden');
const cases = findCases(GOLDEN_ROOT);

describe('golden files (SmartPLS 4 exports)', () => {
  if (cases.length === 0) {
    it.skip('no golden cases found in /golden — add SmartPLS exports to enable', () => {});
    return;
  }
  for (const dir of cases) {
    it(
      `case ${basename(dir)}`,
      async () => {
        const { cfg, report } = await runCase(dir);
        const golden = await readGoldenTables(dir, cfg);
        expect(golden.length, 'no tables found in the SmartPLS export').toBeGreaterThan(0);
        const res = compare(basename(dir), golden, report, cfg);
        writeComparison(dir, res);
        const failed = res.rows.filter((r) => !r.ok);
        expect(res.unmatchedTables, 'golden tables without a counterpart (missing statistics)').toEqual([]);
        expect(failed.slice(0, 20), `${failed.length} cell(s) outside tolerance — see ${dir}/comparison.md`).toEqual([]);
      },
      1_800_000,
    );
  }
});

describe('golden harness self-test (synthetic SmartPLS-like workbook)', () => {
  it('extracts title/header/row blocks and matches them to our tables', async () => {
    const data = loadRetail();
    const model = retailModel();
    const run = runPlsAlgorithm({ data, model, settings: DEFAULT_PLS_SETTINGS, missing: 'mean' });
    const rep = buildPlsReport(run, 'self');
    const dir = mkdtempSync(join(tmpdir(), 'golden-'));
    const wb = new ExcelJS.Workbook();
    const put = (sheetName: string, title: string, t: { rows: string[]; cols: string[]; data: (number | string | null)[][] }) => {
      const ws = wb.addWorksheet(sheetName.slice(0, 31));
      ws.addRow([title]);
      ws.addRow([]);
      ws.addRow(['', ...t.cols]);
      t.rows.forEach((r, i) => ws.addRow([r, ...t.data[i].map((v) => (typeof v === 'number' ? Math.round(v * 1e6) / 1e6 : v))]));
    };
    put('Path coefficients', 'Path coefficients - Matrix', rep.tables.pathCoefficients);
    put('Path coefficients list', 'Path coefficients - List', matrixToList(rep.tables.pathCoefficients));
    put('Outer loadings', 'Outer loadings - List', matrixToList(rep.tables.outerLoadings));
    put('Construct reliability', 'Construct reliability and validity - Overview', rep.tables.constructReliability);
    put('HTMT', 'Heterotrait-monotrait ratio (HTMT) - List', matrixToList(rep.tables.htmt));
    put('Model fit', 'Model fit', rep.tables.modelFit);
    await wb.xlsx.writeFile(join(dir, 'smartpls.xlsx'));
    writeFileSync(join(dir, 'data.csv'), 'x\n1\n');
    const cfg: GoldenConfig = { procedure: 'pls', model };
    const golden = await readGoldenTables(dir, cfg);
    expect(golden.length).toBe(6);
    const res = compare('self', golden, rep, cfg);
    expect(res.unmatchedTables).toEqual([]);
    expect(res.unmatchedCells).toEqual([]);
    expect(res.rows.length).toBeGreaterThan(60);
    expect(res.rows.filter((r) => !r.ok)).toEqual([]);
  });
});
