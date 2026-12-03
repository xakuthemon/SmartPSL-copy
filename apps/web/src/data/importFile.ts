import type { CellGrid } from '@latentis/engine';
import type { DatasetItem } from '../state/types';
import { DEFAULT_IMPORT } from '../state/store';

export type NewDataset = Omit<DatasetItem, 'id' | 'createdAt' | 'scale' | 'groups'>;

/** Read a CSV / TXT / XLSX file selected by the user (in the browser, nothing is uploaded). */
export async function readDataFile(file: File): Promise<NewDataset> {
  const name = file.name.replace(/\.[^.]+$/, '');
  if (/\.xlsx$/i.test(file.name)) {
    const grid = await readXlsx(await file.arrayBuffer());
    return { name, fileName: file.name, source: { kind: 'grid', grid }, settings: { ...DEFAULT_IMPORT } };
  }
  const text = await file.text();
  const guessMarker = /(^|[,;\t\s])-99([,;\t\s]|$)/m.test(text) ? '-99' : '';
  const commaDecimal = /;/.test(text.split(/\r?\n/)[1] ?? '') && /\d,\d/.test(text);
  return {
    name,
    fileName: file.name,
    source: { kind: 'text', text },
    settings: { ...DEFAULT_IMPORT, missingMarker: guessMarker, decimalSeparator: commaDecimal ? ',' : '.' },
  };
}

export async function readXlsx(buffer: ArrayBuffer): Promise<CellGrid> {
  const ExcelJS = (await import('exceljs')).default;
  const wb = new ExcelJS.Workbook();
  await wb.xlsx.load(buffer);
  const ws = wb.worksheets[0];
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
      vals[c - 1] = typeof v === 'number' || typeof v === 'string' ? v : v == null ? null : String(v);
    });
    grid[r - 1] = Array.from(vals, (x) => x ?? null);
  });
  return Array.from(grid, (r) => r ?? []);
}
