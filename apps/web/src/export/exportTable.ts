import type { NavNode, ReportData, ResultTable, ThresholdRule } from '@latentis/engine';
import { downloadBlob, fmt, safeFileName, thresholdClass } from '../util/format';

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const csvCell = (v: unknown) => {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : '';
  const s = String(v);
  return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function tableToCsv(t: ResultTable): string {
  const lines = [[t.corner ?? '', ...t.cols].map(csvCell).join(',')];
  t.rows.forEach((r, i) => lines.push([r, ...t.data[i]].map(csvCell).join(',')));
  return lines.join('\r\n');
}

/** Tab-separated text for the clipboard (pastes into spreadsheet cells). */
export function tableToTsv(t: ResultTable, decimals: number): string {
  const lines = [[t.corner ?? '', ...t.cols].join('\t')];
  t.rows.forEach((r, i) => lines.push([r, ...t.data[i].map((v) => fmt(v, decimals))].join('\t')));
  return lines.join('\n');
}

const HTML_STYLE = `body{font-family:system-ui,sans-serif;margin:24px;color:#18212c}h1{font-size:20px}h2{font-size:15px;margin-top:28px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0 4px}th,td{border:1px solid #d5dbe2;padding:3px 9px;white-space:nowrap}
th{background:#f2f5f7;text-align:left}td{text-align:right;font-family:ui-monospace,monospace}td.good{background:#dff3e8;color:#11683f}
td.bad{background:#fbe3e6;color:#a1233a}td.mid{background:#fff1cf}td.text{font-family:system-ui,sans-serif;text-align:left}.note{color:#5a6575;font-size:12px}`;

export function tableToHtmlFragment(t: ResultTable, decimals: number, alpha = 0.05): string {
  const th = t.threshold;
  const rules: (ThresholdRule | undefined)[] = Array.isArray(th) ? th : t.cols.map(() => th);
  const head = `<tr><th>${esc(t.corner ?? '')}</th>${t.cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr>`;
  const body = t.rows
    .map(
      (r, i) =>
        `<tr><th>${esc(r)}</th>${t.data[i]
          .map((v, j) => {
            const cls = typeof v === 'string' ? 'text' : thresholdClass(rules[j], v, alpha);
            return `<td${cls ? ` class="${cls}"` : ''}>${esc(fmt(v, decimals))}</td>`;
          })
          .join('')}</tr>`,
    )
    .join('');
  return `<table>${head}${body}</table>${t.note ? `<p class="note">${esc(t.note)}</p>` : ''}`;
}

export function tableToHtml(t: ResultTable, decimals: number, alpha?: number): string {
  return `<!doctype html><html><head><meta charset="utf-8"><title>${esc(t.title)}</title><style>${HTML_STYLE}</style></head><body><h1>${esc(t.title)}</h1>${tableToHtmlFragment(t, decimals, alpha)}</body></html>`;
}

/** Tables in navigation order. */
export function orderedTables(r: ReportData): ResultTable[] {
  const out: ResultTable[] = [];
  const walk = (nodes: NavNode[]) =>
    nodes.forEach((n) => {
      if (n.tableId && r.tables[n.tableId]) out.push(r.tables[n.tableId]);
      if (n.children) walk(n.children);
    });
  walk(r.nav);
  return out;
}

export function reportToHtml(r: ReportData, title: string, decimals: number): string {
  const parts = orderedTables(r).map((t) => `<h2>${esc(t.title)}</h2>${tableToHtmlFragment(t, decimals, r.alpha)}`);
  return `<!doctype html><html><head><meta charset="utf-8"><title>${esc(title)}</title><style>${HTML_STYLE}</style></head><body><h1>${esc(title)}</h1><p class="note">Created ${esc(new Date(r.createdAt).toLocaleString())} with Latentis.</p>${parts.join('')}</body></html>`;
}

async function workbook() {
  const ExcelJS = (await import('exceljs')).default;
  return new ExcelJS.Workbook();
}

type Ws = { addRow: (v: unknown[]) => { font?: unknown }; columns: { width?: number }[] };

function writeSheet(ws: Ws, t: ResultTable) {
  ws.addRow([t.title]).font = { bold: true, size: 12 };
  ws.addRow([]);
  ws.addRow([t.corner ?? '', ...t.cols]).font = { bold: true };
  t.rows.forEach((r, i) => ws.addRow([r, ...t.data[i].map((v) => (typeof v === 'number' && !Number.isFinite(v) ? null : v))]));
  if (t.note) {
    ws.addRow([]);
    ws.addRow([t.note]);
  }
}

function sheetName(title: string, used: Set<string>): string {
  const base = title.replace(/[\\/?*[\]:]/g, ' ').slice(0, 28).trim() || 'Sheet';
  let name = base;
  let i = 2;
  while (used.has(name.toLowerCase())) name = `${base.slice(0, 26)} ${i++}`;
  used.add(name.toLowerCase());
  return name;
}

export async function exportTable(t: ResultTable, format: 'xlsx' | 'csv' | 'html', decimals: number, alpha?: number): Promise<void> {
  const name = safeFileName(t.title);
  if (format === 'csv') return downloadBlob(new Blob(['﻿' + tableToCsv(t)], { type: 'text/csv;charset=utf-8' }), `${name}.csv`);
  if (format === 'html') return downloadBlob(new Blob([tableToHtml(t, decimals, alpha)], { type: 'text/html;charset=utf-8' }), `${name}.html`);
  const wb = await workbook();
  writeSheet(wb.addWorksheet(sheetName(t.title, new Set())) as unknown as Ws, t);
  const buf = await wb.xlsx.writeBuffer();
  downloadBlob(new Blob([buf], { type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' }), `${name}.xlsx`);
}

/** Whole report: Excel (one sheet per table) or HTML. */
export async function exportReport(r: ReportData, title: string, format: 'xlsx' | 'html', decimals: number): Promise<void> {
  const name = safeFileName(title);
  if (format === 'html') return downloadBlob(new Blob([reportToHtml(r, title, decimals)], { type: 'text/html;charset=utf-8' }), `${name}.html`);
  const wb = await workbook();
  const used = new Set<string>();
  for (const t of orderedTables(r)) writeSheet(wb.addWorksheet(sheetName(t.title, used)) as unknown as Ws, t);
  const buf = await wb.xlsx.writeBuffer();
  downloadBlob(new Blob([buf], { type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' }), `${name}.xlsx`);
}
