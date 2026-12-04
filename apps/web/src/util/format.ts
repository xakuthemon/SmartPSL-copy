import type { Cell, ThresholdRule } from '@latentis/engine';

export function fmt(v: Cell | undefined, decimals = 3): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'string') return v;
  if (!Number.isFinite(v)) return Number.isNaN(v) ? 'n/a' : v > 0 ? '∞' : '-∞';
  if (Number.isInteger(v) && Math.abs(v) >= 1e3) return String(v);
  return v.toFixed(decimals);
}

/** Classify a value against a Hair et al. threshold rule. */
export function thresholdClass(rule: ThresholdRule | undefined, v: Cell, alpha = 0.05): '' | 'good' | 'bad' | 'mid' {
  if (typeof v !== 'number' || !Number.isFinite(v) || !rule || rule === 'none') return '';
  switch (rule) {
    case 'loading':
      return Math.abs(v) >= 0.7 ? 'good' : 'bad';
    case 'reliability':
      return v >= 0.7 ? 'good' : 'bad';
    case 'ave':
      return v >= 0.5 ? 'good' : 'bad';
    case 'htmt':
      return v < 0.9 ? 'good' : 'bad';
    case 'vif':
      return v < 5 ? 'good' : 'bad';
    case 'f2':
      return v >= 0.35 ? 'good' : v >= 0.15 ? 'good' : v >= 0.02 ? 'mid' : 'bad';
    case 'pvalue':
      return v < alpha ? 'good' : 'bad';
    case 'pmga':
      return v < alpha || v > 1 - alpha ? 'good' : 'bad';
    case 'srmr':
      return v < 0.08 ? 'good' : 'bad';
    case 'q2':
      return v > 0 ? 'good' : 'bad';
    default:
      return '';
  }
}

export const RULE_TEXT: Record<string, string> = {
  loading: 'Outer loadings ≥ 0.70',
  reliability: "Cronbach's alpha, rho_a, rho_c ≥ 0.70",
  ave: 'AVE ≥ 0.50',
  htmt: 'HTMT < 0.90',
  vif: 'VIF < 5',
  f2: 'f² ≥ 0.02 small, ≥ 0.15 medium, ≥ 0.35 large',
  pvalue: 'p < significance level',
  q2: 'Q²predict > 0',
};

export function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function safeFileName(s: string): string {
  return s.replace(/[\\/:*?"<>|]+/g, '_').slice(0, 80) || 'export';
}
