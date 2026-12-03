import { create } from 'zustand';

export type Theme = 'system' | 'light' | 'dark';
const KEY = 'latentis.theme';

function read(): Theme {
  try {
    const v = localStorage.getItem(KEY);
    return v === 'light' || v === 'dark' ? v : 'system';
  } catch {
    return 'system';
  }
}

function apply(t: Theme): void {
  const el = document.documentElement;
  if (t === 'system') el.removeAttribute('data-theme');
  else el.setAttribute('data-theme', t);
}

export const useTheme = create<{ theme: Theme; setTheme: (t: Theme) => void }>((set) => ({
  theme: read(),
  setTheme: (t) => {
    apply(t);
    try {
      localStorage.setItem(KEY, t);
    } catch {
      /* storage unavailable: theme lasts for this session only */
    }
    set({ theme: t });
  },
}));

export function initTheme(): void {
  apply(useTheme.getState().theme);
}
