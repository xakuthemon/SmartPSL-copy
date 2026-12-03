import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { create } from 'zustand';

export interface MenuEntry {
  label?: string;
  icon?: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  shortcut?: string;
  /** Right-aligned faint note, e.g. the roadmap phase of an unavailable procedure. */
  note?: string;
  checked?: boolean;
  sep?: boolean;
  /** Group heading. */
  title?: string;
  hint?: string;
}

interface CtxState {
  menu: { x: number; y: number; items: MenuEntry[] } | null;
  open: (x: number, y: number, items: MenuEntry[]) => void;
  close: () => void;
}

export const useCtx = create<CtxState>((set) => ({
  menu: null,
  open: (x, y, items) => set({ menu: { x, y, items } }),
  close: () => set({ menu: null }),
}));

export function openContextMenu(e: { clientX: number; clientY: number; preventDefault: () => void; stopPropagation?: () => void }, items: MenuEntry[]): void {
  e.preventDefault();
  e.stopPropagation?.();
  useCtx.getState().open(e.clientX, e.clientY, items);
}

/** Open a menu below a button (drop-down). */
export function openMenuBelow(el: HTMLElement, items: MenuEntry[]): void {
  const r = el.getBoundingClientRect();
  useCtx.getState().open(r.left, r.bottom + 2, items);
}

export function MenuItems({ items, onDone }: { items: MenuEntry[]; onDone: () => void }) {
  return (
    <>
      {items.map((it, i) =>
        it.sep ? (
          <div key={i} className="menu-sep" />
        ) : it.title ? (
          <div key={i} className="menu-group-title">
            {it.title}
          </div>
        ) : (
          <button
            key={i}
            type="button"
            className="menu-item"
            disabled={it.disabled}
            title={it.hint}
            onClick={() => {
              onDone();
              it.onClick?.();
            }}
          >
            <span className="menu-icon">{it.checked ? '✓' : it.icon}</span>
            <span>{it.label}</span>
            {it.shortcut && <span className="shortcut">{it.shortcut}</span>}
            {it.note && <span className="phase">{it.note}</span>}
          </button>
        ),
      )}
    </>
  );
}

export function ContextMenuHost() {
  const menu = useCtx((s) => s.menu);
  const close = useCtx((s) => s.close);
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ left: number; top: number } | null>(null);

  useLayoutEffect(() => {
    if (!menu || !ref.current) {
      setPos(null);
      return;
    }
    const r = ref.current.getBoundingClientRect();
    setPos({ left: Math.max(4, Math.min(menu.x, window.innerWidth - r.width - 4)), top: Math.max(4, Math.min(menu.y, window.innerHeight - r.height - 4)) });
  }, [menu]);

  useEffect(() => {
    if (!menu) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close();
    };
    window.addEventListener('mousedown', onDown, true);
    window.addEventListener('keydown', onKey);
    window.addEventListener('blur', close);
    window.addEventListener('resize', close);
    return () => {
      window.removeEventListener('mousedown', onDown, true);
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('blur', close);
      window.removeEventListener('resize', close);
    };
  }, [menu, close]);

  if (!menu) return null;
  return (
    <div
      className="ctx"
      ref={ref}
      role="menu"
      style={{ left: pos?.left ?? menu.x, top: pos?.top ?? menu.y, visibility: pos ? 'visible' : 'hidden' }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <MenuItems items={menu.items} onDone={close} />
    </div>
  );
}
