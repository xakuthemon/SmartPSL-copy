import { createContext, useContext, type ReactNode } from 'react';
import { createPortal } from 'react-dom';

/** The toolbar changes with the active view: each view portals its own buttons into this slot. */
export const ToolbarSlotContext = createContext<HTMLElement | null>(null);

export function ToolbarPortal({ children }: { children: ReactNode }) {
  const el = useContext(ToolbarSlotContext);
  return el ? createPortal(children, el) : null;
}
