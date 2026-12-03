import { useEffect, useRef, type ReactNode } from 'react';

/** Modal frame: Escape closes, focus moves into the dialog. */
export function Dialog({
  title,
  icon,
  onClose,
  children,
  footer,
  small,
  wide,
}: {
  title: string;
  icon?: ReactNode;
  onClose?: () => void;
  children: ReactNode;
  footer?: ReactNode;
  small?: boolean;
  wide?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    const first = el?.querySelector<HTMLElement>('[autofocus], input, select, textarea, button.primary, button');
    first?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && onClose) {
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  return (
    <div className="backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose?.()}>
      <div className={`dialog ${small ? 'small' : ''}`} style={wide ? { width: 'min(900px, calc(100vw - 32px))' } : undefined} role="dialog" aria-modal="true" aria-label={title} ref={ref}>
        <div className="dialog-head">
          {icon}
          <span>{title}</span>
        </div>
        <div className="dialog-body">{children}</div>
        {footer && <div className="dialog-foot">{footer}</div>}
      </div>
    </div>
  );
}
