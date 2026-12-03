/** Commands sent from the menu bar to the model editor of the active tab. */
export type EditorCommand = 'copy' | 'cut' | 'paste' | 'delete' | 'selectAll' | 'rename' | 'zoomIn' | 'zoomOut' | 'fit' | 'autoLayout';

type Handler = (c: EditorCommand) => void;
let handler: Handler | null = null;

export function registerEditor(h: Handler): () => void {
  handler = h;
  return () => {
    if (handler === h) handler = null;
  };
}

export function editorCommand(c: EditorCommand): void {
  handler?.(c);
}
