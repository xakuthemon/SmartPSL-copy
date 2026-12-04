/// <reference lib="webworker" />
import {
  createBootstrapContext,
  createPermutationContext,
  runJackknife,
  runPermutations,
  runSubsamples,
  type BootstrapContext,
  type BootstrapJob,
  type PermutationContext,
  type PermutationJob,
} from '@latentis/engine';

/** Bootstrap subsamples and jackknife (init / chunk / jack) or permutations of two groups (pinit / pchunk). */
type Msg =
  | { type: 'init'; job: BootstrapJob; original: Float64Array | null }
  | { type: 'chunk'; start: number; count: number }
  | { type: 'jack'; start: number; count: number }
  | { type: 'pinit'; job: PermutationJob }
  | { type: 'pchunk'; start: number; count: number };

let ctx: BootstrapContext | null = null;
let pctx: PermutationContext | null = null;
let original: Float64Array | null = null;

self.onmessage = (e: MessageEvent<Msg>) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      ctx = createBootstrapContext(m.job);
      original = m.original;
      (self as unknown as Worker).postMessage({ type: 'ready' });
      return;
    }
    if (m.type === 'pinit') {
      pctx = createPermutationContext(m.job);
      (self as unknown as Worker).postMessage({ type: 'ready' });
      return;
    }
    if (m.type === 'pchunk') {
      if (!pctx) throw new Error('worker not initialised');
      let last = 0;
      const res = runPermutations(pctx, m.start, m.count, (done) => {
        (self as unknown as Worker).postMessage({ type: 'progress', delta: done - last });
        last = done;
      });
      (self as unknown as Worker).postMessage({ type: 'pchunk', ...res }, [res.values.buffer]);
      return;
    }
    if (!ctx) throw new Error('worker not initialised');
    if (m.type === 'chunk') {
      let last = 0;
      const res = runSubsamples(ctx, m.start, m.count, original, (done) => {
        (self as unknown as Worker).postMessage({ type: 'progress', delta: done - last });
        last = done;
      });
      const transfer: Transferable[] = [res.values.buffer];
      if (res.fit) transfer.push(res.fit.buffer);
      if (res.tStar) transfer.push(res.tStar.buffer);
      (self as unknown as Worker).postMessage({ type: 'chunk', ...res }, transfer);
    } else if (m.type === 'jack') {
      const values = runJackknife(ctx, m.start, m.count);
      (self as unknown as Worker).postMessage({ type: 'jack', start: m.start, count: m.count, values }, [values.buffer]);
    }
  } catch (err) {
    (self as unknown as Worker).postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
