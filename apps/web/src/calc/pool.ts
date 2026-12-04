import type { BootstrapJob, PermutationJob } from '@latentis/engine';

export interface PoolResult {
  values: Float64Array;
  fit: Float64Array | null;
  tStar: Float64Array | null;
  jackknife: Float64Array | null;
  failed: number;
}

export class CancelledError extends Error {
  constructor() {
    super('Calculation cancelled');
  }
}

/**
 * Runs bootstrap subsamples (and optionally the jackknife) in a pool of Web Workers,
 * one per CPU core. Subsample b always uses the same random stream, so the result does not
 * depend on the number of workers.
 */
export function runBootstrapPool(
  job: BootstrapJob,
  B: number,
  P: number,
  original: Float64Array,
  opts: { workers: number; jackknife: boolean; onProgress: (done: number, total: number, phase: string) => void; signal: AbortSignal },
): Promise<PoolResult> {
  return new Promise((resolve, reject) => {
    const nWorkers = Math.max(1, Math.min(opts.workers, B));
    const workers: Worker[] = [];
    const values = new Float64Array(B * P).fill(NaN);
    const fit = job.bollenStine ? new Float64Array(B * 6).fill(NaN) : null;
    const tStar = job.studentizedInner > 0 ? new Float64Array(B * P).fill(NaN) : null;
    const jackknife = opts.jackknife ? new Float64Array(job.n * P).fill(NaN) : null;
    const chunk = Math.max(5, Math.min(250, Math.ceil(B / (nWorkers * 16))));
    const queue: { type: 'chunk' | 'jack'; start: number; count: number }[] = [];
    for (let s = 0; s < B; s += chunk) queue.push({ type: 'chunk', start: s, count: Math.min(chunk, B - s) });
    if (jackknife) {
      const jc = Math.max(5, Math.ceil(job.n / (nWorkers * 8)));
      for (let s = 0; s < job.n; s += jc) queue.push({ type: 'jack', start: s, count: Math.min(jc, job.n - s) });
    }
    const totalUnits = B + (jackknife ? job.n : 0);
    let done = 0;
    let failed = 0;
    let pending = queue.length;
    let finished = false;
    const finish = (err?: Error) => {
      if (finished) return;
      finished = true;
      workers.forEach((w) => w.terminate());
      if (err) reject(err);
      else resolve({ values, fit, tStar, jackknife, failed });
    };
    opts.signal.addEventListener('abort', () => finish(new CancelledError()));
    const feed = (w: Worker) => {
      const task = queue.shift();
      if (task) w.postMessage(task);
    };
    for (let i = 0; i < nWorkers; i++) {
      const w = new Worker(new URL('./bootstrap.worker.ts', import.meta.url), { type: 'module' });
      workers.push(w);
      w.onerror = (e) => finish(new Error(e.message || 'Worker error'));
      w.onmessage = (e: MessageEvent) => {
        const m = e.data;
        if (m.type === 'ready') feed(w);
        else if (m.type === 'progress') {
          done += m.delta;
          opts.onProgress(Math.min(done, totalUnits), totalUnits, done < B ? 'Bootstrap subsamples' : 'Jackknife');
        } else if (m.type === 'chunk') {
          values.set(m.values, m.start * P);
          if (fit && m.fit) fit.set(m.fit, m.start * 6);
          if (tStar && m.tStar) tStar.set(m.tStar, m.start * P);
          failed += m.failed;
          if (--pending === 0) finish();
          else feed(w);
        } else if (m.type === 'jack') {
          jackknife!.set(m.values, m.start * P);
          done += m.count;
          opts.onProgress(Math.min(done, totalUnits), totalUnits, 'Jackknife');
          if (--pending === 0) finish();
          else feed(w);
        } else if (m.type === 'error') finish(new Error(m.message));
      };
      w.postMessage({ type: 'init', job, original });
    }
  });
}

/**
 * Runs the permutations of one pair of groups in a pool of Web Workers. Permutation p always uses
 * the same random stream, so the result does not depend on the number of workers.
 */
export function runPermutationPool(
  job: PermutationJob,
  count: number,
  Q: number,
  opts: { workers: number; onProgress: (done: number, total: number) => void; signal: AbortSignal },
): Promise<{ values: Float64Array; failed: number }> {
  return new Promise((resolve, reject) => {
    const nWorkers = Math.max(1, Math.min(opts.workers, count));
    const workers: Worker[] = [];
    const values = new Float64Array(count * Q).fill(NaN);
    const chunk = Math.max(5, Math.min(100, Math.ceil(count / (nWorkers * 8))));
    const queue: { start: number; count: number }[] = [];
    for (let s = 0; s < count; s += chunk) queue.push({ start: s, count: Math.min(chunk, count - s) });
    let done = 0;
    let failed = 0;
    let pending = queue.length;
    let finished = false;
    const finish = (err?: Error) => {
      if (finished) return;
      finished = true;
      workers.forEach((w) => w.terminate());
      if (err) reject(err);
      else resolve({ values, failed });
    };
    opts.signal.addEventListener('abort', () => finish(new CancelledError()));
    const feed = (w: Worker) => {
      const task = queue.shift();
      if (task) w.postMessage({ type: 'pchunk', ...task });
    };
    for (let i = 0; i < nWorkers; i++) {
      const w = new Worker(new URL('./bootstrap.worker.ts', import.meta.url), { type: 'module' });
      workers.push(w);
      w.onerror = (e) => finish(new Error(e.message || 'Worker error'));
      w.onmessage = (e: MessageEvent) => {
        const m = e.data;
        if (m.type === 'ready') feed(w);
        else if (m.type === 'progress') {
          done += m.delta;
          opts.onProgress(Math.min(done, count), count);
        } else if (m.type === 'pchunk') {
          values.set(m.values, m.start * Q);
          failed += m.failed;
          if (--pending === 0) finish();
          else feed(w);
        } else if (m.type === 'error') finish(new Error(m.message));
      };
      w.postMessage({ type: 'pinit', job });
    }
  });
}
