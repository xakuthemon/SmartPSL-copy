import {
  buildBootstrapReport,
  buildPlsReport,
  createBootstrapContext,
  createBootstrapJob,
  estimateFromCorrelation,
  originalParameters,
  randomSeed,
  runPlsAlgorithm,
  type BootstrapRaw,
  type PlsRun,
} from '@latentis/engine';
import { findDataset, findModel, useApp } from '../state/store';
import type { CalcSettings, ModelItem, ReportItem } from '../state/types';
import { uid } from '../util/id';
import { parsedDataset } from '../data/datasets';
import { toModelSpec, validate } from './modelSpec';
import { CancelledError, runBootstrapPool } from './pool';

function context(modelId: string) {
  const s = useApp.getState();
  const found = findModel(s.projects, modelId);
  if (!found) throw new Error('Model not found');
  const ds = findDataset(s.projects, found.model.datasetId);
  return { project: found.project, model: found.model, dataset: ds?.dataset ?? null };
}

function plsRun(model: ModelItem, settings: CalcSettings, data: ReturnType<typeof parsedDataset>): PlsRun {
  const pls = { ...settings.pls };
  if (settings.initialWeightsMode === 'all') delete pls.initialWeights;
  return runPlsAlgorithm({ data, model: toModelSpec(model), settings: pls, missing: settings.missing });
}

function makeReport(model: ModelItem, projectId: string, procedure: 'pls' | 'bootstrap', name: string, datasetName: string, data: ReportItem['data']): ReportItem {
  return {
    id: uid('rep'),
    projectId,
    modelId: model.id,
    name,
    procedure,
    createdAt: new Date().toISOString(),
    modelVersion: model.version,
    modelSnapshot: JSON.parse(JSON.stringify({ name: model.name, constructs: model.constructs, paths: model.paths, notes: model.notes })),
    datasetName,
    data,
  };
}

/** Returns blocking issues (errors) or null when the model can be estimated. */
export function preflight(modelId: string) {
  const { model, dataset } = context(modelId);
  return validate(model, dataset);
}

export async function calculatePls(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await new Promise((r) => setTimeout(r, 10));
  const run = plsRun(model, settings, parsedDataset(dataset));
  const data = buildPlsReport(run, `${model.name} — PLS-SEM algorithm`, dataset.name);
  const rep = makeReport(model, project.id, 'pls', `${model.name} (PLS-SEM algorithm)`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

export async function calculateBootstrap(modelId: string, settings: CalcSettings, onProgress: (done: number, total: number, phase: string) => void, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  const run = plsRun(model, settings, parsedDataset(dataset));
  const bs = { ...settings.bootstrap };
  if (bs.seedMode === 'random') bs.seed = randomSeed();
  const job = createBootstrapJob(run, bs, bs.seed);
  const ctx = createBootstrapContext(job);
  const est0 = estimateFromCorrelation(run.estimates.S, run.prepared.n, ctx.core, run.settings, { htmt2: bs.amount === 'complete' });
  const original = originalParameters(ctx, est0);
  const workers = bs.parallel ? Math.max(1, Math.min(16, navigator.hardwareConcurrency || 4)) : 1;
  const res = await runBootstrapPool(job, bs.subsamples, ctx.P, original, { workers, jackknife: bs.ciMethod === 'bca', onProgress, signal });
  onProgress(1, 1, 'Building report');
  await new Promise((r) => setTimeout(r, 10));
  const f = run.estimates.fit;
  const raw: BootstrapRaw = {
    B: bs.subsamples,
    P: ctx.P,
    defs: ctx.plan.defs,
    original,
    values: res.values,
    fit: res.fit,
    originalFit: f ? [f.saturated.srmr, f.saturated.dUls, f.saturated.dG, f.estimated.srmr, f.estimated.dUls, f.estimated.dG] : null,
    tStar: res.tStar,
    jackknife: res.jackknife,
    failed: res.failed,
  };
  const data = buildBootstrapReport(run, raw, bs, `${model.name} — Bootstrapping`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, 'bootstrap', `${model.name} (Bootstrapping)`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Full calculation flow used by the setup dialog: run, progress dialog, open report. */
export async function startCalculation(procedure: 'pls' | 'bootstrap', modelId: string, settings: CalcSettings): Promise<void> {
  const app = useApp.getState();
  app.setModelSettings(modelId, settings);
  const controller = new AbortController();
  app.openDialog({
    kind: 'progress',
    title: procedure === 'pls' ? 'PLS-SEM algorithm' : 'Bootstrapping',
    done: 0,
    total: procedure === 'pls' ? 1 : settings.bootstrap.subsamples,
    phase: procedure === 'pls' ? 'Estimating' : 'Preparing',
    onCancel: () => controller.abort(),
  });
  let lastUpdate = 0;
  const onProgress = (done: number, total: number, phase: string) => {
    const t = performance.now();
    if (t - lastUpdate < 80 && done < total) return;
    lastUpdate = t;
    const d = useApp.getState().dialog;
    if (d?.kind === 'progress') useApp.setState({ dialog: { ...d, done, total, phase } });
  };
  try {
    const rep = procedure === 'pls' ? await calculatePls(modelId, settings) : await calculateBootstrap(modelId, settings, onProgress, controller.signal);
    useApp.getState().closeDialog();
    if (settings.openReport) useApp.getState().openTab('report', rep.id, rep.projectId);
    useApp.getState().showToast(`${rep.name} finished`);
  } catch (e) {
    if (e instanceof CancelledError) {
      useApp.getState().closeDialog();
      useApp.getState().showToast('Calculation cancelled');
      return;
    }
    useApp.getState().openDialog({ kind: 'error', title: 'Calculation failed', message: e instanceof Error ? e.message : String(e) });
  }
}
