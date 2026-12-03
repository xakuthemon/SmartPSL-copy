import {
  buildBootstrapReport,
  buildCopulaReport,
  buildIpmaReport,
  buildPlsReport,
  buildSampleSizeReport,
  computeIpma,
  createBootstrapContext,
  createBootstrapJob,
  originalParameters,
  randomSeed,
  runPlsAlgorithm,
  type BootstrapAnalysis,
  type BootstrapRaw,
  type PlsRun,
  type ProcedureId,
} from '@latentis/engine';
import { findDataset, findModel, useApp } from '../state/store';
import type { CalcSettings, ModelItem, ReportItem } from '../state/types';
import { uid } from '../util/id';
import { parsedDataset } from '../data/datasets';
import { toModelSpec, validate } from './modelSpec';
import { CancelledError, runBootstrapPool } from './pool';
import { isConsistent, PROCEDURE_LABEL, usesBootstrap } from './procedures';

function context(modelId: string) {
  const s = useApp.getState();
  const found = findModel(s.projects, modelId);
  if (!found) throw new Error('Model not found');
  const ds = findDataset(s.projects, found.model.datasetId);
  return { project: found.project, model: found.model, dataset: ds?.dataset ?? null };
}

function plsRun(model: ModelItem, settings: CalcSettings, data: ReturnType<typeof parsedDataset>, consistent = false): PlsRun {
  const pls = { ...settings.pls };
  if (settings.initialWeightsMode === 'all') delete pls.initialWeights;
  if (!consistent) delete pls.connectAll;
  return runPlsAlgorithm({ data, model: toModelSpec(model), settings: pls, missing: settings.missing, consistent });
}

const yieldToUi = () => new Promise((r) => setTimeout(r, 10));

function makeReport(model: ModelItem, projectId: string, procedure: ProcedureId, name: string, datasetName: string, data: ReportItem['data']): ReportItem {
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

/** PLS-SEM or consistent PLS-SEM algorithm. */
export async function calculatePls(modelId: string, settings: CalcSettings, consistent = false): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset), consistent);
  const label = PROCEDURE_LABEL[consistent ? 'plsc' : 'pls'];
  const data = buildPlsReport(run, `${model.name} — ${label}`, dataset.name);
  const rep = makeReport(model, project.id, consistent ? 'plsc' : 'pls', `${model.name} (${label})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Importance-performance map analysis on the PLS-SEM estimates; indicator ranges come from the dataset's scale settings. */
export async function calculateIpma(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset));
  const ipma = computeIpma(run, { target: settings.ipma.target, scope: settings.ipma.scope, ranges: dataset.scale });
  const label = PROCEDURE_LABEL.ipma;
  const data = buildIpmaReport(run, ipma, `${model.name} — ${label}`, dataset.name);
  const rep = makeReport(model, project.id, 'ipma', `${model.name} (IPMA: ${ipma.target})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Minimum sample size (inverse square root method); needs no data. */
export async function calculateSampleSize(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  await yieldToUi();
  const label = PROCEDURE_LABEL.sampleSize;
  const data = buildSampleSizeReport(settings.sampleSize, `${model.name} — ${label}`);
  const rep = makeReport(model, project.id, 'sampleSize', `${model.name} (${label})`, dataset?.name ?? '—', data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Bootstrapping, consistent bootstrapping (PLSc in every subsample) and the bootstrapped Gaussian copula approach. */
export async function calculateBootstrap(
  modelId: string,
  settings: CalcSettings,
  onProgress: (done: number, total: number, phase: string) => void,
  signal: AbortSignal,
  procedure: 'bootstrap' | 'cbootstrap' | 'copula' = 'bootstrap',
): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  const run = plsRun(model, settings, parsedDataset(dataset), procedure === 'cbootstrap');
  const bs = { ...settings.bootstrap };
  if (bs.seedMode === 'random') bs.seed = randomSeed();
  const analysis: BootstrapAnalysis | undefined = procedure === 'copula' ? { kind: 'copula', targets: [...settings.copula.targets] } : undefined;
  const job = createBootstrapJob(run, bs, bs.seed, analysis);
  const ctx = createBootstrapContext(job);
  const original = originalParameters(ctx, run);
  const workers = bs.parallel ? Math.max(1, Math.min(16, navigator.hardwareConcurrency || 4)) : 1;
  const res = await runBootstrapPool(job, bs.subsamples, ctx.P, original, { workers, jackknife: bs.ciMethod === 'bca', onProgress, signal });
  onProgress(1, 1, 'Building report');
  await yieldToUi();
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
  const label = PROCEDURE_LABEL[procedure];
  const title = `${model.name} — ${label}`;
  const data = analysis ? buildCopulaReport(run, raw, bs, analysis, title, dataset.name, performance.now() - t0) : buildBootstrapReport(run, raw, bs, title, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, procedure, `${model.name} (${label})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Full calculation flow used by the setup dialog: run, progress dialog, open report. */
export async function startCalculation(procedure: ProcedureId, modelId: string, settings: CalcSettings): Promise<void> {
  const app = useApp.getState();
  app.setModelSettings(modelId, settings);
  const controller = new AbortController();
  const boot = usesBootstrap(procedure);
  app.openDialog({
    kind: 'progress',
    title: PROCEDURE_LABEL[procedure],
    done: 0,
    total: boot ? settings.bootstrap.subsamples : 1,
    phase: boot ? 'Preparing' : 'Estimating',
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
    const rep =
      procedure === 'bootstrap' || procedure === 'cbootstrap' || procedure === 'copula'
        ? await calculateBootstrap(modelId, settings, onProgress, controller.signal, procedure)
        : procedure === 'ipma'
          ? await calculateIpma(modelId, settings)
          : procedure === 'sampleSize'
            ? await calculateSampleSize(modelId, settings)
            : await calculatePls(modelId, settings, isConsistent(procedure));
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
