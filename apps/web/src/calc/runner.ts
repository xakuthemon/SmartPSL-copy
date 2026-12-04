import {
  buildGscaBootstrapReport,
  buildGscaReport,
  buildLogisticBootstrapReport,
  buildLogisticReport,
  buildPathModel,
  buildPcaReport,
  buildProcessReport,
  buildRegressionBootstrapReport,
  buildRegressionReport,
  estimateLogistic,
  estimatePathModel,
  gscaParamPlan,
  logisticParamPlan,
  prepareLogistic,
  processModel,
  regressionParamPlan,
  runGsca,
  runGscaSamples,
  runLogisticSamples,
  runPca,
  runProcessSamples,
  runRegressionSamples,
  buildCtaReport,
  buildFimixReport,
  buildNcaReport,
  buildPosReport,
  computeNca,
  createCta,
  createFimix,
  createNcaTest,
  createPos,
  fimixAssignment,
  fimixRepetition,
  finishFimix,
  finishNcaTest,
  finishPos,
  posIteration,
  posRandomStart,
  posVariableStart,
  runCtaSamples,
  runFimixSync,
  runNcaPermutations,
  summarizeCta,
  analyzeMga,
  analyzePermutation,
  buildBootstrapReport,
  buildCopulaReport,
  buildCvpatReport,
  buildIpmaReport,
  buildMgaReport,
  buildModelComparisonReport,
  buildPermutationReport,
  buildPlsReport,
  buildPredictReport,
  buildSampleSizeReport,
  compareModels,
  computeIpma,
  createBootstrapContext,
  createBootstrapJob,
  createPermutationContext,
  createPermutationJob,
  cvRepetition,
  CvpatAccumulator,
  groupPairs,
  groupSeed,
  groupWarnings,
  originalParameters,
  permutationLayout,
  permutationOriginal,
  permutationWarnings,
  PredictAccumulator,
  prepareCv,
  randomSeed,
  runGroups,
  runPlsAlgorithm,
  type BootstrapAnalysis,
  type BootstrapRaw,
  type CvContext,
  type GroupBootstrap,
  type GroupDef,
  type GroupRun,
  type PermutationPairResult,
  type PlsAlgorithmSettings,
  type PlsRun,
  type PredictSettings,
  type ProcedureId,
  type RepPrediction,
} from '@latentis/engine';
import { findDataset, findModel, useApp } from '../state/store';
import type { CalcSettings, DatasetItem, ModelItem, ReportItem } from '../state/types';
import { uid } from '../util/id';
import { groupRows, parsedDataset } from '../data/datasets';
import { toModelSpec, validate } from './modelSpec';
import { CancelledError, runBootstrapPool, runPermutationPool } from './pool';
import { isConsistent, isCrossValidation, isGroupAnalysis, isMethodBootstrap, PROCEDURE_LABEL, usesBootstrap } from './procedures';

function context(modelId: string) {
  const s = useApp.getState();
  const found = findModel(s.projects, modelId);
  if (!found) throw new Error('Model not found');
  const ds = findDataset(s.projects, found.model.datasetId);
  return { project: found.project, model: found.model, dataset: ds?.dataset ?? null };
}

function plsSettings(settings: CalcSettings, consistent = false): PlsAlgorithmSettings {
  const pls = { ...settings.pls };
  if (settings.initialWeightsMode === 'all') delete pls.initialWeights;
  if (!consistent) delete pls.connectAll;
  return pls;
}

function plsRun(model: ModelItem, settings: CalcSettings, data: ReturnType<typeof parsedDataset>, consistent = false, weighted = false): PlsRun {
  const weightName = weighted ? settings.weighting.variable || undefined : undefined;
  return runPlsAlgorithm({ data, model: toModelSpec(model), settings: plsSettings(settings, consistent), missing: settings.missing, consistent, weightName });
}

/** Report-name suffix of a weighted (WPLS) estimation. */
const weightedSuffix = (settings: CalcSettings) => (settings.weighting.variable ? `, weighted by ${settings.weighting.variable}` : '');

function predictSettings(settings: CalcSettings): PredictSettings {
  const { seedMode, ...ps } = settings.predict;
  return seedMode === 'random' ? { ...ps, seed: randomSeed() } : ps;
}

/** A model of the same project that uses the same dataset (CVPAT competitor, model comparison). */
function siblingModel(projectId: string, datasetId: string | null, id: string): ModelItem {
  const found = findModel(useApp.getState().projects, id);
  if (!found || found.project.id !== projectId) throw new Error('The model to compare with no longer exists.');
  if (found.model.datasetId !== datasetId) throw new Error(`Model "${found.model.name}" uses a different dataset; compared models must be estimated on the same data.`);
  return found.model;
}

type Progress = (done: number, total: number, phase: string) => void;

/** Runs the cross-validation repetitions with progress updates and cancellation between repetitions. */
async function crossValidate(ctx: CvContext, add: (reps: RepPrediction[]) => void, onProgress: Progress, signal: AbortSignal): Promise<void> {
  const R = ctx.ps.repetitions;
  onProgress(0, R, `Repetition 1 of ${R}`);
  await yieldToUi();
  for (let r = 0; r < R; r++) {
    if (signal.aborted) throw new CancelledError();
    add(cvRepetition(ctx, r));
    onProgress(r + 1, R, r + 1 < R ? `Repetition ${r + 2} of ${R}` : 'Building report');
    await yieldToUi();
  }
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
    modelSnapshot: JSON.parse(JSON.stringify({ name: model.name, type: model.type, constructs: model.constructs, paths: model.paths, notes: model.notes })),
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
  const run = plsRun(model, settings, parsedDataset(dataset), consistent, true);
  const label = PROCEDURE_LABEL[consistent ? 'plsc' : 'pls'];
  const data = buildPlsReport(run, `${model.name} — ${label}`, dataset.name);
  const rep = makeReport(model, project.id, consistent ? 'plsc' : 'pls', `${model.name} (${label}${weightedSuffix(settings)})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Importance-performance map analysis on the PLS-SEM estimates; indicator ranges come from the dataset's scale settings. */
export async function calculateIpma(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset), false, true);
  const ipma = computeIpma(run, { target: settings.ipma.target, scope: settings.ipma.scope, ranges: dataset.scale });
  const label = PROCEDURE_LABEL.ipma;
  const data = buildIpmaReport(run, ipma, `${model.name} — ${label}`, dataset.name);
  const rep = makeReport(model, project.id, 'ipma', `${model.name} (IPMA: ${ipma.target}${weightedSuffix(settings)})`, dataset.name, data);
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

/** PLSpredict: k-fold cross-validated predictions of the endogenous indicators (PLS-SEM, LM benchmark). */
export async function calculatePredict(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const pls = plsSettings(settings);
  const ctx = prepareCv({ data: parsedDataset(dataset), settings: pls, missing: settings.missing }, [{ spec: toModelSpec(model), label: model.name }], predictSettings(settings));
  const acc = new PredictAccumulator(ctx);
  await crossValidate(ctx, (reps) => acc.add(reps[0]), onProgress, signal);
  const label = PROCEDURE_LABEL.predict;
  const data = buildPredictReport(acc.result(), pls, settings.missing, `${model.name} — ${label}`, dataset.name);
  const rep = makeReport(model, project.id, 'predict', `${model.name} (${label})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** CVPAT: PLS-SEM losses vs the IA and LM benchmarks and, optionally, vs a competing model on the same folds. */
export async function calculateCvpat(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const pls = plsSettings(settings);
  const models = [{ spec: toModelSpec(model), label: model.name }];
  if (settings.cvpat.compareWith) {
    const other = siblingModel(project.id, model.datasetId, settings.cvpat.compareWith);
    models.push({ spec: toModelSpec(other), label: other.name });
  }
  const ctx = prepareCv({ data: parsedDataset(dataset), settings: pls, missing: settings.missing }, models, predictSettings(settings));
  const acc = new CvpatAccumulator(ctx);
  await crossValidate(ctx, (reps) => acc.add(reps), onProgress, signal);
  const name = models[1] ? `CVPAT vs ${models[1].label}` : 'CVPAT';
  const data = buildCvpatReport(acc.result(), pls, settings.missing, `${model.name} — ${name}`, dataset.name, settings.cvpat.alpha);
  const rep = makeReport(model, project.id, 'cvpat', `${model.name} (${name})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Model comparison: BIC, AIC and GM of a target construct across models estimated on the same data, with Akaike weights. */
export async function calculateModelComparison(modelId: string, settings: CalcSettings, onProgress: Progress): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const data = parsedDataset(dataset);
  const others = settings.modelComparison.others.filter((id) => id !== model.id).map((id) => siblingModel(project.id, model.datasetId, id));
  const list = [model, ...others];
  const entries: { label: string; run: PlsRun }[] = [];
  for (const [i, m] of list.entries()) {
    onProgress(i, list.length, `Estimating ${m.name}`);
    await yieldToUi();
    try {
      entries.push({ label: m.name, run: plsRun(m, settings, data) });
    } catch (e) {
      throw new Error(`Model "${m.name}": ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  const target = settings.modelComparison.target;
  const label = PROCEDURE_LABEL.modelComparison;
  const data2 = buildModelComparisonReport(compareModels(entries, target), plsSettings(settings), settings.missing, `${label} — ${target}`, dataset.name);
  const rep = makeReport(model, project.id, 'modelComparison', `${model.name} (${label}: ${target})`, dataset.name, data2);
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
  const run = plsRun(model, settings, parsedDataset(dataset), procedure === 'cbootstrap', procedure !== 'copula');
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
  const rep = makeReport(model, project.id, procedure, `${model.name} (${label}${procedure === 'copula' ? '' : weightedSuffix(settings)})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

const workerCount = (parallel: boolean) => (parallel ? Math.max(1, Math.min(16, navigator.hardwareConcurrency || 4)) : 1);

/** The selected data groups of the dataset as row subsets, in the order of the dataset's group list. */
function selectedGroups(dataset: DatasetItem, ids: string[]): GroupDef[] {
  const chosen = dataset.groups.filter((g) => ids.includes(g.id));
  if (chosen.length < ids.length) throw new Error('A selected data group no longer exists; check the group selection.');
  return chosen.map((g) => ({ name: g.name, rows: groupRows(dataset, g).flatMap((inGroup, i) => (inGroup ? [i] : [])) }));
}

/** Estimate the model in every selected group. */
function groupRuns(model: ModelItem, dataset: DatasetItem, settings: CalcSettings, consistent: boolean): { defs: GroupDef[]; runs: GroupRun[] } {
  const defs = selectedGroups(dataset, settings.groups.selected);
  const runs = runGroups({ data: parsedDataset(dataset), model: toModelSpec(model), settings: plsSettings(settings, consistent), missing: settings.missing, consistent, groups: defs });
  return { defs, runs };
}

const groupInfo = (defs: GroupDef[]) => defs.map((g) => ({ name: g.name, rows: g.rows.length }));

/** Bootstrap multigroup analysis: every group bootstrapped on its own random streams, all pairs compared. */
export async function calculateMga(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal, consistent: boolean): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  onProgress(0, 1, 'Estimating the groups');
  await yieldToUi();
  const { defs, runs } = groupRuns(model, dataset, settings, consistent);
  const bs = { ...settings.bootstrap, ciMethod: 'percentile' as const };
  if (bs.seedMode === 'random') bs.seed = randomSeed();
  const B = bs.subsamples;
  const boots: GroupBootstrap[] = [];
  for (const [g, r] of runs.entries()) {
    const job = createBootstrapJob(r.run, bs, groupSeed(bs.seed, g), undefined, false);
    const ctx = createBootstrapContext(job);
    const original = originalParameters(ctx, r.run);
    const res = await runBootstrapPool(job, B, ctx.P, original, {
      workers: workerCount(bs.parallel),
      jackknife: false,
      onProgress: (done) => onProgress(g * B + done, runs.length * B, `Group ${r.name}: bootstrap subsamples`),
      signal,
    });
    boots.push({
      name: r.name,
      n: r.run.prepared.n,
      raw: { B, P: ctx.P, defs: ctx.plan.defs, original, values: res.values, fit: null, originalFit: null, tStar: null, jackknife: null, failed: res.failed },
    });
  }
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const mga = analyzeMga(boots, { alpha: bs.alpha, testType: bs.testType }, groupWarnings(defs));
  const procedure = consistent ? 'cmga' : 'mga';
  const label = PROCEDURE_LABEL[procedure];
  const data = buildMgaReport(mga, runs, groupInfo(defs), bs, plsSettings(settings, consistent), settings.missing, consistent, `${model.name} — ${label}`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, procedure, `${model.name} (${consistent ? 'Consistent MGA' : 'MGA'}: ${defs.map((d) => d.name).join(', ')})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** Permutation multigroup analysis with MICOM: every pair of groups, the same permutations for both. */
export async function calculatePermutation(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal, consistent: boolean): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  onProgress(0, 1, 'Estimating the groups');
  await yieldToUi();
  const { defs, runs } = groupRuns(model, dataset, settings, consistent);
  const ps = { ...settings.permutation };
  if (ps.seedMode === 'random') ps.seed = randomSeed();
  const list = groupPairs(runs.length);
  const P = ps.permutations;
  const pairs: PermutationPairResult[] = [];
  for (const [k, [a, b]] of list.entries()) {
    const job = createPermutationJob(runs[a].run, runs[b].run, ps.seed);
    const ctx = createPermutationContext(job);
    const original = permutationOriginal(ctx);
    const res = await runPermutationPool(job, P, ctx.Q, {
      workers: workerCount(ps.parallel),
      onProgress: (done) => onProgress(k * P + done, list.length * P, `${runs[a].name} vs ${runs[b].name}: permutations`),
      signal,
    });
    pairs.push(
      analyzePermutation(permutationLayout(ctx), original, { values: res.values, count: P, failed: res.failed }, { a: runs[a].name, b: runs[b].name, nA: job.nA, nB: job.n - job.nA, alpha: ps.alpha, seed: ps.seed }),
    );
  }
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const procedure = consistent ? 'cpermutation' : 'permutation';
  const label = PROCEDURE_LABEL[procedure];
  const data = buildPermutationReport(pairs, runs, groupInfo(defs), ps, plsSettings(settings, consistent), settings.missing, consistent, `${model.name} — ${label}`, dataset.name, permutationWarnings(defs, pairs), performance.now() - t0);
  const rep = makeReport(model, project.id, procedure, `${model.name} (${consistent ? 'Consistent permutation' : 'Permutation'}: ${defs.map((d) => d.name).join(', ')})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

const seedOf = (s: { seedMode: 'fixed' | 'random'; seed: number }) => (s.seedMode === 'random' ? randomSeed() : s.seed);

/** Runs `step(from, to)` over [0, total) in chunks with progress updates and cancellation between chunks. */
async function chunked(total: number, chunk: number, step: (from: number, to: number) => void, onProgress: Progress, phase: string, signal: AbortSignal): Promise<void> {
  for (let from = 0; from < total; from += chunk) {
    if (signal.aborted) throw new CancelledError();
    const to = Math.min(total, from + chunk);
    step(from, to);
    onProgress(to, total, phase);
    await yieldToUi();
  }
}

/** Necessary condition analysis on the construct scores, with the permutation test of the effect sizes. */
export async function calculateNca(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset));
  const { seedMode, ...ns } = settings.nca;
  const seed = seedOf(settings.nca);
  let res = computeNca(run, { ...ns, seed, ranges: dataset.scale });
  if (ns.permutations > 0) {
    const ctx = createNcaTest(res);
    await chunked(ns.permutations, 500, (a, b) => runNcaPermutations(ctx, seed, a, b), onProgress, 'Permutations', signal);
    res = finishNcaTest(res, ctx);
  }
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildNcaReport(run, res, `${model.name} — ${PROCEDURE_LABEL.nca}`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, 'nca', `${model.name} (NCA: ${res.target})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** CTA-PLS: bootstrapped model-implied vanishing tetrads with Bonferroni-adjusted intervals. */
export async function calculateCta(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset));
  const { seedMode, ...cs } = settings.cta;
  const seed = seedOf(settings.cta);
  const ctx = createCta(run);
  const B = cs.subsamples;
  const values = new Float64Array(B * ctx.tetrads.length);
  if (ctx.tetrads.length) await chunked(B, 500, (a, b) => runCtaSamples(ctx, seed, a, b, values), onProgress, 'Bootstrap subsamples', signal);
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const res = summarizeCta(ctx, values, B, { ...cs, seed });
  const data = buildCtaReport(run, res, `${model.name} — ${PROCEDURE_LABEL.cta}`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, 'cta', `${model.name} (CTA-PLS)`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** FIMIX-PLS: EM repetitions from random starts, the best log-likelihood kept. */
export async function calculateFimix(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const run = plsRun(model, settings, parsedDataset(dataset));
  const { seedMode, ...fs } = settings.fimix;
  const ctx = createFimix(run, { ...fs, seed: seedOf(settings.fimix) });
  const R = fs.segments === 1 ? 1 : fs.repetitions;
  await chunked(R, 1, (r) => fimixRepetition(ctx, r), (done) => onProgress(done, R, done < R ? `Repetition ${done + 1} of ${R}` : 'Building report'), '', signal);
  const res = finishFimix(ctx);
  const data = buildFimixReport(run, res, `${model.name} — ${PROCEDURE_LABEL.fimix}`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, 'fimix', `${model.name} (FIMIX-PLS: ${fs.segments} segment${fs.segments === 1 ? '' : 's'})`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

/** PLS-POS: hill-climbing reassignment of the cases from a random, FIMIX-PLS or pre-segmentation start. */
export async function calculatePos(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const parsed = parsedDataset(dataset);
  const run = plsRun(model, settings, parsed);
  const { seedMode, ...ps } = settings.pos;
  const K = ps.segments;
  const N = run.prepared.n;
  const seed = seedOf(settings.pos);
  let initial: Int32Array;
  if (ps.start === 'fimix') {
    onProgress(0, 1, 'FIMIX-PLS initial separation');
    await yieldToUi();
    const { seedMode: fm, ...fs } = settings.fimix;
    initial = fimixAssignment(runFimixSync(run, { ...fs, segments: K, seed: seedOf(settings.fimix) }).best.P);
  } else if (ps.start === 'variable') {
    const k = parsed.names.indexOf(ps.variable);
    if (k < 0) throw new Error(`The pre-segmentation variable "${ps.variable}" is not in the dataset.`);
    initial = posVariableStart(Array.from(run.prepared.rowIndex, (i) => parsed.columns[k][i]), K, ps.variable);
  } else initial = posRandomStart(N, K, seed);
  const ctx = createPos(run, { ...ps, seed, target: ps.criterion === 'target' ? ps.target : undefined, variable: ps.start === 'variable' ? ps.variable : undefined }, initial);
  while (!ctx.converged && ctx.iterations < ps.maxIterations) {
    if (signal.aborted) throw new CancelledError();
    onProgress(ctx.iterations, ps.maxIterations, `Iteration ${ctx.iterations + 1} · objective ${ctx.objective.toFixed(4)}`);
    await yieldToUi();
    posIteration(ctx);
  }
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildPosReport(run, finishPos(ctx), `${model.name} — ${PROCEDURE_LABEL.pos}`, dataset.name, performance.now() - t0);
  const rep = makeReport(model, project.id, 'pos', `${model.name} (PLS-POS: ${K} segments)`, dataset.name, data);
  useApp.getState().addReport(rep);
  return rep;
}

// ---------------------------------------------------------------- regression, PROCESS, GSCA, PCA

/** Observed-variable path model on equal-weight construct scores. */
function pathModelOf(model: ModelItem, dataset: DatasetItem, settings: CalcSettings, process = false) {
  const m = process ? settings.process : settings.regression;
  return buildPathModel({ data: parsedDataset(dataset), model: toModelSpec(model), missing: settings.missing === 'pairwise' ? 'mean' : settings.missing, metric: m.metric, composite: m.composite });
}

const methodMissing = (settings: CalcSettings) => (settings.missing === 'pairwise' ? 'mean' : settings.missing);

function finish(model: ModelItem, projectId: string, procedure: ProcedureId, name: string, datasetName: string, data: ReportItem['data']): ReportItem {
  const rep = makeReport(model, projectId, procedure, name, datasetName, data);
  useApp.getState().addReport(rep);
  return rep;
}

const bootSettings = (settings: CalcSettings) => ({ subsamples: settings.bootstrap.subsamples, alpha: settings.bootstrap.alpha, testType: settings.bootstrap.testType, seed: seedOf(settings.bootstrap) });

/** OLS regression of every endogenous construct on its predecessors. */
export async function calculateRegression(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const pm = pathModelOf(model, dataset, settings);
  const est = estimatePathModel(pm, { hc: settings.regression.hc, alpha: settings.regression.alpha });
  const data = buildRegressionReport(pm, est, settings.regression, `${model.name} — ${PROCEDURE_LABEL.regression}`, dataset.name);
  return finish(model, project.id, 'regression', `${model.name} (${PROCEDURE_LABEL.regression})`, dataset.name, data);
}

export async function calculateRegressionBoot(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const pm = pathModelOf(model, dataset, settings);
  const est = estimatePathModel(pm, { hc: settings.regression.hc, alpha: settings.regression.alpha });
  const plan = regressionParamPlan(pm);
  const bs = bootSettings(settings);
  const values = new Float64Array(bs.subsamples * plan.defs.length);
  let failed = 0;
  await chunked(bs.subsamples, 250, (a, b) => (failed += runRegressionSamples(pm, plan, bs.seed, a, b, values)), onProgress, 'Bootstrap subsamples', signal);
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildRegressionBootstrapReport(pm, est, plan, values, failed, bs, `${model.name} — ${PROCEDURE_LABEL.regressionBoot}`, dataset.name, performance.now() - t0);
  return finish(model, project.id, 'regressionBoot', `${model.name} (${PROCEDURE_LABEL.regressionBoot})`, dataset.name, data);
}

function logisticModel(model: ModelItem, dataset: DatasetItem, settings: CalcSettings) {
  const pm = pathModelOf(model, dataset, settings);
  return prepareLogistic(pm);
}

export async function calculateLogistic(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const lm = logisticModel(model, dataset, settings);
  const eqs = estimateLogistic(lm, settings.logistic);
  const data = buildLogisticReport(lm, eqs, settings.logistic, `${model.name} — ${PROCEDURE_LABEL.logistic}`, dataset.name);
  return finish(model, project.id, 'logistic', `${model.name} (${PROCEDURE_LABEL.logistic})`, dataset.name, data);
}

export async function calculateLogisticBoot(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const lm = logisticModel(model, dataset, settings);
  const eqs = estimateLogistic(lm, settings.logistic);
  const P = logisticParamPlan(lm).length;
  const bs = bootSettings(settings);
  const values = new Float64Array(bs.subsamples * P);
  let failed = 0;
  await chunked(bs.subsamples, 100, (a, b) => (failed += runLogisticSamples(lm, settings.logistic, P, bs.seed, a, b, values)), onProgress, 'Bootstrap subsamples', signal);
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildLogisticBootstrapReport(lm, eqs, values, failed, bs, settings.logistic, `${model.name} — ${PROCEDURE_LABEL.logisticBoot}`, dataset.name, performance.now() - t0);
  return finish(model, project.id, 'logisticBoot', `${model.name} (${PROCEDURE_LABEL.logisticBoot})`, dataset.name, data);
}

/** PROCESS: OLS path model with bootstrap intervals of (conditional) indirect effects. */
export async function calculateProcess(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const pm = pathModelOf(model, dataset, settings, true);
  const { seedMode, metric, composite, ...ps } = settings.process;
  const s = { ...ps, seed: seedOf(settings.process) };
  const est = estimatePathModel(pm, { hc: s.hc, alpha: s.alpha });
  const info = processModel(pm, est, s);
  const Q = info.quantities.length;
  const values = new Float64Array(s.bootstrap * Q);
  let failed = 0;
  if (s.bootstrap > 0) await chunked(s.bootstrap, 250, (a, b) => (failed += runProcessSamples(pm, info, s.seed, a, b, values)), onProgress, 'Bootstrap samples', signal);
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildProcessReport(pm, est, s, values, failed, `${model.name} — ${PROCEDURE_LABEL.process}`, dataset.name, performance.now() - t0);
  return finish(model, project.id, 'process', `${model.name} (${PROCEDURE_LABEL.process})`, dataset.name, data);
}

const gscaRun = (model: ModelItem, dataset: DatasetItem, settings: CalcSettings) =>
  runGsca({ data: parsedDataset(dataset), model: toModelSpec(model), missing: methodMissing(settings), settings: settings.gsca });

export async function calculateGsca(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const run = gscaRun(model, dataset, settings);
  const data = buildGscaReport(run, `${model.name} — GSCA`, dataset.name);
  return finish(model, project.id, 'gsca', `${model.name} (GSCA)`, dataset.name, data);
}

export async function calculateGscaBoot(modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  const t0 = performance.now();
  await yieldToUi();
  const run = gscaRun(model, dataset, settings);
  const plan = gscaParamPlan(run);
  const bs = bootSettings(settings);
  const values = new Float64Array(bs.subsamples * plan.defs.length);
  let failed = 0;
  await chunked(bs.subsamples, 50, (a, b) => (failed += runGscaSamples(run, plan, bs.seed, a, b, values)), onProgress, 'Bootstrap subsamples', signal);
  onProgress(1, 1, 'Building report');
  await yieldToUi();
  const data = buildGscaBootstrapReport(run, plan, values, failed, bs, `${model.name} — ${PROCEDURE_LABEL.gscaBoot}`, dataset.name, performance.now() - t0);
  return finish(model, project.id, 'gscaBoot', `${model.name} (${PROCEDURE_LABEL.gscaBoot})`, dataset.name, data);
}

/** PCA of all indicators of the model's constructs. */
export async function calculatePca(modelId: string, settings: CalcSettings): Promise<ReportItem> {
  const { project, model, dataset } = context(modelId);
  if (!dataset) throw new Error('No dataset');
  await yieldToUi();
  const indicators = [...new Set(model.constructs.flatMap((c) => c.indicators))];
  const run = runPca(parsedDataset(dataset), indicators, methodMissing(settings), settings.pca);
  const data = buildPcaReport(run, `${model.name} — ${PROCEDURE_LABEL.pca}`, dataset.name);
  return finish(model, project.id, 'pca', `${model.name} (PCA)`, dataset.name, data);
}

function dispatch(procedure: ProcedureId, modelId: string, settings: CalcSettings, onProgress: Progress, signal: AbortSignal): Promise<ReportItem> {
  switch (procedure) {
    case 'regression':
      return calculateRegression(modelId, settings);
    case 'regressionBoot':
      return calculateRegressionBoot(modelId, settings, onProgress, signal);
    case 'logistic':
      return calculateLogistic(modelId, settings);
    case 'logisticBoot':
      return calculateLogisticBoot(modelId, settings, onProgress, signal);
    case 'process':
      return calculateProcess(modelId, settings, onProgress, signal);
    case 'gsca':
      return calculateGsca(modelId, settings);
    case 'gscaBoot':
      return calculateGscaBoot(modelId, settings, onProgress, signal);
    case 'pca':
      return calculatePca(modelId, settings);
    case 'bootstrap':
    case 'cbootstrap':
    case 'copula':
      return calculateBootstrap(modelId, settings, onProgress, signal, procedure);
    case 'mga':
    case 'cmga':
      return calculateMga(modelId, settings, onProgress, signal, procedure === 'cmga');
    case 'permutation':
    case 'cpermutation':
      return calculatePermutation(modelId, settings, onProgress, signal, procedure === 'cpermutation');
    case 'predict':
      return calculatePredict(modelId, settings, onProgress, signal);
    case 'cvpat':
      return calculateCvpat(modelId, settings, onProgress, signal);
    case 'modelComparison':
      return calculateModelComparison(modelId, settings, onProgress);
    case 'ipma':
      return calculateIpma(modelId, settings);
    case 'nca':
      return calculateNca(modelId, settings, onProgress, signal);
    case 'cta':
      return calculateCta(modelId, settings, onProgress, signal);
    case 'fimix':
      return calculateFimix(modelId, settings, onProgress, signal);
    case 'pos':
      return calculatePos(modelId, settings, onProgress, signal);
    case 'sampleSize':
      return calculateSampleSize(modelId, settings);
    default:
      return calculatePls(modelId, settings, isConsistent(procedure));
  }
}

/** Full calculation flow used by the setup dialog: run, progress dialog, open report. */
export async function startCalculation(procedure: ProcedureId, modelId: string, settings: CalcSettings): Promise<void> {
  const app = useApp.getState();
  app.setModelSettings(modelId, settings);
  const controller = new AbortController();
  const groups = isGroupAnalysis(procedure);
  const boot = usesBootstrap(procedure) && !groups;
  const cv = isCrossValidation(procedure);
  app.openDialog({
    kind: 'progress',
    title: PROCEDURE_LABEL[procedure],
    done: 0,
    total: boot
      ? settings.bootstrap.subsamples
      : cv
        ? settings.predict.repetitions
        : procedure === 'modelComparison'
          ? 1 + settings.modelComparison.others.length
          : procedure === 'cta'
            ? settings.cta.subsamples
            : procedure === 'nca'
              ? Math.max(1, settings.nca.permutations)
              : procedure === 'fimix'
                ? settings.fimix.repetitions
                : procedure === 'process'
                  ? Math.max(1, settings.process.bootstrap)
                  : isMethodBootstrap(procedure)
                    ? settings.bootstrap.subsamples
                    : 1,
    phase: boot || isMethodBootstrap(procedure) ? 'Preparing' : cv ? 'Preparing data' : groups ? 'Estimating the groups' : 'Estimating',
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
    const rep = await dispatch(procedure, modelId, settings, onProgress, controller.signal);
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
