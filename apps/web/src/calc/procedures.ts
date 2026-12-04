import type { ProcedureId } from '@latentis/engine';

export const PROCEDURE_LABEL: Record<ProcedureId, string> = {
  pls: 'PLS-SEM algorithm',
  plsc: 'Consistent PLS-SEM algorithm',
  bootstrap: 'Bootstrapping',
  cbootstrap: 'Consistent bootstrapping',
  copula: 'Gaussian copula approach',
  ipma: 'Importance-performance map analysis',
  sampleSize: 'Minimum sample size',
  predict: 'PLSpredict',
  cvpat: 'Cross-validated predictive ability test (CVPAT)',
  modelComparison: 'Model comparison',
  mga: 'Bootstrap multigroup analysis (MGA)',
  cmga: 'Consistent bootstrap multigroup analysis',
  permutation: 'Permutation multigroup analysis',
  cpermutation: 'Consistent permutation multigroup analysis',
  nca: 'Necessary condition analysis (NCA)',
  cta: 'Confirmatory tetrad analysis (CTA-PLS)',
  fimix: 'Finite mixture segmentation (FIMIX-PLS)',
  pos: 'Prediction-oriented segmentation (PLS-POS)',
  regression: 'Regression',
  regressionBoot: 'Regression bootstrapping',
  logistic: 'Logistic regression',
  logisticBoot: 'Logistic regression bootstrapping',
  process: 'PROCESS',
  gsca: 'Generalized structured component analysis (GSCA)',
  gscaBoot: 'GSCA bootstrapping',
  pca: 'Principal component analysis (PCA)',
  cbsem: 'CB-SEM algorithm',
  cbsemBoot: 'CB-SEM bootstrapping',
  cbsemInvariance: 'Multigroup CB-SEM and measurement invariance',
  cbsemCompare: 'Chi-square difference test',
};

/** Procedures of the model types added after PLS-SEM; they use the method settings dialog. */
export const isMethodProcedure = (p: ProcedureId) =>
  p === 'regression' ||
  p === 'regressionBoot' ||
  p === 'logistic' ||
  p === 'logisticBoot' ||
  p === 'process' ||
  p === 'gsca' ||
  p === 'gscaBoot' ||
  p === 'pca' ||
  p === 'cbsem' ||
  p === 'cbsemBoot' ||
  p === 'cbsemInvariance' ||
  p === 'cbsemCompare';
/** Resampling procedures of the method dialog that use the Bootstrapping tab. */
export const isMethodBootstrap = (p: ProcedureId) => p === 'regressionBoot' || p === 'logisticBoot' || p === 'gscaBoot' || p === 'cbsemBoot' || p === 'process';

/** Reports with t / p values for the diagram. */
export const hasInference = (p: ProcedureId) =>
  p === 'bootstrap' || p === 'cbootstrap' || p === 'regression' || p === 'regressionBoot' || p === 'logistic' || p === 'logisticBoot' || p === 'gscaBoot' || p === 'cbsem' || p === 'cbsemBoot';
/** Procedures with bootstrap settings (Bootstrapping tab). */
export const usesBootstrap = (p: ProcedureId) => p === 'bootstrap' || p === 'cbootstrap' || p === 'copula' || p === 'mga' || p === 'cmga';
export const isConsistent = (p: ProcedureId) => p === 'plsc' || p === 'cbootstrap' || p === 'cmga' || p === 'cpermutation';
/** Multigroup procedures (compare data groups of the dataset). */
export const isGroupAnalysis = (p: ProcedureId) => p === 'mga' || p === 'cmga' || p === 'permutation' || p === 'cpermutation';
/** Procedures that accept a case-weight variable (WPLS). */
export const supportsWeighting = (p: ProcedureId) => p === 'pls' || p === 'plsc' || p === 'bootstrap' || p === 'cbootstrap' || p === 'ipma';
/** Procedures that estimate the model on data (everything except the sample size calculator). */
export const needsData = (p: ProcedureId) => p !== 'sampleSize';
/** Out-of-sample procedures (k-fold cross-validation). */
export const isCrossValidation = (p: ProcedureId) => p === 'predict' || p === 'cvpat';
/** Reports whose estimates are drawn on the model diagram; the others leave the diagram on the previous estimation. */
export const hasDiagramResults = (p: ProcedureId) =>
  !(
    p === 'sampleSize' ||
    p === 'predict' ||
    p === 'cvpat' ||
    p === 'modelComparison' ||
    p === 'cta' ||
    p === 'fimix' ||
    p === 'pos' ||
    p === 'pca' ||
    p === 'cbsemInvariance' ||
    p === 'cbsemCompare' ||
    isGroupAnalysis(p)
  );
/** Segmentation procedures (FIMIX-PLS, PLS-POS): models without effect terms or two-stage HOCs. */
export const isSegmentation = (p: ProcedureId) => p === 'fimix' || p === 'pos';
