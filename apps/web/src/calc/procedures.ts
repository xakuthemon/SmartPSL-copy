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
};

/** Reports with t / p values for the diagram. */
export const hasInference = (p: ProcedureId) => p === 'bootstrap' || p === 'cbootstrap';
/** Procedures with bootstrap settings (Bootstrapping tab). */
export const usesBootstrap = (p: ProcedureId) => p === 'bootstrap' || p === 'cbootstrap' || p === 'copula' || p === 'mga' || p === 'cmga';
export const isConsistent = (p: ProcedureId) => p === 'plsc' || p === 'cbootstrap' || p === 'cmga' || p === 'cpermutation';
/** Multigroup procedures (compare data groups of the dataset). */
export const isGroupAnalysis = (p: ProcedureId) => p === 'mga' || p === 'cmga' || p === 'permutation' || p === 'cpermutation';
/** Procedures that estimate the model on data (everything except the sample size calculator). */
export const needsData = (p: ProcedureId) => p !== 'sampleSize';
/** Out-of-sample procedures (k-fold cross-validation). */
export const isCrossValidation = (p: ProcedureId) => p === 'predict' || p === 'cvpat';
/** Reports whose estimates are drawn on the model diagram; the others leave the diagram on the previous estimation. */
export const hasDiagramResults = (p: ProcedureId) => !(p === 'sampleSize' || p === 'predict' || p === 'cvpat' || p === 'modelComparison' || isGroupAnalysis(p));
