import type { ProcedureId } from '@latentis/engine';

export const PROCEDURE_LABEL: Record<ProcedureId, string> = {
  pls: 'PLS-SEM algorithm',
  plsc: 'Consistent PLS-SEM algorithm',
  bootstrap: 'Bootstrapping',
  cbootstrap: 'Consistent bootstrapping',
  copula: 'Gaussian copula approach',
  ipma: 'Importance-performance map analysis',
  sampleSize: 'Minimum sample size',
};

/** Reports with t / p values for the diagram. */
export const hasInference = (p: ProcedureId) => p === 'bootstrap' || p === 'cbootstrap';
export const usesBootstrap = (p: ProcedureId) => p === 'bootstrap' || p === 'cbootstrap' || p === 'copula';
export const isConsistent = (p: ProcedureId) => p === 'plsc' || p === 'cbootstrap';
/** Procedures that estimate the model on data (everything except the sample size calculator). */
export const needsData = (p: ProcedureId) => p !== 'sampleSize';
