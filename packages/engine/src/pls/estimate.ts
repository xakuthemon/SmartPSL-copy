/**
 * Full PLS-SEM estimation from a correlation matrix (data-free, used by every stage and by
 * resampling). With `consistent` the PLSc correction (Dijkstra & Henseler 2015) is applied.
 */
import type { Mat } from '../linalg';
import { plsCore, type CoreModel, type CoreResult, type PlsAlgorithmSettings } from './core';
import { consistentCorrection, type ConsistentCorrection } from './consistent';
import { impliedConstructCorrelations, structuralModel, type StructuralResult } from './structural';
import {
  fitIndices,
  htmtMatrix,
  impliedIndicatorCorrelation,
  minimumSampleSize,
  outerVif,
  reliability,
  rmsTheta,
  selectionCriteria,
  type FitIndices,
  type Reliability,
  type SelectionCriteria,
} from './quality';

export interface EstimateOptions {
  fit?: boolean;
  history?: boolean;
  htmt2?: boolean;
  selection?: boolean;
  /** Consistent PLS (PLSc). */
  consistent?: boolean;
}

export interface PlsEstimates {
  core: CoreModel;
  n: number;
  S: Mat;
  pls: CoreResult;
  /**
   * Loadings (p x J) and construct correlations used for all results: composite values for PLS,
   * consistent loadings and disattenuated correlations for PLSc.
   */
  lv: { SW: Mat; C: Mat };
  consistent?: ConsistentCorrection;
  structural: StructuralResult;
  /** Standardized path coefficients when effect terms were rescaled (see pipeline). */
  standardizedB?: Mat;
  reliability: Reliability[];
  htmt: Mat;
  htmt2?: Mat;
  outerVif: number[][];
  fit?: {
    saturated: FitIndices;
    estimated: FitIndices;
    rmsTheta: number;
    impliedSaturated: Mat;
    impliedEstimated: Mat;
    impliedConstructs: Mat;
  };
  selection?: (SelectionCriteria | null)[];
  minSample: { betaMin: number; zSum: number; nMin: number };
}

export function estimateFromCorrelation(S: Mat, n: number, core: CoreModel, settings: PlsAlgorithmSettings, opts: EstimateOptions = {}): PlsEstimates {
  const pls = plsCore(S, core, settings, opts.history ?? false);
  let lv = { SW: pls.SW, C: pls.C };
  let cons: ConsistentCorrection | undefined;
  if (opts.consistent) {
    cons = consistentCorrection(S, pls, core);
    lv = { SW: cons.SW, C: cons.C };
  }
  const structural = structuralModel(lv.C, core, n);
  const rel = reliability(S, pls.weights, lv.SW, core);
  const out: PlsEstimates = {
    core,
    n,
    S,
    pls,
    lv,
    consistent: cons,
    structural,
    reliability: rel,
    htmt: htmtMatrix(S, core, 'htmt'),
    outerVif: outerVif(S, core),
    minSample: minimumSampleSize(structural.B),
  };
  if (opts.htmt2) out.htmt2 = htmtMatrix(S, core, 'htmt2');
  if (opts.selection) out.selection = selectionCriteria(lv.C, core, n);
  if (opts.fit) {
    const impliedConstructs = impliedConstructCorrelations(lv.C, structural.B, structural.r2, core);
    const impliedSaturated = impliedIndicatorCorrelation(S, lv.SW, lv.C, core);
    const impliedEstimated = impliedIndicatorCorrelation(S, lv.SW, impliedConstructs, core);
    out.fit = {
      saturated: fitIndices(S, impliedSaturated, n),
      estimated: fitIndices(S, impliedEstimated, n),
      rmsTheta: rmsTheta(S, lv.SW, lv.C, core),
      impliedSaturated,
      impliedEstimated,
      impliedConstructs,
    };
  }
  return out;
}
