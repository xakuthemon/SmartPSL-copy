/**
 * CB-SEM / CFA settings (lavaan conventions).
 */

/**
 * ML – maximum likelihood (normal theory); MLM – ML with Satorra–Bentler scaled test and robust SEs;
 * MLMVS – ML with mean- and variance-adjusted (Satterthwaite) test; MLMV – ML with scaled-and-shifted test;
 * MLR – ML with Yuan–Bentler (T2*) scaled test and Huber–White SEs; GLS – generalized least squares;
 * WLS – asymptotically distribution-free weighted least squares; DWLS – diagonally weighted least squares;
 * ULS – unweighted least squares.
 */
export type CbsemEstimator = 'ML' | 'MLM' | 'MLMVS' | 'MLMV' | 'MLR' | 'GLS' | 'WLS' | 'DWLS' | 'ULS';

export interface CbsemSettings {
  estimator: CbsemEstimator;
  maxIterations: number;
  /** Stop when the largest absolute gradient element is below this value. */
  gradientTolerance: number;
  /** Stop when the relative change of the discrepancy function is below this value. */
  functionTolerance: number;
  /** marker: first loading of every factor fixed to 1; unitVariance: factor variances fixed to 1. */
  identification: 'marker' | 'unitVariance';
  /** normal: the likelihood uses N (lavaan default); wishart: N − 1. */
  likelihood: 'normal' | 'wishart';
  /** Observed indicator means and intercepts in the model. */
  meanStructure: boolean;
  /** 1 − confidence level of the parameter confidence intervals. */
  alpha: number;
}

export const DEFAULT_CBSEM_SETTINGS: CbsemSettings = {
  estimator: 'ML',
  maxIterations: 1000,
  gradientTolerance: 1e-6,
  functionTolerance: 1e-9,
  identification: 'marker',
  likelihood: 'normal',
  meanStructure: false,
  alpha: 0.05,
};

export const ESTIMATOR_LABEL: Record<CbsemEstimator, string> = {
  ML: 'ML (maximum likelihood)',
  MLM: 'MLM (Satorra–Bentler scaled test, robust SEs)',
  MLMVS: 'MLMVS (mean- and variance-adjusted test)',
  MLMV: 'MLMV (scaled-and-shifted test)',
  MLR: 'MLR (Yuan–Bentler scaled test, Huber–White SEs)',
  GLS: 'GLS (generalized least squares)',
  WLS: 'WLS (asymptotically distribution-free)',
  DWLS: 'DWLS (diagonally weighted least squares)',
  ULS: 'ULS (unweighted least squares)',
};
