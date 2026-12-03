# Decisions log

Every choice that SmartPLS does not document, or that the specification marks **[VERIFY]**, is listed
here with what the code does today. Items stay **[VERIFY]** until a golden file confirms them.
"Option" means the alternative can already be selected in the calculation dialog or engine settings.

Status legend: **[VERIFY]** – open, needs a golden file or your answer · **spec** – implemented exactly as the
specification states · **design** – our own product decision (no numerical effect).

## 1. Data

| # | Topic | What the code does | Status |
|---|---|---|---|
| D1 | Missing-value treatment | Options: mean replacement (**default**), casewise deletion, pairwise deletion. Mean replacement uses the mean of the available values of the column, computed once on the whole dataset before any resampling. | [VERIFY] default; [VERIFY] whether SmartPLS re-imputes inside each bootstrap subsample (we do not) |
| D2 | Pairwise deletion | Correlations from pairwise complete observations; construct scores from mean-imputed data; *n* reported = all rows. Bollen–Stine fit bootstrap is not available (needs complete data); a note is shown. | [VERIFY] |
| D3 | Missing-value marker | Import default = empty cells only; the user can enter any marker (e.g. `-99`). Non-numeric cells are treated as missing and reported by the model check. | [VERIFY] SmartPLS import default |
| D4 | Descriptives list | Missing, mean, median, observed min, observed max, standard deviation, excess kurtosis, skewness, Cramér–von Mises statistic and p value. | [VERIFY] list |
| D5 | SD | Divisor *n* − 1. | spec |
| D6 | Skewness / excess kurtosis | Bias-adjusted estimators G1 / G2 (as Excel `SKEW`/`KURT`, SPSS). Population estimators g1 / g2 exist in the engine (`MomentEstimator = 'population'`). | [VERIFY] |
| D7 | Cramér–von Mises | Composite normality test with estimated mean and SD; statistic *W*; p value from the Stephens (1974) approximation on *W*·(1 + 0.5/*n*) (identical to R `nortest::cvm.test`). Not computed for *n* < 8. | [VERIFY] statistic shown (W or modified W) and p-value approximation |
| D8 | Median / quantiles | Linear interpolation (Hyndman–Fan type 7). | [VERIFY] (only matters for bootstrap CIs, see B7) |
| D9 | Scale min / max | Default = observed min / max; editable per indicator in the data view. Stored for IPMA (phase 2); no effect on PLS-SEM. | design |
| D10 | Indicator correlations (data view) | Pearson, pairwise complete observations, all numeric columns. | [VERIFY] |
| D11 | Data groups | By a categorical variable (one group per value, ≤ 30 values) or by a rule: `variable op number` with `= == != <> < <= > >=`, combined with `AND`, `OR` and parentheses. Group sizes are shown. Used from phase 4 (MGA, permutation, MICOM). | design |
| D12 | Delimiter / decimal separator | Delimiter auto-detected among `,` `;` tab space `|` (or set manually); decimal separator `.` by default, `,` selectable. | design |

## 2. PLS-SEM algorithm

| # | Topic | What the code does | Status |
|---|---|---|---|
| P1 | Weighting scheme | Path (**default**), factor, PCA as specified. **Centroid** is offered additionally (published variant, Wold 1982). | spec + design |
| P2 | PCA scheme | Non-iterative: each block's weights = first eigenvector of the block correlation matrix, sign aligned with the initial weights, rescaled to unit variance. | [VERIFY] |
| P3 | Stop criterion | Σ over all outer weights of \|w(t) − w(t−1)\| < 10^−7; max. 3000 iterations; 0 iterations = sum scores (equal weights). Changes of every iteration are reported. | spec |
| P4 | Non-convergence | Results are reported with a warning in the execution log. | [VERIFY] |
| P5 | Initial weights | All +1 (default) or set individually per construct/indicator in the dialog. | spec |
| P6 | Single-indicator constructs | Weight ±1 (sign of the covariance with the inner proxy), loading = correlation with the score; α = ρA = ρC = AVE = 1. | spec |
| P7 | Results metric | Standardized (**default**), unstandardized, mean-centred. Unstandardized: outer weights rescaled to sum to 1 per construct and applied to the raw (or mean-centred) indicators; paths and intercepts by OLS on these scores. Reported in "Final results → Unstandardized". | [VERIFY] |
| P8 | Latent variable covariances | Equal to the correlations (standardized scores). | [VERIFY] |
| P9 | Model check | Errors: no constructs, duplicate names, construct without indicators, indicator twice in the same construct, unknown indicator, self-loop, reciprocal paths, cycles (only recursive models), unconnected constructs, too few cases. Warnings: missing values, non-numeric cells, duplicate paths, single-indicator formative construct. The same indicator **may** be used by several constructs (needed for repeated-indicator HOCs). | design |
| P10 | Weighting variable (WPLS) | Not active in phase 1 (tab disabled, scheduled for phase 5). | design |

## 3. Results of the PLS-SEM algorithm

| # | Topic | What the code does | Status |
|---|---|---|---|
| R1 | Effects | Specific indirect effects for every path of length ≥ 2 (listed individually), total indirect, total = (I − B)^−1 − I. | spec |
| R2 | R², adjusted R², f², VIF | As in the specification (f² from OLS on the full-model scores without re-estimation). | spec |
| R3 | α, ρA, ρC, AVE | As in the specification; reflective constructs only, formative blank. | spec |
| R4 | HTMT / HTMT2 | Absolute indicator correlations, arithmetic (HTMT) or geometric (HTMT2) means; reflective constructs only; a single-indicator block has a monotrait value of 1. | spec; [VERIFY] inclusion of formative / single-item constructs |
| R5 | Model fit | Saturated and estimated model: SRMR (p(p+1)/2 unique elements incl. diagonal), d_ULS = ½Σ over all elements, d_G = ½Σ ln²φ, χ² = (N − 1)·F_ML, NFI = 1 − χ²/χ²_null with χ²_null = (N − 1)·(−ln\|S\|) (independence model), rms_theta over reflective indicators' outer residual covariances (off-diagonal). Implied correlations as specified. | [VERIFY] all (spec) |
| R6 | Model selection | Per endogenous construct, SSE of standardized scores: BIC = n·ln(SSE/n) + (k+1)·ln n; AIC = n·ln(SSE/n) + 2(k+1); GM = SSE/S²_sat + (k+1)·ln n with S²_sat = SSE_sat/(n − k_sat − 1) from regressing the construct on all non-descendant constructs (Sharma et al. 2019). | [VERIFY] |
| R7 | Minimum sample size | Inverse square root method: N = ceil((2.486/\|β_min\|)²), β_min = smallest absolute path coefficient; 2.486 = z(0.95) + z(0.80) rounded to 3 decimals. | spec |
| R8 | Thresholds (cell colours) | Loadings ≥ 0.70; α, ρA, ρC ≥ 0.70; AVE ≥ 0.50; HTMT < 0.90; VIF < 5; f² ≥ 0.02 / 0.15 / 0.35; SRMR < 0.08; p < α. Green = meets, red = does not. | design |

## 4. Bootstrapping

| # | Topic | What the code does | Status |
|---|---|---|---|
| B1 | Subsamples | Default 10,000. | [VERIFY] |
| B2 | Amount of results | "Most important (faster)": paths, total indirect, specific indirect, total effects, loadings, weights, R², adjusted R², f², α, ρA, ρC, AVE, HTMT, model fit. "Complete": adds HTMT2 and latent variable correlations. VIFs are not bootstrapped. | [VERIFY] contents |
| B3 | Statistics | O, M, SD (divisor B − 1), t = \|O/SD\|, p from Student t with df = B − 1, two-tailed (default) or one-tailed; α = 0.05. | spec; [VERIFY] df |
| B4 | Confidence intervals | Percentile (**default**), studentized (bootstrap-t with nested bootstrap, 100 inner subsamples per subsample, option), BCa (acceleration from the leave-one-out jackknife over cases). One-tailed: bounds at α and 1 − α. | spec; [VERIFY] inner subsamples |
| B5 | "Bias corrected" table | Always reported: bias-corrected percentile interval (z0 as specified, no acceleration). | spec |
| B6 | Failed / non-converged subsamples | Subsamples that cannot be estimated (zero variance, singular block) are dropped; their number is shown in the Setting table and as a warning. Non-converged subsamples are kept. | [VERIFY] |
| B7 | Quantiles for CIs | Type 7 interpolation (D8). For B = 10,000 the difference to other definitions is far below the ±0.01 tolerance. | [VERIFY] |
| B8 | Exact model fit | Bollen–Stine bootstrap (data transformed with S^−½·Σ̂^½) for SRMR, d_ULS, d_G of the saturated and estimated model; report shows original value, sample mean, 95 % and 99 % quantiles. Not available with pairwise deletion. | spec; [VERIFY] reported quantiles |
| B9 | Sign changes | No sign-change correction. | [VERIFY] |
| B10 | Random numbers | xoshiro256** with one stream per subsample (seed and subsample index mixed through splitmix64), so results do not depend on the number of parallel workers. Fixed seed 1 by default; "random seed" option. Draws can never match SmartPLS's, so comparisons use Monte Carlo tolerances. | design |
| B11 | Parallel processing | Web workers, min(16, CPU cores). | design |

## 5. User interface

| # | Topic | What the code does | Status |
|---|---|---|---|
| U1 | Identity | Name "Latentis", own logo, teal / indigo / coral palette, IBM Plex Sans/Mono, Lucide icons. No SmartPLS assets or texts. | design |
| U2 | Arrow thickness | Path arrows: 1.4 + 5·min(1, \|path coefficient\|) px; outer arrows scale with \|loading\| or \|weight\|. The spec says "effect size": we use \|coefficient\| because it is shown for every run; f² is the alternative. | [VERIFY] |
| U3 | Arrow colour | Only for bootstrapping results: p < α teal (solid), p ≥ α red (dashed). | design |
| U4 | Results on the diagram | Kept while only the layout changes; cleared when the model content changes. Reports keep a snapshot of the model used. | design |
| U5 | Calculate menu | Lists every procedure of sections 3–13 grouped by topic; procedures of later phases are visible but disabled with their phase number. Confirmatory composite analysis is not assigned to a phase in the spec; shown as "planned". | [VERIFY] CCA phase |
| U6 | Storage | Everything stays in the browser (IndexedDB); projects can be exported/imported as `*.latentis.json`. | design |
| U7 | Settings memory | Last calculation settings are stored per model. | spec |
