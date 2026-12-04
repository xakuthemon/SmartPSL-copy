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
| U5 | Calculate menu | Lists every procedure of sections 3–13 grouped by topic; procedures of later phases are visible but disabled with their phase number. Confirmatory composite analysis is not assigned to a phase in the spec; shown as "planned". Phase 2 enables PLSc, consistent bootstrapping, Gaussian copulas, IPMA and the minimum sample size; consistent bootstrapping was listed as phase 4 before and is delivered with PLSc. Phase 3 enables PLSpredict, CVPAT and model comparison. Phase 4 enables bootstrap MGA and the permutation test (the MICOM item opens the permutation test, whose report contains MICOM); their consistent versions are listed under *Consistent PLS-SEM*. | [VERIFY] CCA phase |
| U6 | Storage | Everything stays in the browser (IndexedDB); projects can be exported/imported as `*.latentis.json`. | design |
| U7 | Settings memory | Last calculation settings are stored per model. | spec |
| U8 | Effect and HOC tools | Toolbar: *Moderating effect*, *Quadratic effect*, *Gaussian copula* (opens the calculation), *Higher-order construct* (from the selected constructs). Right-click a construct selection → *Create higher-order construct*; right-click a path → *Add moderating effect* / *Add quadratic effect*. Effect terms are drawn as small rounded nodes, HOCs with a double outline. | design |
| U9 | Main effects of a moderator | The effect dialog adds the missing paths X → Y and M → Y (checkbox, on by default); the model check warns when a term lacks a main effect. The HOC dialog moves the structural paths of the selected LOCs to the new HOC (checkbox, on by default). | design |
| U10 | Simple slope plot | Lines for M = −1 SD, mean, +1 SD over X from −1 to +1 SD, predicted Y in the standardized metric with the intercept of the raw product term (see M6). | [VERIFY] axis range |
| U11 | IPMA map | x = unstandardized total effect, y = performance; dashed lines at the mean importance and mean performance of the points shown; constructs / indicators toggle. | [VERIFY] mean lines |
| U12 | Diagram after prediction procedures | PLSpredict, CVPAT, model comparison, the multigroup procedures and the minimum sample size have no values to draw; the diagram keeps showing the previous estimation. | design |
| U13 | Long column labels | Report column labels longer than 24 characters wrap (120–190 px wide) so that group comparisons with several pairs stay readable; tables scroll horizontally when needed. | design |

## 6. Consistent PLS (PLSc)

| # | Topic | What the code does | Status |
|---|---|---|---|
| C1 | Correction | Dijkstra & Henseler (2015). From the final Mode A weights w (scaled so that w′Sw = 1): c² = w′(S − diag S)w / w′(ww′ − diag ww′)w, consistent loadings λ = c·w, ρA = (w′w)²c², construct correlations r_ij / √(ρA,i·ρA,j); paths by OLS on the disattenuated correlations. Formative and single-item constructs: ρA = 1, no correction. | spec |
| C2 | Initial calculation | Option *Model as specified* (**default**) or *Connect all constructs*. With connect-all, every pair of constructs without a path gets the inner weight corr(i, j) (sign for centroid) in addition to the chosen scheme for the drawn paths. | [VERIFY] default; [VERIFY] connect-all inner weights |
| C3 | Results that stay composite-based | Outer weights, construct scores, cross loadings, outer residuals, HTMT, outer VIF. Cronbach's α from the data. ρC and AVE from the consistent loadings; R², f², fit (SRMR, d_ULS, d_G) and rms_theta from consistent loadings and disattenuated correlations. | [VERIFY] |
| C4 | Consistent bootstrapping | Every subsample is estimated with PLSc (same correction, same initial calculation option). | spec |

## 7. Moderation and quadratic effects

| # | Topic | What the code does | Status |
|---|---|---|---|
| M1 | Methods | Two-stage (**default**), product indicator, orthogonalizing. Two-way and three-way interactions (2 or 3 constituents); quadratic = product of a construct with itself. | spec |
| M2 | Two-stage | Stage 1 estimates the main-effects model (all terms removed, all other paths kept). The term is the product of the standardized stage-1 scores of its constituents; it enters stage 2 as a single-indicator construct while X, M and every other construct are re-estimated from their own indicators. | spec; [VERIFY] stage-2 re-estimation of X and M |
| M3 | Two-stage product term metric | Option *unstandardized* (**default**): the coefficient of the term is reported for the raw product of the standardized scores, b = b*/SD(product), where b* is the coefficient of the standardized term; *standardized* reports b*. Path coefficients, total and indirect effects use b; R², f² and the inner model residuals come from the standardized estimation. | spec (default); [VERIFY] effects that use b vs b* |
| M4 | Product indicators | All pairwise (three-way: all triple) products of the constituents' indicators; quadratic uses each unordered pair once. Indicators are standardized (**default**), mean-centered or left unstandardized before multiplication. | [VERIFY] default treatment |
| M5 | Orthogonalizing | Each product indicator is replaced by its OLS residual on all indicators of the constituents (Little et al. 2006). | [VERIFY] regressor set |
| M6 | Simple slopes | ŷ = a + b_X·X + b_M·M + b_XM·X·M with X, M standardized; for two-stage terms b_XM is the raw-product coefficient and a = −b_XM·mean(X·M); for the other methods the standardized term coefficient is used. | [VERIFY] |
| M7 | Moderator main effect | The engine does not add M → Y; the UI adds it (U9) and the model check warns when it is missing. | spec |

## 8. Higher-order constructs

| # | Topic | What the code does | Status |
|---|---|---|---|
| H1 | Approaches | Repeated indicators (**default**), extended repeated indicators (the HOC's antecedents also get paths to every LOC), embedded two-stage (stage 1: repeated-indicator model; stage 2: HOC measured by the LOC scores, LOCs leave the model), disjoint two-stage (stage 1: LOCs in place of the HOC; stage 2 as embedded). | spec; [VERIFY] default |
| H2 | HOC types | Mode of the LOCs × mode of the HOC covers reflective-reflective, reflective-formative, formative-reflective and formative-formative. Mode A HOC: HOC → LOC; Mode B HOC: LOC → HOC. | spec |
| H3 | HOC–LOC relations | Reported in *Higher-order construct relations*: path coefficients for (extended) repeated indicators; stage-2 outer loadings (Mode A) or outer weights (Mode B) for the two-stage approaches. | spec |
| H4 | Repeated indicators | An indicator used by several LOCs appears once in the HOC. | [VERIFY] |

## 9. Gaussian copulas

| # | Topic | What the code does | Status |
|---|---|---|---|
| G1 | Copula term | Φ⁻¹(rank / (n + 1)) of the standardized construct score; ties get the highest rank. | spec (formula); [VERIFY] ties |
| G2 | Models | For each selected dependent variable (default: every endogenous construct): the model without copulas plus every combination of copula terms of its predictors (up to 5 predictors; above 5: each single copula and all copulas together). OLS with intercept on the PLS-SEM construct scores. | spec; [VERIFY] cap |
| G3 | Normality pre-test | Cramér–von Mises (D7) on each predictor's scores; a warning names predictors whose scores do not deviate from normality (weakly identified copula). | spec |
| G4 | Inference | Bootstrapping of the whole procedure (PLS-SEM scores and the copula regressions in every subsample); same statistics and intervals as B3–B5. The adjusted estimator of Liengaard et al. (2025) is not implemented. | spec; [VERIFY] |
| G5 | Bollen–Stine | Not available for copula runs and for staged models (terms, two-stage HOCs); a note is shown. | design |

## 10. Importance-performance map analysis (IPMA)

| # | Topic | What the code does | Status |
|---|---|---|---|
| I1 | Rescaling | x_R = (x − min)/(max − min)·100 with the indicator's scale min/max (D9; default observed range of the prepared data). Values outside the range give a warning. | spec |
| I2 | Rescaled weights | w̃ = (w / SD(x_R)) normalized to sum 1 per construct; negative rescaled weights give a warning. Performance = Σ w̃·mean(x_R). | spec; [VERIFY] SD of the rescaled indicator |
| I3 | Importance | Unstandardized total effect on the target: B_u[i][j] = B_std[i][j]·SD(Y_j)/SD(Y_i), where SD of a rescaled construct = 1/\|Σ w/SD(x_R)\|. Indicator importance = w̃ × construct importance. | spec |
| I4 | Constructs | *All predecessors* of the target (**default**) or *direct predecessors*. Effect terms are left out of the map (no 0–100 scale); a warning names them. | [VERIFY] |
| I5 | PLSc models | IPMA always runs on the PLS-SEM estimates (composite weights). | [VERIFY] |

## 11. Minimum sample size

| # | Topic | What the code does | Status |
|---|---|---|---|
| S1 | Method | Inverse square root method (Kock & Hadaya 2018): N_min = ceil(((z(1 − α) + z(power)) / \|β_min\|)²) with the z sum rounded to 3 decimals (2.486 for α = 5 %, power 80 %). Defaults \|β_min\| = 0.2, α = 5 %, power = 80 %, one-tailed; two-tailed uses z(1 − α/2). | spec; [VERIFY] rounding of the z sum |
| S2 | Table | N_min for \|β_min\| = 0.05 … 0.50 and α = 1 %, 5 %, 10 %. | design |

## 12. PLSpredict

| # | Topic | What the code does | Status |
|---|---|---|---|
| P1 | Folds | k-fold cross-validation, default 10 folds and 10 repetitions. Folds: Fisher–Yates shuffle of the cases with the random stream (seed, repetition), then consecutive blocks; fold sizes differ by at most one. Fixed seed (default 1) or random seed. | spec; [VERIFY] fold assignment (case-wise predictions can only match SmartPLS with identical folds) |
| P2 | Training estimation | Every training fold is standardized with its own means and SDs (n − 1) and estimated with the dialog's PLS-SEM settings. Holdout cases are standardized with the training means and SDs; their construct scores use the training weights. | spec |
| P3 | Prediction approach | Option: earliest antecedents (EA, default): endogenous scores from the exogenous constructs' holdout scores × total effects; direct antecedents (DA): from the direct predecessors' holdout scores × path coefficients. | [VERIFY] SmartPLS variant |
| P4 | Indicator predictions | x̂ = λ · η̂ · sd + mean with the training loading, SD and mean; the same for reflective and formative endogenous constructs. | spec |
| P5 | Benchmarks | Naive prediction: training-fold mean (for Q²predict). LM: OLS with intercept of each endogenous indicator on all indicators of the exogenous constructs, per training fold. | spec |
| P6 | Repetitions | Option: average each case's predictions over the repetitions, then compute the metrics once (default), or average the metrics of the repetitions. | [VERIFY] |
| P7 | Metrics | Q²predict = 1 − Σ(y − ŷ)² / Σ(y − ȳ_train)²; RMSE and MAE on the original scale; MAPE = 100 · mean \|e / y\| over the cases with y ≠ 0. | spec; [VERIFY] MAPE when y = 0 |
| P8 | LV prediction summary | Actual values: holdout construct scores computed with the training weights (standardized metric); naive prediction 0; Q²predict = 1 − SSE / Σ actual², RMSE, MAE. | [VERIFY] |
| P9 | Missing values | Mean replacement (full-sample means, applied before the folds) or casewise deletion; pairwise deletion is refused because every case needs complete indicator values. | [VERIFY] |
| P10 | Scope | Refused with a message: models with interaction or quadratic terms, higher-order constructs, or an indicator that belongs to an exogenous and an endogenous construct. | design |

## 13. CVPAT

| # | Topic | What the code does | Status |
|---|---|---|---|
| V1 | Loss | Per case: squared prediction error averaged over the indicators of a group (Overall: all endogenous indicators; one group per endogenous construct), original metric, then averaged over the repetitions. | spec; [VERIFY] averaging over repetitions before the test |
| V2 | Benchmarks | Indicator average (IA, training-fold mean) and LM as in P5; folds and prediction approach as in PLSpredict. | spec |
| V3 | Test | D_i = loss_PLS − loss_benchmark; t = D̄ / (s_D / √n), df = n − 1; p = P(T ≤ t), one-sided with H1: PLS-SEM has the smaller loss. | spec; [VERIFY] (a bootstrap variant of the test also exists) |
| V4 | Model vs. model | Optional competing model of the same project and dataset, predicted on the same folds; compared on the endogenous indicators both models predict (same construct and indicator name, warning otherwise). Reports the one-sided p (H1: the selected model has the smaller loss) and the two-sided p. | [VERIFY] |
| V5 | Significance level | Dialog setting (default 0.05) for the colouring and the summary in the execution log. | design |

## 14. Model comparison

| # | Topic | What the code does | Status |
|---|---|---|---|
| K1 | Criteria | BIC, AIC and GM of the target construct's structural equation (R6) for each selected model; every model is estimated on the same dataset with the dialog's settings. The target must be endogenous in all models. | spec; [VERIFY] (as R6) |
| K2 | Weights | Akaike weights w_m = exp(−Δ_m / 2) / Σ exp(−Δ_l / 2), Δ = criterion − smallest criterion, for BIC, AIC and GM. | spec; [VERIFY] GM weights |
| K3 | Cases | With casewise deletion every model keeps its own complete cases; a warning appears when the numbers of cases differ. | design |

## 15. Multigroup analysis (bootstrap MGA, permutation test, MICOM)

| # | Topic | What the code does | Status |
|---|---|---|---|
| G1 | Data groups | Defined on the dataset (one group per value of a variable, or a rule). Any number ≥ 2 can be selected; every pair is compared, A being the group listed first. Overlapping groups are allowed with a warning, because the tests assume independent groups. | design |
| G2 | Missing values | Treated within each group: mean replacement uses the group means, casewise deletion drops the group's incomplete cases, pairwise deletion uses the group's pairwise correlations. Each group needs at least 3 cases. | [VERIFY] (pooled-sample means are the alternative) |
| G3 | Group estimates | Same model and algorithm settings in every group; data standardized within the group. | spec |
| G4 | Bootstrap per group | Bootstrapping settings of the dialog (subsamples per group, amount of results, test type, α). The k-th selected group (counted from 0) uses seed + k, so the groups draw independent subsamples and a pair's result does not depend on which other groups are selected. Percentile and bias-corrected intervals; no BCa or studentized interval, no Bollen–Stine fit. | [VERIFY] intervals; seed scheme is design |
| G5 | PLS-MGA | p = Σ_j Σ_i Θ(2θ̄_A − θ*_Aj − 2θ̄_B + θ*_Bi) / B², θ̄ = mean of the group's bootstrap estimates, Θ(x) = 1 for x > 0, ½ for x = 0, 0 otherwise; exact over all B² pairs. "1-tailed (A vs B) p value": significant if p < α or p > 1 − α (large p means θ_A > θ_B); "2-tailed" p = 2·min(p, 1 − p). | spec; [VERIFY] θ̄ (bootstrap mean vs original estimate), ties, direction of the 1-tailed p, 2-tailed formula |
| G6 | Parametric test | t = (θ_A − θ_B) / [√(((n_A − 1)²SE_A² + (n_B − 1)²SE_B²) / (n_A + n_B − 2)) · √(1/n_A + 1/n_B)], df = n_A + n_B − 2, two-tailed, reported as \|t\|. SE = bootstrap standard deviation (divisor B − 1); n = cases used after missing value treatment. | spec; [VERIFY] SE divisor |
| G7 | Welch–Satterthwaite test | t = (θ_A − θ_B) / √(((n_A − 1)/n_A)SE_A² + ((n_B − 1)/n_B)SE_B²), df = [((n_A − 1)/n_A)SE_A² + ((n_B − 1)/n_B)SE_B²]² / [((n_A − 1)/n_A²)SE_A⁴ + ((n_B − 1)/n_B²)SE_B⁴] − 2, two-tailed with non-integer df. | spec |
| G8 | Compared parameters | The bootstrap amount of results (B2). Parameters without sampling variation (loadings and weights of single-item constructs): parametric and Welch–Satterthwaite tests undefined (shown empty), PLS-MGA p = 0.5; the per-group tables show them as the bootstrapping report does. | [VERIFY] list |
| G9 | Permutation test | Two groups at a time. The cases of A and B (each treated for missing values within its group) are pooled and shuffled by Fisher–Yates with the random stream (seed, permutation); the first n_A cases form group A, so the group sizes are kept. Default 1,000 permutations, α = 0.05, fixed seed 1. Every permutation re-estimates both groups (standardized within the permuted groups). p = share of permutations with \|θ*_A − θ*_B\| ≥ \|θ_A − θ_B\| (two-tailed); interval = α/2 and 1 − α/2 quantiles (type 7) of the permuted differences. Failed permutations are dropped and reported. | spec; [VERIFY] p (≥ vs >, no +1 correction), quantile type |
| G10 | MICOM step 1 | Configural invariance holds by design (same model, indicators, data treatment and settings) and is reported as "Yes". | design |
| G11 | MICOM step 2 | c = cor(X·w_A, X·w_B) per composite; X = pooled data of both groups standardized on the pooled sample; w_A, w_B = outer weights of the (permuted) groups, from the same permutations as G9. Compositional invariance if c ≥ the α quantile of the permuted c; p = share of permuted c ≤ c. Single-item constructs have c = 1. | spec; [VERIFY] pooled standardization, p definition |
| G12 | MICOM step 3 | Composite scores of the pooled data with the pooled-sample weights. 3a: difference of the group means of these scores; 3b: difference of the logarithms of the group variances (divisor n − 1). Equal if the original difference lies within the α/2 to 1 − α/2 quantiles of the permuted differences; p as in G9. | spec; [VERIFY] variance divisor |
| G13 | Invariance summary | Full: steps 2 and 3 hold; Partial: step 2 holds (path coefficients may be compared); Not established otherwise (Henseler et al. 2016). | design |
| G14 | MICOM scope | Models with interaction / quadratic terms or higher-order constructs (staged estimation) get the permutation test without MICOM and a note. | design |
| G15 | Consistent versions | Consistent bootstrap MGA and consistent permutation estimate every group, subsample and permutation with PLSc (dialog's PLSc settings). MICOM uses the composites, which PLSc does not change, so it equals the PLS-SEM result. | spec; [VERIFY] |
| G16 | Parallel processing | Bootstrap MGA: the groups run one after the other, their subsamples in parallel workers. Permutations run in parallel workers. Results do not depend on the number of workers. | design |
| G17 | Reports | Bootstrap MGA: per parameter group the PLS-MGA, parametric and Welch–Satterthwaite tables, bootstrap results per group, settings, group sizes, execution log. Permutation: permutation test per parameter group, MICOM steps 2, 3a, 3b and a summary per pair. With more than two groups each table has one block of columns per pair. | design |
