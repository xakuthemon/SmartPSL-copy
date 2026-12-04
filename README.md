# Latentis

Browser-based workbench for structural equation modeling with partial least squares (PLS-SEM).
All data and calculations stay on your computer: the app runs entirely in the browser and stores
projects in the browser's IndexedDB.

**Status: phase 5** — data import, PLS-SEM algorithm with all standard results and quality
criteria, bootstrapping, consistent PLS-SEM (PLSc) and consistent bootstrapping, moderation
(two-stage, product indicator, orthogonalizing; two- and three-way) and quadratic effects with
simple slope plots, higher-order constructs (repeated indicators, extended repeated indicators,
embedded and disjoint two-stage), Gaussian copulas, importance-performance map analysis (IPMA),
the minimum sample size (inverse square root method), PLSpredict, the cross-validated predictive
ability test (CVPAT, against benchmarks and a competing model), model comparison with
information criteria and Akaike weights, bootstrap multigroup analysis (PLS-MGA, parametric and
Welch–Satterthwaite tests), the permutation multigroup test with the measurement invariance of
composites (MICOM), the consistent (PLSc) versions of both multigroup procedures, weighted
PLS-SEM (WPLS, case weights in the *Weighting* tab), finite mixture segmentation (FIMIX-PLS),
prediction-oriented segmentation (PLS-POS), confirmatory tetrad analysis (CTA-PLS) and
necessary condition analysis (NCA, CE-FDH and CR-FDH ceilings, bottleneck tables, permutation
test, scatter plots with ceiling lines). Later procedures are listed in the *Calculate* menu
with their phase.

## Quick start

Requires Node.js 20 or newer.

```bash
npm install
npm run dev          # development server, http://localhost:5173
npm run build        # production build in apps/web/dist (static files, no server needed)
npm run preview      # serve the production build
```

The first start opens an example project ("Retail loyalty", synthetic data with missing values
coded `-99`). Use *File → Import data file…* for your own CSV, TXT or XLSX files.

## Workflow

1. **Workspace** (left, top): projects → models, datasets, reports. Right-click for rename,
   duplicate, delete; import/export whole projects as `*.latentis.json`.
2. **Data view** (double-click a dataset): import settings, indicator descriptives with editable
   scale min/max, raw data, indicator correlations, data groups.
3. **Modeling view** (double-click a model): drag indicators from the indicator list (left,
   bottom) onto the canvas or onto a construct; draw paths with the *Connect* tool; right-click
   constructs and paths for more actions; double-click a construct to edit it.
   Toolbar tools add moderating effects, quadratic effects and higher-order constructs (also from
   the context menus of a construct selection or a path).
   Shortcuts: *Help → Keyboard shortcuts*.
4. **Calculate** → choose a procedure → settings dialog → *Start calculation*.
5. **Report**: navigation tree, matrix/list layout, bar chart, sorting, copy, export of single
   tables (Excel, CSV, HTML) or the whole report (Excel with one sheet per table, HTML).

## Repository layout

```
packages/engine/        calculation engine, pure TypeScript, no UI code
  src/data/             import (CSV/TXT/XLSX grid), missing-value treatment, moments
  src/pls/              PLS-SEM algorithm, PLSc, staged estimation pipeline, quality criteria
  src/model/            model specification and compilation (effect terms, higher-order constructs)
  src/copula/           Gaussian copula approach
  src/ipma/             importance-performance map analysis
  src/sampleSize/       minimum sample size (inverse square root method)
  src/predict/          PLSpredict, CVPAT, model comparison
  src/groups/           data groups, bootstrap MGA, permutation test, MICOM
  src/segmentation/     FIMIX-PLS and PLS-POS
  src/cta/              confirmatory tetrad analysis (CTA-PLS)
  src/nca/              necessary condition analysis (NCA)
  src/bootstrap/        resampling, summaries, confidence intervals, report builder
  src/report/           report tables and navigation
  test/                 unit tests, reference tests, golden-file harness
apps/web/               React user interface (Vite)
  src/calc/             calculation runner and web-worker pool
  src/views/            data, model and report views
golden/                 SmartPLS golden files (see golden/README.md)
tools/reference/        independent NumPy/SciPy implementation used by the reference tests
DECISIONS.md            every undocumented choice and open [VERIFY] item
```

## Tests

```bash
npm test                 # all engine tests
npm run test:golden      # only the golden-file comparison
npm run typecheck        # engine and web app
```

- **Reference tests** compare the engine with an independent NumPy/SciPy implementation
  (`tools/reference/pls_reference.py`, results in `packages/engine/test/fixtures/reference.json`)
  for 7 scenarios (path/factor/centroid/PCA weighting, mean replacement and casewise deletion,
  sum scores, all-reflective model), descriptives, pairwise correlations and bootstrapping.
  A full comparison table is written to `packages/engine/reference-comparison.csv` (git-ignored).
- **Phase-2 reference tests** (`tools/reference/phase2_reference.py`, fixture
  `packages/engine/test/fixtures/reference_phase2.json`) cover PLSc, all moderation methods,
  quadratic terms, the four HOC approaches, Gaussian copulas, IPMA and bootstraps of staged and
  consistent models; table in `packages/engine/phase2-comparison.csv` (git-ignored).
- **Phase-3 reference tests** (`tools/reference/phase3_reference.py`, fixture
  `packages/engine/test/fixtures/reference_phase3.json`) cover the fold assignment, PLSpredict
  (EA and DA, both repetition aggregations, casewise deletion), CVPAT against IA, LM and a
  competing model, and model comparison; table in `packages/engine/phase3-comparison.csv`
  (git-ignored).
- **Phase-4 reference tests** (`tools/reference/phase4_reference.py`, fixture
  `packages/engine/test/fixtures/reference_phase4.json`) cover the bootstrap MGA (group-wise
  bootstrap summaries, PLS-MGA, parametric and Welch–Satterthwaite tests), the permutation test
  with MICOM steps 2 and 3, and the consistent permutation test, all with identical random draws;
  table in `packages/engine/phase4-comparison.csv` (git-ignored).
- **Phase-5 reference tests** (`tools/reference/phase5_reference.py`, fixture
  `packages/engine/test/fixtures/reference_phase5.json`) cover WPLS (integer weights against
  unweighted PLS on replicated cases, also PLSc, IPMA and bootstrapping), NCA (ceilings, effect
  sizes, accuracy, fit, bottleneck tables, permutation p values), CTA-PLS (non-redundant
  tetrads, bootstrap statistics, Bonferroni-adjusted intervals), FIMIX-PLS (EM from the same
  random starts, fit indices, segment parameters, membership probabilities) and PLS-POS (the
  whole hill-climbing path and the final partition); table in
  `packages/engine/phase5-comparison.csv` (git-ignored). An optional check against the R
  package NCA: run `Rscript tools/reference/nca_check.R` (needs R with the package `NCA`); the
  test picks up its output automatically.
- **Golden tests** compare every number of SmartPLS 4 Excel exports placed in
  `golden/<case>/` with our report. Format and tolerances: [golden/README.md](golden/README.md).

To regenerate the reference fixture (needs Python 3 with NumPy and SciPy):

```bash
python3 -I tools/reference/pls_reference.py packages/engine/test/fixtures/retail_loyalty.csv packages/engine/test/fixtures/reference.json
python3 -I tools/reference/phase2_reference.py packages/engine/test/fixtures/retail_loyalty.csv packages/engine/test/fixtures/reference_phase2.json
python3 -I tools/reference/phase3_reference.py packages/engine/test/fixtures/retail_loyalty.csv packages/engine/test/fixtures/reference_phase3.json
python3 -I tools/reference/phase4_reference.py packages/engine/test/fixtures/retail_loyalty.csv packages/engine/test/fixtures/reference_phase4.json
python3 -I tools/reference/phase5_reference.py packages/engine/test/fixtures/retail_loyalty.csv packages/engine/test/fixtures/reference_phase5.json
```

## Numerical decisions

See [DECISIONS.md](DECISIONS.md) for defaults and variants that still need confirmation.
