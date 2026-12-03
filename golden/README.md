# Golden files

Each sub-folder is one test project. `npm run test:golden` runs every folder that contains a
`model.json`, compares **every numeric cell** of the SmartPLS 4 Excel export(s) with our report and
writes `comparison.md` / `comparison.csv` into the folder (git-ignored).

```
golden/<case>/
  data.csv | data.txt | data.xlsx    dataset exactly as imported into SmartPLS
  model.json                         model + settings (format below)
  <anything>.xlsx                    SmartPLS 4 Excel export(s) of the report
```

## model.json

```json
{
  "procedure": "pls",
  "import": { "delimiter": "auto", "decimalSeparator": ".", "missingMarker": "-99", "hasHeader": true },
  "missingTreatment": "mean",
  "model": {
    "constructs": [
      { "name": "COMP", "mode": "A", "indicators": ["comp_1", "comp_2", "comp_3"] },
      { "name": "CSOR", "mode": "B", "indicators": ["csor_1", "csor_2", "csor_3"] }
    ],
    "paths": [{ "from": "CSOR", "to": "COMP" }]
  },
  "pls": { "weightingScheme": "path", "maxIterations": 3000, "stopCriterionExponent": 7 },
  "bootstrap": { "subsamples": 10000, "ciMethod": "percentile", "testType": "twoTailed", "alpha": 0.05 },
  "tableMap": { "Some SmartPLS table title": "ourTableId" },
  "ignore": ["Execution log"]
}
```

- `procedure`: `pls` (PLS-SEM algorithm) or `bootstrap`.
- `mode`: `A` = reflective, `B` = formative. Construct and indicator names must match SmartPLS.
- `tableMap` is only needed when a SmartPLS table title cannot be matched automatically.

## Tolerances

| Procedure | Statistic | Rule |
|---|---|---|
| deterministic | every value | \|diff\| ≤ 0.0005 |
| bootstrap | original sample (O) | \|diff\| ≤ 0.0005 |
| bootstrap | standard deviation | ±3 % |
| bootstrap | sample mean, bias, CI bounds | \|diff\| ≤ 0.01 |
| bootstrap | p values | same decision at α = 0.05 |

A SmartPLS table with no counterpart in our report fails the test ("missing statistic").
