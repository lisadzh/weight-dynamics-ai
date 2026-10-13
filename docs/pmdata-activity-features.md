# Historical activity features for weight forecasting

## Research question

Does adding prior daily activity improve prediction of weight change beyond
weight history, on the same forecasting examples? This preparation stage defines
features before the activity model results are examined. It trains no model.

## Inputs and outputs

Inputs are the original `v01/forecast_candidates.csv`, plus the daily activity
audit and its metadata from `activity_audit_v05`. The candidate SHA-256 must match
the one recorded by the audit. Raw ZIP extraction or reprocessing is unnecessary.

Default output: `data/processed/pmdata/activity_v06`.

* `forecast_candidates_activity_lag1.csv`
* `forecast_candidates_activity_lag2.csv`
* `feature_summary.csv`
* `protocol.json`
* `metadata.json`
* `preparation_checks.json`

Both candidate files retain every original field and row in its original order.
No participant or example is removed based on activity completeness. Eight
columns are added: a seven-day mean and observed-day count for each of lightly,
moderately and very active minutes and sedentary minutes.

## Fixed feature rules

Use only daily values declared usable by the preceding audit. Their numeric
ranges and quality flags are checked again. Identical duplicates have already
been deduplicated by that audit. Conflicting day keys are rejected. If all four
usable categories sum to more than 1440, preparation stops until the policy is
resolved; the observed audit reported no such days.

For each variable, compute its mean only if at least five of seven source days
are usable. This threshold is a prespecified coverage convention, not a clinical
criterion or a score-optimized threshold. Fewer than five days produces an empty
CSV value. The observed-day count remains available in all cases, including zero.
True zero daily values contribute to the mean. Missing days are never replaced
with zero, and no interpolation is performed.

Lag 1 uses origin-7 through origin-1; lag 2 uses origin-8 through origin-2.
The current origin date and future dates never enter the activity features.
Source dates preserve the audit calendar assumption. Neither lag proves actual
availability: synchronization times and retrospective edits are unknown.

The missing lightly active source for p12 is retained as missing means with
zero observed-day counts, without removing p12. Coverage features may encode
device/export differences; they do not automatically measure adherence.

Steps are excluded because the previous strict completeness rule restricts
coverage to a small subset. Partial sums are not represented as complete daily
steps. Other wearable streams remain outside this preparation stage.

## Planned comparison, before viewing activity model scores

| Feature group | Purpose |
| --- | --- |
| W | Existing weight-history control |
| WA | Weight history plus eight activity features |
| WPL | Existing weight, profile and wellness control |
| WPLA | WPL plus the same eight activity features |

Compare WA against W and WPLA against WPL on identical evaluation keys.
Persistence (last known weight) remains the main external baseline. Use the
existing development temporal folds and 7-/14-day horizons. Predict change from
the last known weight using Ridge and RandomForest with the existing parameter
grids. Select parameters only within each fold's validation partition.

Mean imputation, missingness indicators, scaling and categorical encoding must
be learned only from training data within the relevant fold. Preserve original
purging of labels not available before train/validation boundaries. Do not
include participant identifier as a predictor.

Lag 1 is the primary activity comparison, with lag 2 reported as availability
sensitivity rather than chosen retrospectively as the best-performing lag.
Report pooled and participant-macro MAE, RMSE, fold-level differences and errors
by participant. Distinguish activity's incremental gain from beating persistence.
Do not claim superiority based on one favorable subgroup or selected metric.

The next runner must document these choices and verify matched evaluation
cohorts before reporting scores. Existing saved control predictions can be
reused only after confirming source hashes, software versions, configurations
and temporal partitions match; otherwise regenerate controls under one coherent
protocol and identify that as a new run.

This is continued development analysis of previously inspected data. Neither
the feature preparation nor further January comparisons create a fresh final
test set. Generalization and causal influence remain separate questions.

## Run

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_pmdata_activity_features.py `
    --input .\data\processed\pmdata\v01 `
    --audit .\reports\generated\pmdata\activity_audit_v05 `
    --output .\data\processed\pmdata\activity_v06
```

Only the standard library is required. Nonempty output directories are rejected.
Built-in checks verify matching candidate hashes, unique keys, valid audit flags,
historical calendar windows and preservation of all original columns after CSV
round-trip. They do not independently validate source time truth.

Raw data, prepared CSVs and generated outputs remain local under existing Git
ignore rules. The script and this protocol are committed to the repository.
Wearable activity categories must not be assumed equivalent to manual exercise
minutes when integrating a future model into the application.
