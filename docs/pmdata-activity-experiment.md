# Matched activity comparison on development temporal folds

## Research question and scope

Does adding prior activity-minute features improve forecasting of weight change
beyond the corresponding no-activity model on identical examples?

This is a continuation of development research on previously inspected PMData.
It is not a fresh untouched final test, a causal study, or a population-level
validation. February target dates and label-availability dates are excluded from
the evaluation partitions, retaining the preceding rolling protocol.

## Files and dependencies

New scripts:

* `scripts/run_pmdata_activity_experiment.py`
* `scripts/verify_pmdata_activity_experiment.py`

The runner imports the existing `run_pmdata_experiment.py` and
`run_pmdata_rolling_experiment.py` from the repository's scripts directory.
Do not replace these helpers with files from another archive. They supply the
existing feature definitions, preprocessing, grids and temporal partitions.
New groups are registered only in the running process, without editing helpers.

The runner uses the installed NumPy and scikit-learn environment. The verifier
uses only the standard library and does not import the runner or its ML helpers.
No installation or upgrade is required for the confirmed project environment.

Inputs: original `v01/forecast_candidates.csv` and both prepared activity tables
under `activity_v06`. Candidate and prepared-output hashes must match preparation
metadata. The original fields, row count and ordering are checked again.

## Prespecified comparisons

| Group | Numeric features | Profile category |
| --- | --- | --- |
| W | Existing six weight-history features | None |
| WA | W plus eight activity means/coverage counts | None |
| WPL | Existing weight, profile and wellness features | Source gender |
| WPLA | WPL plus the same eight activity features | Source gender |

Activity means use at least five usable source days out of seven; otherwise the
mean is missing and the observed-day count is retained. No example or participant
is removed for missing activity. The absent p12 lightly active source remains
missing, not zero. Steps and other wearable streams are excluded.

Primary comparisons: WA minus W and WPLA minus WPL with lag 1.
Lag 2 is a separately refitted sensitivity analysis under identical rules, not
an alternative chosen after seeing which score is best.

Both Ridge and RandomForest predict target weight minus last known weight.
Add the prediction to last known weight before calculating all errors in kg.
Persistence forecasts the last known weight directly and remains an external
baseline. The script selects hyperparameters within each variant; it does not
create or evaluate a new policy choosing among all models and persistence.

Fresh W/WPL controls are trained once per fold/horizon and shared by the two
activity-lag comparisons. This avoids mixing current forecasts with saved
controls from a different software version or source state. Historical results
remain separate; changes are not silently attributed to activity.

## Temporal boundaries

| Fold | Validation starts | Evaluation starts | Evaluation ends, exclusive |
| --- | --- | --- | --- |
| 1 | 2019-12-11 | 2020-01-01 | 2020-01-06 |
| 2 | 2019-12-16 | 2020-01-06 | 2020-01-11 |
| 3 | 2019-12-21 | 2020-01-11 | 2020-01-18 |

Train labels must have target and assumed availability dates before validation
starts. Validation labels must satisfy the corresponding boundary before
evaluation starts. Evaluation labels must precede 2020-02-01. The same train,
validation and evaluation keys are required for every feature variant.

Evaluation origin intervals do not overlap, but historical windows and target
information can remain dependent. These are not independent replicated trials.

## Training and parameter selection

Retain the previous five Ridge alphas and three RandomForest configurations,
seed 42 and single-worker forests. For each family/group/lag/fold/horizon,
choose the minimum pooled validation MAE; exact ties retain grid order.

Median imputation with missingness indicators, scaling and category encoding
are fitted only on training data. Empty numeric columns are retained. No
train-plus-validation refit occurs. All 72 per-variant parameter selections are
saved before evaluation scores are computed.

There are 288 model fits: 96 for controls and 192 for activity variants.
The runner prints progress by fold, horizon, lag, feature group and family.
Do not interpret a printed progress line as evidence that a model improved.

## Outputs and interpretation

Default output: `reports/generated/pmdata/activity_experiment_v07`.

* `protocol.json`: fixed run conditions and limitations.
* `selection_before_evaluation.json`: 72 parameter choices.
* `validation_trials.csv`: 288 validation trial scores.
* `split_counts.csv`: reconstructed train/validation/evaluation counts.
* `predictions.csv`: saved validation/evaluation predictions and source labels.
* `metrics.csv`: fold-level pooled and equal-participant errors.
* `pooled_evaluation_metrics.csv`: combined evaluation results.
* `participant_errors.csv`: per-participant evaluation MAE and counts.
* `paired_activity_comparison.csv`: 16 matched activity comparisons.
* `run_metadata.json`: software versions and source/helper/protocol hashes.
* `independent_verification.json`: verification outcome.

The console's `Gap` is activity MAE minus corresponding control MAE.
`Vs base` is activity MAE minus persistence MAE. Negative favors activity.
`Folds` counts folds with strictly lower activity MAE, not statistical significance.

Report pooled MAE, participant-macro MAE, RMSE and fold/participant behavior.
Improving an ML control and beating persistence are separate findings.
Hyperparameters are selected separately under the same rule, so the comparison
evaluates feature-augmented modeling procedures, not an isolated causal effect.
No interval or significance claim is generated at this stage.

The verifier independently reconstructs cohorts from original candidates,
recalculates errors and participant summaries, checks saved parameter choices
against validation minima and verifies paired differences and fold win counts.
It does not refit models or prove source timestamp truth. In particular, saving
choices before evaluation in the runner does not turn arithmetic verification
into proof that researchers had never inspected these data.

## Run

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_pmdata_activity_experiment.py `
    --original .\data\processed\pmdata\v01 `
    --input .\data\processed\pmdata\activity_v06 `
    --output .\reports\generated\pmdata\activity_experiment_v07

& .\.venv\Scripts\python.exe .\scripts\verify_pmdata_activity_experiment.py `
    --original .\data\processed\pmdata\v01 `
    --input .\data\processed\pmdata\activity_v06 `
    --output .\reports\generated\pmdata\activity_experiment_v07
```

The runner rejects nonempty output directories. A failed verification can be
rerun without retraining, using the same output after correcting the underlying
issue. Failed/partial training outputs are preserved; use a new output path for
a new training run. Generated reports stay local under existing ignore rules.
These scripts do not create an API model artifact or modify application behavior.

## Observed local activity experiment results

The run completed successfully. Independent verification passed for
11,102 predictions, 182 metric groups, 72 parameter selections and
16 paired comparisons.

For the primary lag-1 comparison, adding activity reduced pooled MAE
for three of four model comparisons at 7 days and one of four at 14 days.
Directions of all eight primary comparisons were unchanged under
participant-macro MAE, which gives each participant equal weight.

At 7 days, RandomForest W-to-WA reduced pooled MAE from approximately
0.4300 to 0.3833 kg, about 10.9%, with improvement in all three folds.
Its participant-macro MAE difference was -0.0627709255 kg.
RandomForest WPL-to-WPLA reduced pooled MAE by approximately 0.0200 kg,
also improving in all three folds; its macro difference was -0.0306355714 kg.

Ridge WPL-to-WPLA at 7 days had a small pooled improvement of about
0.0066 kg and macro improvement of 0.0025383368 kg.
Ridge W-to-WA slightly worsened under both metrics.

At 14 days, Ridge WPL-to-WPLA reduced pooled MAE from approximately
0.9079 to 0.7458 kg, about 17.9%, improving in all three folds.
Its participant-macro difference was -0.1454870268 kg.
This augmented model still had higher pooled error than Ridge W
without activity, approximately 0.5522 kg.

The other three primary 14-day activity comparisons worsened under
both pooled and participant-macro MAE.

Lag-2 pooled comparisons preserved the directions of all eight lag-1
comparisons. Lag 2 remains an availability sensitivity analysis,
not a retrospectively selected primary protocol.

All activity variants had higher pooled MAE than persistence.
All primary activity variants also had higher participant-macro MAE
than persistence. Activity improved some ML procedures without
establishing superiority over the last-known-weight baseline.

The activity block includes both means and coverage counts.
These comparisons do not isolate the contribution of individual
activity variables or distinguish activity values from missingness effects.
Participant-macro improvement does not imply improvement for every person.
Fold win counts do not establish statistical significance.

Findings are conditional on the development dataset, temporal partitions,
models and source-availability assumptions. No causal effect or population
generalization is established, and the application model remains unchanged.
