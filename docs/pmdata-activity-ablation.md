# Exploratory ablation of activity values and coverage

## Why this follow-up exists

The preceding activity comparison found improvements for RandomForest at
7 days, including participant-macro MAE. The added activity block combined
daily means and observed-day counts. This follow-up separates these components.

The scope was chosen after inspecting v07. It is exploratory development
analysis, not independent confirmation or a newly untouched final test.
Only RandomForest, 7-day forecasts and lag 1 are evaluated. This focused scope
does not establish effects at 14 days, with Ridge or in new populations.

## Four conditions for each original feature group

| Block | W-based name | WPL-based name | Added activity information |
| --- | --- | --- | --- |
| none | W | WPL | None |
| means | WV | WPLV | Four seven-day activity means |
| coverage | WC | WPLC | Four observed-day counts |
| both | WA | WPLA | The four means and four counts |

The original WPL features still include the existing wellness coverage fields;
the ablation separates only the newly added activity means and activity counts.
All candidates remain in all conditions. Source p12 missingness remains as
prepared. There is no complete-case participant exclusion.

## Preprocessing is part of the experiment

The previous pipeline automatically added missingness indicators to numeric
means. Retaining those indicators in a means-only condition would also supply
an explicit signal about missing activity, undermining the intended separation.

Here all conditions use a common two-branch design:

* Original numeric features: train-only median imputation, existing automatic
  missingness indicators, and scaling.
* Added activity features: train-only median imputation and scaling, with
  automatic missingness indicators disabled in every activity condition.
* Profile source gender: train-only encoding with unknown-category handling,
  when the original feature group contains profile data.

Empty columns are retained. The means-only condition has no explicit activity
counts or automatically added activity missingness flags. However, imputation
can still reveal missingness indirectly; this is not a perfectly isolated causal
experiment on true activity. Counts may reflect device or export differences
rather than behavior. Added columns also change the number of features sampled
by the forest under fractional `max_features`.

All controls and full blocks are freshly refitted within this coherent scheme.
In particular, new full-block scores must not be mixed with v07 full-block scores:
the activity indicator policy and feature ordering differ by design.

## Training and evaluation

Use the same three development temporal folds as v07. Purge train/validation
labels crossing their availability boundaries. Evaluation origins span the
nonoverlapping January intervals; target and assumed label-availability dates
must precede 2020-02-01. All variants use identical examples.

Predict change from last known weight, then convert back to kg before metrics.
Persistence forecasts last known weight directly. Retain seed 42, the previous
three forest parameter configurations and single-worker fitting.

Select parameters independently for each condition using pooled validation MAE,
with first grid entry winning exact ties. Preprocessing and model fitting use
training rows only, with no refit on validation. Save every selection before
calculating evaluation scores. Total: 72 fits and 24 parameter selections.

## Contrasts and interpretation

For both W and WPL, calculate five contrasts:

1. Means minus no activity.
2. Coverage minus no activity.
3. Both minus no activity.
4. Both minus means.
5. Both minus coverage.

Negative MAE and participant-macro differences favor the first condition.
Also report each new condition's pooled MAE difference from persistence and
the number of folds with strictly lower pooled MAE.

Interpret all ten contrasts together. Improvement with means but not coverage
would be consistent with value information contributing under this procedure;
it would not prove a causal influence. Improvement with coverage warrants
attention to source/device patterns. Mixed results are retained rather than
choosing only favorable contrasts. There is no statistical-significance claim.
Participant-macro improvement does not mean every participant improved.

## Files and run

New scripts import existing helpers from the repository's `scripts` directory.
Keep all previous scripts in place. The runner imports
`run_pmdata_activity_experiment.py`; the standard-library verifier imports
arithmetic helpers from `verify_pmdata_activity_experiment.py`, never the ML
runner. No installation or dependency upgrade is required.

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_pmdata_activity_ablation.py `
    --original .\data\processed\pmdata\v01 `
    --input .\data\processed\pmdata\activity_v06 `
    --output .\reports\generated\pmdata\activity_ablation_v08

& .\.venv\Scripts\python.exe .\scripts\verify_pmdata_activity_ablation.py `
    --original .\data\processed\pmdata\v01 `
    --input .\data\processed\pmdata\activity_v06 `
    --output .\reports\generated\pmdata\activity_ablation_v08
```

Outputs include protocol, split counts, 72 validation trials, 24 frozen parameter
choices, validation/evaluation predictions, fold-level and pooled metrics,
10 ablation contrasts, run metadata and independent verification.
The verifier reconstructs original cohorts and temporal boundaries, recalculates
MAE/RMSE/participant-macro MAE, checks validation minima and parameters, and
verifies contrasts and fold win counts. It does not refit models or prove actual
source availability, preprocessing execution or causal attribution.

The runner rejects nonempty output directories. Verification can be rerun on
existing results without training. Previous experiments and application behavior
remain unchanged. Generated reports stay local under existing ignore rules;
only scripts and this protocol belong in Git.

## Observed local ablation results

The exploratory 7-day, lag-1 RandomForest ablation completed successfully.
Independent verification passed for 4,743 predictions, 63 metric groups,
24 parameter selections and 10 contrasts.

For W, pooled MAE was approximately:
none 0.4300, means 0.3840, coverage 0.4282, both 0.3824 kg.
For WPL:
none 0.4216, means 0.4102, coverage 0.4230, both 0.4034 kg.

Means-only improved both original feature groups in all three temporal folds.
The pooled differences were -0.0460002052 kg for W and -0.0113804168 kg
for WPL. Participant-macro differences were also negative:
-0.0540562657 and -0.0241504606 kg, respectively.

Coverage-only had a small improvement for W:
pooled difference -0.0018395939 kg, macro difference -0.0028579967 kg.
For WPL it worsened:
pooled difference +0.0014546919 kg, macro difference +0.0031459595 kg.

Both blocks improved over means-only:
for W, pooled difference -0.0015723180 kg and macro -0.0065966027 kg,
with pooled improvement in two of three folds;
for WPL, pooled difference -0.0067741385 kg and macro -0.0073949801 kg,
with pooled improvement in all three folds.

These findings are consistent with activity means contributing useful
information under the evaluated procedure. The observed improvements
are not reproduced by coverage-only features. Coverage can nevertheless
provide an additional gain when combined with means.

Persistence remained better than every evaluated RandomForest variant:
pooled MAE approximately 0.3627 kg and participant-macro MAE 0.4120 kg.
W with both blocks had pooled MAE approximately 0.3824 kg and
participant-macro MAE 0.4790 kg.

This follow-up was selected after inspecting v07 and is exploratory.
It does not isolate causal effects or establish statistical significance.
Imputation may indirectly encode missingness; forest feature sampling
and separately selected hyperparameters also affect results.
These scores belong to the common v08 preprocessing scheme and must not
be mixed with v07 scores as if preprocessing were unchanged.
No application model was replaced.
