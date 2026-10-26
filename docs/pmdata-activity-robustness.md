# Participant robustness of the activity ablation

## Research purpose

The v08 exploratory ablation found lower errors for some activity-augmented
RandomForest procedures at 7 days. This stage asks how those differences vary
across participants and under changes in evaluation participant composition.
It does not train, tune, select or deploy any model.

Only v08 saved evaluation predictions are analyzed. Validation rows are excluded.
All 10 original ablation contrasts and all eight RandomForest variants versus
persistence are retained: 18 contrasts in total. No contrast is selected because
its interval or participant count looks favorable.

This remains exploratory development analysis. The choice of 7-day RandomForest
and the underlying feature ablation followed inspection of earlier results.
Neither resampling nor independent arithmetic verification removes that history.

## Participant pairing

Every variant must contain exactly the same participant-origin evaluation keys,
with matching folds, labels, label-availability dates and latest weights.
For each participant, retain all their dates across all evaluation folds.

For person i, let n_i be their forecast count and s_i the sum of paired absolute
error differences (new condition minus reference condition). Then:

* Pooled MAE difference = sum(s_i) / sum(n_i).
* Participant-macro MAE difference = mean(s_i / n_i).

The first weights forecast rows equally; the second weights participants equally.
Negative favors the first condition. Better/tied/worse counts use individual MAE
differences with an absolute tie tolerance of 1e-12 kg. A macro improvement need
not mean improvement for every participant.

## Conditional paired whole-participant bootstrap

Draw P participant identifiers with replacement, where P is the number of
evaluated participants. Each participant has equal draw probability. Every
occurrence includes all that person's forecast errors; repeated draws count
repeatedly. The same 10,000 draws, seed 42, are used for all 18 contrasts.

For a sampled identifier list, recalculate both differences using the formulas
above, counting repeated participants with multiplicity. Store the identifier
lists so another script can replay the arithmetic independently.

Report the 2.5th and 97.5th percentiles using linear interpolation between ordered
values. These are conditional pointwise descriptive percentile ranges for fixed
predictions. They are not individual weight prediction intervals or simultaneous
confidence bands across 18 contrasts. No multiplicity adjustment or significance
declaration is made.

Whole-subject resampling for repeated observations is described in Frank
Harrell's Hmisc `rm.boot` documentation:
https://search.r-project.org/CRAN/refmans/Hmisc/html/rm.boot.html
(accessed 2026-10-26). The reference motivates the resampling unit only.
Our code resamples fixed forecast errors, not the fitted regression procedure
implemented by that function.

Important limits:

* Small convenience sample; nominal percentile coverage is not established.
* Models, hyperparameters, selected scope and preprocessing are held fixed.
* Training, tuning and research-selection uncertainty are not included.
* Shared calendar shocks or other dependence between participants are not modeled.
* Nonoverlapping origin intervals do not make historical windows independent.
* Results do not establish causality, population representativeness or deployment
  accuracy for a new user.

An interval excluding zero must not automatically be called proof of superiority
or statistical significance under these limitations.

## One-participant omission sensitivity

For each contrast, remove one participant's evaluation errors and recalculate
pooled and macro differences. Save all omitted-participant results and their
minimum/maximum. This assesses sensitivity of scoring to evaluation composition.
It is not leave-one-participant-out training: no model is refitted or reselected.

## Run and verification

First rerun the existing v08 verifier on the saved experiment. This is an
arithmetic/data-boundary check, not retraining. Then run the analyzer and its
independent verifier. Both new scripts use only the Python standard library.
The new verifier reuses standard-library assertion/read helpers from the existing
`verify_pmdata_activity_experiment.py`; it never imports the analyzer or ML code.

Default inputs: `reports/generated/pmdata/activity_ablation_v08`.
Default outputs: `reports/generated/pmdata/activity_robustness_v09`.

```powershell
& .\.venv\Scripts\python.exe .\scripts\analyze_pmdata_activity_robustness.py `
    --input .\reports\generated\pmdata\activity_ablation_v08 `
    --output .\reports\generated\pmdata\activity_robustness_v09 `
    --replicates 10000 --seed 42

& .\.venv\Scripts\python.exe .\scripts\verify_pmdata_activity_robustness.py `
    --input .\reports\generated\pmdata\activity_ablation_v08 `
    --output .\reports\generated\pmdata\activity_robustness_v09
```

The analyzer rejects nonempty output directories. Do not erase a previous run
to force a rerun; use a new output path. Verification can be repeated on existing
results without regeneration.

## Outputs

| File | Contents |
| --- | --- |
| participant_errors.csv | Participant counts, error sums and MAE for all nine variants |
| participant_contrasts.csv | Paired per-person differences for all 18 contrasts |
| robustness_summary.csv | Pooled/macro differences, conditional percentile ranges, better/tied/worse counts and omission extrema |
| participant_omission.csv | Scores after omitting each participant from evaluation |
| bootstrap_draws.csv | Exact shared participant draws for replay |
| report.html | Readable summary table, printable without external libraries |
| protocol.json | Formulas, assumptions and limitations |
| run_metadata.json | Source and generated-output hashes, Python version and script hash |
| independent_verification.json | Verification outcome |

The analyzer uses `math.fsum` and Counter-weighted draws. The verifier recalculates
source errors, uses direct repeated participant lists and the standard-library
inclusive quantile implementation. It verifies all comparisons, person counts
and omission scores rather than just favorable cases. This checks arithmetic,
not whether the bootstrap accurately covers unknown population quantities.

Only the two scripts and this protocol belong in Git. Generated participant
tables and draws stay local under the existing ignore rules. The app and its
demonstration artifact remain unchanged.

## Decision after this stage

Review direction and size of gaps, participant heterogeneity, omission sensitivity
and the continued comparison with persistence together. Avoid escalating model
search solely to obtain a favorable score. Use the completed research summary
to justify the next model/data-integration decision and later scientific figures.

## Observed local robustness results

Independent verification passed for 135 participant error rows,
270 participant contrasts, 18 comparisons, 10,000 saved participant draws
and 270 omission-sensitivity rows.

W means versus no activity:
pooled MAE difference was approximately -0.0460 kg, with a conditional
percentile range [-0.0838, -0.0105] kg; 11 participants improved and 4 worsened.
The macro difference was -0.0540562657 kg, with range
[-0.1162051707, +0.0013543442] kg.
All single-participant omissions retained negative differences:
pooled range [-0.0546311904, -0.0358261306] kg;
macro range [-0.0701402177, -0.0309629181] kg.

W both blocks versus no activity:
pooled difference was approximately -0.0476 kg, with conditional range
[-0.0869, -0.0111] kg; 12 participants improved and 3 worsened.
The macro difference was -0.0606528684 kg, with range
[-0.1294603678, -0.0011589205] kg.
All single-participant omissions retained negative differences:
pooled range [-0.0571248964, -0.0368469851] kg;
macro range [-0.0772158384, -0.0335334922] kg.

W both blocks versus means:
the additional pooled improvement was approximately 0.0016 kg.
Both pooled and macro percentile ranges crossed zero.
Pooled omission differences ranged from -0.0039831209 to +0.0006424873 kg,
so the direction was sensitive to removing a participant.
The added benefit of coverage beyond means remains uncertain.

WPL both blocks versus no activity:
pooled and macro point differences were negative, and their directions
survived every single-participant omission. Both conditional percentile
ranges crossed zero. The macro difference was -0.0315454407 kg,
with range [-0.0747773942, +0.0021325295] kg.

WA versus persistence:
pooled difference was approximately +0.0197 kg; 3 participants improved
and 12 worsened. The macro difference was +0.0670262014 kg,
with conditional range [-0.0053017490, +0.1421306183] kg.
WA remained worse after every single-participant omission:
pooled differences [+0.0095926207, +0.0432982845] kg;
macro differences [+0.0406107493, +0.0868156379] kg.

Interpretation:
activity means contributed useful information relative to the corresponding
weight-history RandomForest control under this development procedure.
The additional benefit of coverage alone or beyond means was less clear.
Superiority over persistence was not established.

Omission sensitivity changes evaluation composition without model refitting.
Conditional percentile ranges hold models and research choices fixed;
they do not account for training/selection uncertainty or shared-calendar
dependence. They are pointwise, unadjusted across comparisons, and do not
establish statistical significance, causality or population generalization.
An interval crossing zero does not demonstrate equivalence.

These findings do not yet select a deployment model or replace the
application's demonstration artifact.
