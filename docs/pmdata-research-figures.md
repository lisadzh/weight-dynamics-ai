# Reproducible activity-research figures for the thesis

## Purpose and scope

Export scientific figures and exact source tables for the activity research
stages v07, v08 and v09. This script performs no training, hyperparameter search,
new resampling or deployment. Earlier PMData preparation, temporal experiments
and participant-transfer results remain separate research stages and should also
be described in the thesis; these four illustrations do not replace them.

The plotted values come from local result files, not hardcoded numbers from
chat messages or another machine. Differences in model output between software
versions must not be silently mixed.

## Dependencies

The optional plotting dependency is recorded separately in
`requirements-research-figures.txt`: Matplotlib 3.10.8, tested for this exporter.
Its PyPI metadata specifies Python >=3.10 and lists Python 3.11 support:
https://pypi.org/project/matplotlib/3.10.8/

Install only if Matplotlib is absent. An existing installation is not upgraded
or replaced automatically; its actual version is recorded in run metadata.
This plotting dependency is separate from API/runtime requirements.
For the eventual thesis software bibliography, consult the official citation:
https://matplotlib.org/stable/project/citing.html

## Inputs and consistency checks

Required input folders:

* `reports/generated/pmdata/activity_experiment_v07`
* `reports/generated/pmdata/activity_ablation_v08`
* `reports/generated/pmdata/activity_robustness_v09`

Each stage must have a PASS verification report. The v09 metadata must match the
current v08 source files and its generated tables. Further checks compare the
activity table with v07 pooled results, and v09 differences with v08 pooled and
participant-macro results. All 18 contrasts and all participants are retained.
Numerical consistency is not evidence of causality or population validity.

These checks can detect inconsistent files but do not refit models or regenerate
the preceding verifier calculations. If an input check fails, investigate the
source mismatch; do not delete hashes or bypass the check.

## Four figures

1. **Activity comparison, v07.** Primary lag 1, both horizons, both model families
   and W/WA and WPL/WPLA pairs. Gray squares are no-activity controls, teal circles
   are activity variants and the dashed amber line is persistence. The panels
   use the same MAE axis limits, starting at zero. Lines connect paired modeling
   procedures; their direction does not imply causal effects.

2. **Activity ablation, v08.** All eight RandomForest conditions plus persistence,
   with pooled and equal-participant MAE in separate panels. Bars start at zero;
   exact four-decimal values are displayed. Means, coverage and both use the
   common v08 preprocessing scheme. Do not combine their absolute scores with
   v07 as if the preprocessing were identical.

3. **Conditional percentile ranges, v09.** All 18 comparisons, showing pooled and
   macro differences. Zero is the reference line. The upper block contains the
   ten ablation contrasts, the lower block contains comparisons with persistence.
   Color denotes comparison type, not significance. Points are observed
   differences; segments show the conditional 2.5th–97.5th percentiles. They are
   not individual prediction intervals or simultaneous confidence bands, and
   do not establish significance. Model/selection uncertainty and shared-calendar
   dependence remain outside the diagnostic.

4. **Participant errors versus persistence, v09/v08.** All eight RandomForest
   conditions and all evaluated participants, ordered by identifier. The single
   diverging color scale is symmetric around zero and is not clipped; signed
   cell values and per-person forecast counts are displayed. This is a
   retrospective comparison, not a method-selection policy based on evaluation
   errors for each person.

## Outputs

Default: `reports/generated/pmdata/thesis_figures_v10`.

Each figure is exported as:

* PNG at 300 dpi for straightforward insertion into a document.
* SVG with text preserved for vector editing when the editor supports it.
* PDF with embedded TrueType fonts for vector export.

Additional outputs:

* `tables/01_activity_primary.csv`: all eight primary activity comparisons.
* `tables/02_ablation.csv`: all nine ablation/baseline rows.
* `tables/03_robustness.csv`: all 18 contrasts, including omission sensitivity.
* `tables/04_participant_vs_persistence.csv`: per-person values behind the heatmap.
* `captions_uk.md`: Ukrainian draft captions and interpretation limits.
* `index.html`: local figure gallery with full captions and no external assets.
* `figure_checks.json`: consistency check counts.
* `run_metadata.json`: Python/Matplotlib versions, source and output hashes.

PDFs may contain generation timestamps; byte-identical exports across runs or
different Matplotlib/font versions are not promised. Traceability is provided
by source tables, script version and metadata.

## Run and visual review

```powershell
& .\.venv\Scripts\python.exe .\scripts\build_pmdata_research_figures.py `
    --experiment .\reports\generated\pmdata\activity_experiment_v07 `
    --ablation .\reports\generated\pmdata\activity_ablation_v08 `
    --robustness .\reports\generated\pmdata\activity_robustness_v09 `
    --output .\reports\generated\pmdata\thesis_figures_v10
```

Nonempty output directories are rejected. Preserve prior versions and use a new
path for another run. Review `index.html` after rendering: check Ukrainian text,
legibility, legends, values, visible interval endpoints and the zero reference.
Assign dissertation figure numbers according to the final chapter structure.
Keep captions adjacent to figures so limitations do not disappear during export.
The compact first three figures suit a full-width thesis placement; verify the
final text size after insertion. For the 15-column participant map, prefer a
landscape page or landscape appendix instead of shrinking it to a narrow column.
The short label `разом` means means plus coverage, as defined in the captions.

The script, protocol and optional requirements file belong in Git. Generated
images, tables and reports remain local under existing ignore rules. The model
used by the application and its behavior are not modified.

## Conclusions to preserve

Separate three questions: improvement over an ML control, comparison with
persistence, and stability across participants. Do not present a conditional
range excluding zero as formal proof of superiority, or a range crossing zero
as proof of equivalence. Small numerical differences need context about the
sample, measurement precision, source availability and practical relevance.

After assembling these materials, choose the model/data-integration strategy
explicitly. Wearable categories cannot be silently substituted by manual
exercise minutes. The current application demonstration artifact remains
separate from the real-data experiments until that decision is implemented.
