# PMData activity audit

## Research purpose

Determine source quality and historical-window coverage before adding physical
activity to weight forecasting. This stage trains no model and makes no claim
that any activity variable improves predictions.

The inspected source examples distinguish minute-level `steps.json` from daily
activity-minute files. Other Fitbit streams are deliberately outside this stage:
exercise sessions, heart rate, sleep, distance, calories and heart-rate zones.
Their units, timing and aggregation require separate assessment. Calories in an
activity stream must not be substituted for dietary intake.

## Run in the repository

```powershell
& .\.venv\Scripts\python.exe .\scripts\audit_pmdata_activity.py `
    --archive .\data\raw\pmdata.zip `
    --input .\data\processed\pmdata\v01 `
    --output .\reports\generated\pmdata\activity_audit_v05
```

Uses only the Python standard library. Reads one JSON source file at a time;
minute-level steps may take longer than daily files. No extraction of the ZIP,
dependency installation, alteration of previous experiments or API modification
is needed. A nonempty output directory is rejected to preserve previous results.
If rerunning, choose a new output directory.

## Audited variables

* Steps: unique minute slots per source calendar day; sum only when all 1,440
  minute slots are valid and present.
* Lightly, moderately and very active minutes and sedentary minutes: one daily
  value, finite and in the interval 0..1440, with the expected midnight timestamp.

Identical duplicates are counted and deduplicated. Conflicting duplicates,
invalid values and unexpected time precision invalidate the affected day's
value for this conservative audit. Missing records are never filled with zero.
Unparseable timestamps are counted at source-file level; their dates cannot be
assigned. A file with such errors requires inspection before feature building.

Zero-valued days are reported separately. Complete timestamps and plausible
numeric ranges do not establish device wear, correct measurement or true zero
activity. The sum of all four daily minute categories is checked where all four
are usable; totals above 1440 are counted as cross-metric anomalies. The audit
does not silently reconcile them or approve them for a combined feature.

The source calendar is preserved without timezone conversion. The fixed-minute
rule can exclude daylight-saving transition days. This is a conservative audit
convention, not a claim that these days are erroneous. The timezone and actual
synchronization/upload time are not established by the displayed source fields.

## Historical coverage

For every existing candidate, assess seven source dates:

* Lag 1: origin minus 7 days through origin minus 1 day.
* Lag 2: origin minus 8 days through origin minus 2 days.

Neither includes origin-day activity. Lag 2 is a simple sensitivity check for an
additional day's delay; neither lag proves availability at forecast time.
Retrospective corrections remain possible.

No target values are read for this calculation. Both 7- and 14-day candidate
cohorts are retained without filtering outcomes or choosing a winning feature.
Candidate counts differ by horizon and include repeated origins across horizons;
they must not be interpreted as independent participants or independent samples.
Coverage includes previously viewed February dates and does not create a fresh
untouched test set.

Counts of windows with at least five or all seven usable days describe coverage;
they are not a chosen admission threshold for the next experiment. That policy
will be documented before model comparison, with identical evaluation rows for
each compared feature group.

## Outputs

| File | Purpose |
| --- | --- |
| `source_quality.csv` | Per participant and variable: records, dates, gaps, invalid values, duplicates, usable/zero days and range |
| `daily_activity_audit.csv` | Per source day: slot coverage, flags and unfilled observed sum |
| `candidate_window_coverage.csv` | Candidate-level window coverage under each lag |
| `candidate_window_summary.csv` | Aggregate coverage by horizon, lag and variable |
| `summary.json` | Main counts and cross-metric anomaly count |
| `protocol.json` | Explicit assumptions and limits |
| `metadata.json` | SHA-256 of the archive, prepared candidates and executed script |

Generated reports and raw data remain local under existing Git ignore rules.
Only this script and documentation belong in the repository.

## Interpretation and next decision

First review file-level diagnostics and distribution of usable days. Then decide
which variables and missingness rules can be justified. Availability assumptions
must accompany any later temporal experiment. This audit alone cannot establish
predictive benefit, causal effects or generalization to new populations.

Before integration, check whether each selected variable is actually available
through the application. Wearable activity categories must not be treated as
equivalent to manually reported exercise minutes without a documented mapping
and an appropriate evaluation.

## Observed local audit results

The audit completed successfully after Ruff checks and formatting.
It inspected 79 activity source files from 16 participants and assessed
1,766 prepared forecast candidates: 925 for 7 days and 841 for 14 days,
covering 15 participants with forecast candidates.

With lag 1, moderately active minutes, very active minutes and sedentary
minutes each had at least five usable source days in every candidate window.
All seven days were usable in 924/925 windows for the 7-day horizon and
840/841 windows for the 14-day horizon. Lag-2 coverage was similarly high.

The lightly active minutes source file was absent for p12, affecting
61 candidates for 7 days and 56 candidates for 14 days. Missing values
must not be interpreted as zero activity or justify silently removing p12.

No unparseable timestamps, invalid numeric values or unexpected time
records were reported. Across 2,244 days with all four usable activity-minute
categories, no category sum exceeded 1,440 minutes. These checks do not
establish measurement accuracy, device wear or real-time availability.

Steps contained 67 conflicting duplicate records and 159 identical
duplicates for p01, 183 identical duplicates for p06 and 217 for p13.
These are record counts, not affected-day counts.

Only p01 had source days with 1,440 distinct valid minute slots:
82 of 152 represented days. The other 15 participants had no such days;
their median daily slot counts ranged from 465.5 to 819.5.
Slot completeness alone does not establish why timestamps are absent.

Under the strict steps rule, only 29/925 candidate windows for 7 days
and 22/841 for 14 days had at least five usable days with lag 1.
This rule would produce a severely restricted participant subset.

Decision for the next experiment: investigate daily activity-minute
variables on matched forecast cohorts, with explicit missingness handling.
Do not use partial recorded step sums as complete daily step totals,
impute absent minute slots as zero, or restrict the main comparison to p01.
Steps require a separately justified aggregation and availability policy.
