"""Add audited historical activity features without changing forecast cohorts."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

METRICS = (
    "lightly_active_minutes",
    "moderately_active_minutes",
    "very_active_minutes",
    "sedentary_minutes",
)
MIN_DAYS = 5


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or not rows:
        raise ValueError(f"Empty input: {path}")
    if len(fields) != len(set(fields)):
        raise ValueError(f"Duplicate column names: {path}")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV rows: {path}")
    return fields, rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def activity_index(rows):
    result, seen = {}, set()
    categories = defaultdict(dict)
    for row in rows:
        if row["metric"] not in METRICS:
            continue
        day = date.fromisoformat(row["date"])
        key = (row["participant"], row["metric"], day)
        if key in seen:
            raise ValueError(f"Duplicate audited day: {key}")
        seen.add(key)
        if row["usable_under_audit_rule"] not in ("True", "False"):
            raise ValueError(f"Unexpected usability flag: {key}")
        if row["usable_under_audit_rule"] == "False":
            continue
        if int(row["distinct_valid_slots"]) != 1 or any(
            int(row[field]) != 0
            for field in (
                "invalid_value_records",
                "unexpected_time_records",
                "conflicting_duplicates",
            )
        ):
            raise ValueError(f"Usable day contradicts quality flags: {key}")
        value = float(row["usable_daily_value"])
        if not math.isfinite(value) or not 0 <= value <= 1440:
            raise ValueError(f"Invalid audited value: {key}")
        result[key] = value
        categories[(row["participant"], day)][row["metric"]] = value
    if not result:
        raise ValueError("No usable daily activity-minute values.")
    if any(len(values) == 4 and sum(values.values()) > 1440 for values in categories.values()):
        raise ValueError(
            "Category sum exceeds 1440; resolve cross-metric policy before proceeding."
        )
    return result


def extend_candidate(row, index, lag):
    origin = date.fromisoformat(row["origin_date"])
    result = dict(row)
    for metric in METRICS:
        values = []
        for offset in range(lag, lag + 7):
            source_day = origin - timedelta(days=offset)
            if source_day >= origin:
                raise ValueError("Activity window must exclude origin and future dates.")
            key = (row["participant"], metric, source_day)
            if key in index:
                values.append(index[key])
        result[f"activity_{metric}_mean_7"] = mean(values) if len(values) >= MIN_DAYS else ""
        result[f"activity_{metric}_observed_days_7"] = len(values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--audit", type=Path, default=Path("reports/generated/pmdata/activity_audit_v05")
    )
    parser.add_argument("--output", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a new output path.")
    candidate_path = args.input / "forecast_candidates.csv"
    daily_path = args.audit / "daily_activity_audit.csv"
    audit_metadata_path = args.audit / "metadata.json"
    audit_metadata = json.loads(audit_metadata_path.read_text(encoding="utf-8-sig"))
    if audit_metadata["candidates_sha256"] != digest(candidate_path):
        parser.error("Prepared candidates do not match the audit metadata hash.")
    fields, candidates = read_csv(candidate_path)
    keys = [(row["participant"], row["origin_date"], row["horizon_days"]) for row in candidates]
    if len(keys) != len(set(keys)):
        parser.error("Duplicate forecast candidate keys.")
    extra_fields = [
        f"activity_{metric}_{suffix}"
        for metric in METRICS
        for suffix in ("mean_7", "observed_days_7")
    ]
    if set(extra_fields) & set(fields):
        parser.error("Activity feature columns already exist in input.")
    _, daily = read_csv(daily_path)
    index = activity_index(daily)
    outputs, summary = {}, []
    for lag in (1, 2):
        extended = [extend_candidate(row, index, lag) for row in candidates]
        for original, enriched in zip(candidates, extended, strict=True):
            if any(original[field] != enriched[field] for field in fields):
                raise ValueError("An original candidate field changed.")
        outputs[lag] = extended
        horizons = sorted({int(row["horizon_days"]) for row in extended})
        for horizon in horizons:
            cohort = [row for row in extended if int(row["horizon_days"]) == horizon]
            for metric in METRICS:
                counts = [row[f"activity_{metric}_observed_days_7"] for row in cohort]
                summary.append(
                    {
                        "lag_days": lag,
                        "horizon_days": horizon,
                        "metric": metric,
                        "candidates": len(cohort),
                        "participants": len({row["participant"] for row in cohort}),
                        "missing_means": sum(
                            row[f"activity_{metric}_mean_7"] == "" for row in cohort
                        ),
                        "zero_observed_days": sum(value == 0 for value in counts),
                        "mean_observed_days": mean(counts),
                    }
                )
    protocol = {
        "purpose": "Matched-cohort activity feature preparation; no training or score-based selection.",
        "activity_features": extra_fields,
        "mean_rule": "Arithmetic mean of usable observed daily values; minimum 5 of 7 days. Otherwise empty CSV value.",
        "threshold_reason": "Fixed before the activity model comparison to describe a majority of the week; not a clinically validated threshold.",
        "coverage_rule": "Observed-day count retained even when mean is missing; no zero imputation.",
        "lags": {"1": "origin-7 through origin-1", "2": "origin-8 through origin-2"},
        "cohort_rule": "All original rows and original fields preserved in original order under both lags.",
        "future_exclusion": "Only source calendar dates strictly before the origin enter activity features.",
        "availability_limit": "Source dates and lags are retrospective assumptions; actual upload/sync time is unknown.",
        "excluded_variables": "Steps, calories, distance, exercise sessions, wearable sleep and heart rate.",
        "model_preprocessing": "Any imputation/scaling must be fitted on training rows only, separately within each temporal fold.",
        "evaluation_limit": "Preparation includes already viewed development and February rows. It does not create a new untouched test set.",
        "deployment_limit": "Wearable activity categories are not assumed equivalent to manually entered exercise minutes.",
    }
    metadata = {
        "candidates_sha256": digest(candidate_path),
        "daily_audit_sha256": digest(daily_path),
        "audit_metadata_sha256": digest(audit_metadata_path),
        "archive_sha256_from_audit": audit_metadata["archive_sha256"],
        "script_sha256": digest(Path(__file__)),
        "output_sha256": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for lag, rows in outputs.items():
        path = args.output / f"forecast_candidates_activity_lag{lag}.csv"
        write_csv(path, fields + extra_fields, rows)
        saved_fields, saved_rows = read_csv(path)
        if saved_fields != fields + extra_fields or len(saved_rows) != len(candidates):
            raise ValueError("Saved output schema or row count differs.")
        for original, saved in zip(candidates, saved_rows, strict=True):
            if any(original[field] != saved[field] for field in fields):
                raise ValueError("Saved output changed an original field.")
        metadata["output_sha256"][path.name] = digest(path)
    write_csv(args.output / "feature_summary.csv", list(summary[0]), summary)
    checks = {
        "status": "PASS",
        "candidate_rows_per_lag": len(candidates),
        "activity_features_added": len(extra_fields),
        "checks": [
            "Candidate hash matches preceding audit",
            "Unique candidate and activity-day keys",
            "Usable daily values agree with audit quality rules",
            "Activity windows exclude origin and future calendar dates",
            "Original fields and row order preserved after CSV round trip",
        ],
        "limitation": "Consistency checks do not establish timestamp truth or predictive benefit.",
    }
    for name, content in (
        ("protocol", protocol),
        ("metadata", metadata),
        ("preparation_checks", checks),
    ):
        (args.output / f"{name}.json").write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(checks, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Features saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
