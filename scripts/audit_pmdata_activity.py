"""Audit Fitbit activity and historical-window coverage; do not train models."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

METRICS = (
    "steps",
    "lightly_active_minutes",
    "moderately_active_minutes",
    "very_active_minutes",
    "sedentary_minutes",
)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_file(archive, name, participant, metric):
    records = json.loads(archive.read(name).decode("utf-8-sig"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a list: {name}")
    days = defaultdict(dict)
    flags = defaultdict(Counter)
    diagnostics = Counter()
    for record in records:
        diagnostics["records"] += 1
        try:
            stamp = datetime.strptime(record["dateTime"], "%Y-%m-%d %H:%M:%S")
        except (KeyError, TypeError, ValueError):
            diagnostics["unparseable_timestamp_records"] += 1
            continue
        day = stamp.date()
        values = days[day]
        try:
            raw_value = record["value"]
            if isinstance(raw_value, bool):
                raise ValueError("Boolean is not a measurement")
            value = float(raw_value)
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid numeric value")
            if metric == "steps" and not value.is_integer():
                raise ValueError("Fractional steps")
            if metric != "steps" and value > 1440:
                raise ValueError("Daily minutes outside 0..1440")
        except (KeyError, TypeError, ValueError, OverflowError):
            flags[day]["invalid_value_records"] += 1
            diagnostics["invalid_value_records"] += 1
            continue
        if metric == "steps":
            if stamp.second:
                flags[day]["unexpected_time_records"] += 1
                diagnostics["unexpected_time_records"] += 1
                continue
            key = stamp.hour * 60 + stamp.minute
        else:
            key = 0
            if stamp.time() != datetime.min.time():
                flags[day]["unexpected_time_records"] += 1
                diagnostics["unexpected_time_records"] += 1
        if key in values:
            field = "identical_duplicates" if values[key] == value else "conflicting_duplicates"
            flags[day][field] += 1
            diagnostics[field] += 1
        else:
            values[key] = value
    result = []
    for day, values in sorted(days.items()):
        problems = flags[day]
        complete = len(values) == (1440 if metric == "steps" else 1)
        usable = complete and not any(
            problems[field]
            for field in (
                "invalid_value_records",
                "unexpected_time_records",
                "conflicting_duplicates",
            )
        )
        total = sum(values.values()) if values else None
        result.append(
            {
                "participant": participant,
                "metric": metric,
                "date": day.isoformat(),
                "distinct_valid_slots": len(values),
                "complete_fixed_clock_day": complete,
                "usable_under_audit_rule": usable,
                "observed_sum_not_imputed": total,
                "usable_daily_value": total if usable else None,
                "all_observed_values_zero": bool(values) and all(v == 0 for v in values.values()),
                "invalid_value_records": problems["invalid_value_records"],
                "unexpected_time_records": problems["unexpected_time_records"],
                "identical_duplicates": problems["identical_duplicates"],
                "conflicting_duplicates": problems["conflicting_duplicates"],
            }
        )
    dates = sorted(days)
    usable_rows = [row for row in result if row["usable_under_audit_rule"]]
    calendar_days = (dates[-1] - dates[0]).days + 1 if dates else 0
    summary = {
        "participant": participant,
        "metric": metric,
        "source_file": name,
        "records": diagnostics["records"],
        "unparseable_timestamp_records": diagnostics["unparseable_timestamp_records"],
        "invalid_value_records": diagnostics["invalid_value_records"],
        "unexpected_time_records": diagnostics["unexpected_time_records"],
        "identical_duplicates": diagnostics["identical_duplicates"],
        "conflicting_duplicates": diagnostics["conflicting_duplicates"],
        "first_date": dates[0].isoformat() if dates else "",
        "last_date": dates[-1].isoformat() if dates else "",
        "calendar_days_in_observed_span": calendar_days,
        "represented_days": len(dates),
        "absent_days_inside_observed_span": calendar_days - len(dates),
        "usable_days": len(usable_rows),
        "usable_zero_days": sum(row["usable_daily_value"] == 0 for row in usable_rows),
        "usable_min": min((row["usable_daily_value"] for row in usable_rows), default=None),
        "usable_max": max((row["usable_daily_value"] for row in usable_rows), default=None),
    }
    return result, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/pmdata.zip"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_audit_v05")
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a new output path.")
    candidate_path = args.input / "forecast_candidates.csv"
    with candidate_path.open(encoding="utf-8-sig", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    if not candidates:
        parser.error("No forecast candidates.")
    keys = [(row["participant"], row["origin_date"], row["horizon_days"]) for row in candidates]
    if len(keys) != len(set(keys)):
        parser.error("Duplicate candidate keys.")
    daily, summaries = [], []
    seen = set()
    with ZipFile(args.archive) as archive:
        for name in sorted(archive.namelist()):
            match = re.search(r"(?:^|/)(p[0-9]+)/fitbit/([^/]+)\.json$", name)
            if not match or match[2] not in METRICS:
                continue
            participant, metric = match.groups()
            if (participant, metric) in seen:
                raise ValueError(f"Multiple source files: {participant}/{metric}")
            seen.add((participant, metric))
            print(f"Auditing {participant}: {metric}", flush=True)
            rows, summary = audit_file(archive, name, participant, metric)
            daily.extend(rows)
            summaries.append(summary)
    if not summaries:
        parser.error("No supported Fitbit files found.")
    index = {(row["participant"], row["metric"], row["date"]): row for row in daily}
    coverage = []
    for row in candidates:
        origin = date.fromisoformat(row["origin_date"])
        for lag in (1, 2):
            for metric in METRICS:
                usable = represented = 0
                for offset in range(lag, lag + 7):
                    day = (origin - timedelta(days=offset)).isoformat()
                    item = index.get((row["participant"], metric, day))
                    represented += item is not None
                    usable += item is not None and item["usable_under_audit_rule"]
                coverage.append(
                    {
                        "participant": row["participant"],
                        "origin_date": row["origin_date"],
                        "horizon_days": int(row["horizon_days"]),
                        "lag_days": lag,
                        "metric": metric,
                        "source_file_present": (row["participant"], metric) in seen,
                        "represented_days_7": represented,
                        "usable_days_7": usable,
                    }
                )
    groups = defaultdict(list)
    for row in coverage:
        groups[(row["horizon_days"], row["lag_days"], row["metric"])].append(row)
    window_summary = []
    for (horizon, lag, metric), rows in sorted(groups.items()):
        window_summary.append(
            {
                "horizon_days": horizon,
                "lag_days": lag,
                "metric": metric,
                "candidates": len(rows),
                "participants": len({row["participant"] for row in rows}),
                "candidates_with_no_source_file": sum(
                    not row["source_file_present"] for row in rows
                ),
                "mean_usable_days_7": mean(row["usable_days_7"] for row in rows),
                "windows_with_zero_usable_days": sum(row["usable_days_7"] == 0 for row in rows),
                "windows_with_at_least_5_usable_days": sum(
                    row["usable_days_7"] >= 5 for row in rows
                ),
                "windows_with_all_7_usable_days": sum(row["usable_days_7"] == 7 for row in rows),
            }
        )
    protocol = {
        "purpose": "Source quality and historical-window coverage audit; no training or feature selection.",
        "metrics": METRICS,
        "steps_rule": "Sum 1440 unique valid minute slots; conflicting, invalid or non-minute records invalidate the day. Identical duplicates deduplicated.",
        "daily_minutes_rule": "One unique 0..1440 daily value at midnight; identical duplicates deduplicated, conflicts excluded.",
        "zero_warning": "Zero is retained, not imputed. Complete timestamps do not prove device wear or valid activity measurement.",
        "clock_warning": "Naive source calendar dates preserved. Fixed 1440-slot rule may exclude DST days. True timezone and upload/sync time are not established.",
        "windows": "Seven source dates ending origin-1 (lag 1), or origin-2 (lag 2). Origin-day data excluded.",
        "availability_warning": "Lags are assumptions for coverage analysis, not proof of information availability. Retrospective updates remain possible.",
        "candidate_warning": "All prepared candidates, including previously viewed February dates, are audited for coverage only. No outcomes used and no new untouched test set claimed.",
        "cross_metric_warning": "Daily categories audited separately; sums above 1440 are flagged, not reconciled or used as features.",
    }
    totals = defaultdict(dict)
    for row in daily:
        if row["metric"] != "steps" and row["usable_under_audit_rule"]:
            totals[(row["participant"], row["date"])][row["metric"]] = row["usable_daily_value"]
    complete_totals = [sum(values.values()) for values in totals.values() if len(values) == 4]
    report = {
        "source_files_audited": len(summaries),
        "participant_count_in_sources": len({row["participant"] for row in summaries}),
        "candidate_count": len(candidates),
        "cross_metric_days_with_all_4_categories": len(complete_totals),
        "cross_metric_days_with_sum_above_1440": sum(value > 1440 for value in complete_totals),
        "unparseable_timestamp_records": sum(
            row["unparseable_timestamp_records"] for row in summaries
        ),
        "candidate_window_summary": window_summary,
        "limitation": "Data presence does not establish predictive benefit, measurement accuracy, wear time or real-time availability.",
    }
    metadata = {
        "archive_sha256": digest(args.archive),
        "candidates_sha256": digest(candidate_path),
        "script_sha256": digest(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "source_quality.csv", summaries)
    write_csv(args.output / "daily_activity_audit.csv", daily)
    write_csv(args.output / "candidate_window_coverage.csv", coverage)
    write_csv(args.output / "candidate_window_summary.csv", window_summary)
    for name, content in (("protocol", protocol), ("summary", report), ("metadata", metadata)):
        (args.output / f"{name}.json").write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Results saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
