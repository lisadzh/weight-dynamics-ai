"""Rebuild eight activity features for both saved lags without changing old outputs."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime, time
from math import isclose, isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

import weight_dynamics.data_preparation.research_activity_features as feature_module
from weight_dynamics.data_preparation.research_activity_features import (
    RESEARCH_ACTIVITY_FEATURE_NAMES,
    RESEARCH_ACTIVITY_METRICS,
    ResearchActivityDay,
    build_research_activity_features,
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_csv(path: Path, required: set[str]) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"Missing/duplicate CSV columns: {path.name}")
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"Empty or malformed CSV: {path.name}")
    return fields, rows


def audit_days(path: Path, zone: ZoneInfo) -> dict[str, list[ResearchActivityDay]]:
    _, rows = read_csv(
        path,
        {
            "participant",
            "metric",
            "date",
            "usable_under_audit_rule",
            "distinct_valid_slots",
            "invalid_value_records",
            "unexpected_time_records",
            "conflicting_duplicates",
            "usable_daily_value",
        },
    )
    subjects, categories, seen = defaultdict(list), defaultdict(dict), set()
    for row in rows:
        if row["metric"] not in RESEARCH_ACTIVITY_METRICS:
            continue
        day = date.fromisoformat(row["date"])
        key = (row["participant"], row["metric"], day)
        if key in seen:
            raise ValueError(f"Duplicate audited category/date: {key}")
        seen.add(key)
        if row["usable_under_audit_rule"] not in ("True", "False"):
            raise ValueError("Unexpected daily usability flag.")
        if row["usable_under_audit_rule"] == "False":
            continue
        if int(row["distinct_valid_slots"]) != 1 or any(
            int(row[name]) != 0
            for name in (
                "invalid_value_records",
                "unexpected_time_records",
                "conflicting_duplicates",
            )
        ):
            raise ValueError(f"Usable daily value contradicts audit quality flags: {key}")
        event = ResearchActivityDay(
            row["participant"],
            row["metric"],
            day,
            float(row["usable_daily_value"]),
            # Explicit retrospective assumption, not observed upload/sync time.
            datetime.combine(day, time.max, zone),
        )
        subjects[event.subject_id].append(event)
        categories[(event.subject_id, day)][event.metric] = event.minutes
    if not subjects:
        raise ValueError("No usable activity-category days.")
    if any(len(values) == 4 and sum(values.values()) > 1440 for values in categories.values()):
        raise ValueError("Four audited daily activity categories exceed 1440 minutes.")
    return subjects


def verify(original: Path, audit: Path, enriched: Path, timezone_name: str) -> dict:
    zone = ZoneInfo(timezone_name)
    candidate_path = original / "forecast_candidates.csv"
    daily_path = audit / "daily_activity_audit.csv"
    audit_meta_path = audit / "metadata.json"
    features_meta_path = enriched / "metadata.json"
    audit_meta = json.loads(audit_meta_path.read_text(encoding="utf-8-sig"))
    features_meta = json.loads(features_meta_path.read_text(encoding="utf-8-sig"))
    expected = {
        "candidates_sha256": digest(candidate_path),
        "daily_audit_sha256": digest(daily_path),
        "audit_metadata_sha256": digest(audit_meta_path),
        "archive_sha256_from_audit": audit_meta["archive_sha256"],
    }
    if audit_meta["candidates_sha256"] != expected["candidates_sha256"]:
        raise ValueError("Candidate source does not match preceding activity audit.")
    if any(features_meta[name] != value for name, value in expected.items()):
        raise ValueError("Activity feature metadata does not match source hashes.")
    fields, original_rows = read_csv(
        candidate_path,
        {
            "participant",
            "origin_date",
            "horizon_days",
            "forecast_cutoff_assumed",
        },
    )
    keys = [(r["participant"], r["origin_date"], r["horizon_days"]) for r in original_rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate original candidate keys.")
    subjects = audit_days(daily_path, zone)
    counts, horizons, output_hashes = {}, defaultdict(int), {}
    participants, cache = set(), {}
    total, missing, max_error = 0, 0, 0.0
    for lag in (1, 2):
        path = enriched / f"forecast_candidates_activity_lag{lag}.csv"
        output_hashes[path.name] = digest(path)
        if features_meta["output_sha256"][path.name] != output_hashes[path.name]:
            raise ValueError(f"Saved feature file hash changed: {path.name}")
        saved_fields, rows = read_csv(path, set(fields) | set(RESEARCH_ACTIVITY_FEATURE_NAMES))
        if saved_fields != fields + list(RESEARCH_ACTIVITY_FEATURE_NAMES):
            raise ValueError(f"Saved feature column order differs: {path.name}")
        if len(rows) != len(original_rows):
            raise ValueError(f"Saved feature row count differs: {path.name}")
        for old, row in zip(original_rows, rows, strict=True):
            if any(old[field] != row[field] for field in fields):
                raise ValueError("Original values or candidate row order changed.")
            horizon = int(row["horizon_days"])
            if horizon not in (7, 14):
                raise ValueError("Expected PMData horizons 7 and/or 14.")
            participants.add(row["participant"])
            horizons[f"lag{lag}_horizon{horizon}"] += 1
            cutoff = datetime.fromisoformat(row["forecast_cutoff_assumed"])
            if cutoff.utcoffset() is None:
                raise ValueError("Candidate cutoff must include a timezone.")
            origin = date.fromisoformat(row["origin_date"])
            key = (row["participant"], origin, cutoff, lag)
            if key not in cache:
                cache[key] = build_research_activity_features(
                    subjects.get(row["participant"], ()),
                    subject_id=row["participant"],
                    origin_date=origin,
                    cutoff=cutoff.astimezone(zone),
                    lag_days=lag,
                )
            for name, value in zip(RESEARCH_ACTIVITY_FEATURE_NAMES, cache[key].values, strict=True):
                total += 1
                if value is None:
                    if row[name] != "":
                        raise ValueError(f"Expected missing mean: {key}, {name}")
                    missing += 1
                else:
                    saved = float(row[name])
                    if not isfinite(saved) or not isclose(
                        saved, value, rel_tol=1e-12, abs_tol=1e-10
                    ):
                        raise ValueError(f"Activity feature mismatch: {key}, {name}")
                    max_error = max(max_error, abs(saved - value))
        counts[str(lag)] = len(rows)
    return {
        "status": "PASS",
        "schema": "pmdata_activity_v1",
        "rows_checked_per_lag": counts,
        "rows_by_lag_and_horizon": dict(horizons),
        "participants": len(participants),
        "feature_values_checked": total,
        "numeric_values_checked": total - missing,
        "missing_means_checked": missing,
        "maximum_absolute_numeric_difference": max_error,
        "feature_names": RESEARCH_ACTIVITY_FEATURE_NAMES,
        "source_sha256": {
            **expected,
            **output_hashes,
            "activity_metadata": digest(features_meta_path),
            "feature_module": digest(Path(feature_module.__file__)),
            "verification_script": digest(Path(__file__)),
        },
        "availability_assumption": f"End of source calendar day in {timezone_name}; sync unknown.",
        "checks": [
            "Source audit and saved activity-feature hashes linked",
            "Usable daily category values checked against preceding audit quality rules",
            "All original candidate fields and order retained under both lags",
            "All eight means/counts and exact missing-value positions rebuilt for both lags",
            "Seven-day windows exclude origin; means require five observed days",
        ],
        "limitation": (
            "Saved-data/formula consistency only. Assumed availability is not verified sync time. "
            "No model fitting, predictive-benefit claim or mapping from manual active_minutes."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--audit", type=Path, default=Path("reports/generated/pmdata/activity_audit_v05")
    )
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument("--timezone", default="UTC")
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_alignment_v12")
    )
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not an empty directory. Choose a new output path.")
    result = verify(args.original, args.audit, args.input, args.timezone)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "alignment_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Activity alignment report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
