"""Recompute all six W features from saved report events, without model fitting."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, datetime
from math import isclose, isfinite
from pathlib import Path

import weight_dynamics.data_preparation.research_weight_features as feature_module
from weight_dynamics.data_preparation.research_weight_features import (
    RESEARCH_WEIGHT_FEATURE_NAMES,
    ResearchWeightEvent,
    build_research_weight_features,
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not required <= set(names):
            raise ValueError(f"Missing or duplicate required columns: {path.name}")
        rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"Empty or malformed CSV: {path.name}")
    return rows


def verify(input_path: Path) -> dict:
    reports_path = input_path / "report_events.csv"
    candidates_path = input_path / "forecast_candidates.csv"
    reports = read_rows(
        reports_path,
        {
            "participant",
            "reported_date",
            "availability_time_assumed",
            "weight_kg",
            "report_eligible",
        },
    )
    candidates = read_rows(
        candidates_path,
        {
            "participant",
            "origin_date",
            "forecast_cutoff_assumed",
            "horizon_days",
            "latest_observation_date",
            *RESEARCH_WEIGHT_FEATURE_NAMES,
        },
    )
    subjects: dict[str, list[ResearchWeightEvent]] = defaultdict(list)
    for row in reports:
        if row["report_eligible"] not in ("True", "False"):
            raise ValueError("Unexpected report eligibility flag.")
        if row["report_eligible"] == "False" or not row["weight_kg"]:
            continue
        subjects[row["participant"]].append(
            ResearchWeightEvent(
                row["participant"],
                date.fromisoformat(row["reported_date"]),
                datetime.fromisoformat(row["availability_time_assumed"]),
                float(row["weight_kg"]),
            )
        )
    cache, seen, counts, participants = {}, set(), Counter(), set()
    max_error = 0.0
    for row in candidates:
        horizon = int(row["horizon_days"])
        if horizon not in (7, 14):
            raise ValueError("Expected PMData candidate horizons 7 and/or 14.")
        key = (row["participant"], row["origin_date"], horizon)
        if key in seen:
            raise ValueError(f"Duplicate candidate key: {key}")
        seen.add(key)
        origin_key = (row["participant"], row["origin_date"], row["forecast_cutoff_assumed"])
        if origin_key not in cache:
            cache[origin_key] = build_research_weight_features(
                subjects[row["participant"]],
                subject_id=row["participant"],
                origin_date=date.fromisoformat(row["origin_date"]),
                cutoff=datetime.fromisoformat(row["forecast_cutoff_assumed"]),
            )
        actual = cache[origin_key]
        if actual.latest_observation_date.isoformat() != row["latest_observation_date"]:
            raise ValueError(f"Latest observation date mismatch: {key}")
        for name in RESEARCH_WEIGHT_FEATURE_NAMES:
            saved = float(row[name])
            rebuilt = float(getattr(actual, name))
            if not isfinite(saved) or not isclose(saved, rebuilt, rel_tol=1e-12, abs_tol=1e-10):
                raise ValueError(f"Feature mismatch: {key}, {name}")
            max_error = max(max_error, abs(saved - rebuilt))
        counts[horizon] += 1
        participants.add(row["participant"])
    return {
        "status": "PASS",
        "schema": "pmdata_weight_v1",
        "candidate_rows_checked": len(candidates),
        "distinct_origin_cutoffs_checked": len(cache),
        "numeric_feature_values_checked": len(candidates) * len(RESEARCH_WEIGHT_FEATURE_NAMES),
        "participants": len(participants),
        "rows_by_horizon": dict(sorted(counts.items())),
        "feature_names": RESEARCH_WEIGHT_FEATURE_NAMES,
        "maximum_absolute_feature_difference": max_error,
        "tolerances": {"relative": 1e-12, "absolute": 1e-10},
        "source_sha256": {
            reports_path.name: digest(reports_path),
            candidates_path.name: digest(candidates_path),
            "research_weight_features.py": digest(Path(feature_module.__file__)),
            "verification_script": digest(Path(__file__)),
        },
        "checks": [
            "Six ordered W values rebuilt from saved eligible report events",
            "Observation dates and availability cutoffs applied before daily conflict handling",
            "Five usable dates in inclusive fourteen-day window; maximum staleness seven days",
            "Latest usable observation date and all numeric values match saved candidates",
            "Unique candidate keys; no labels used as feature inputs; no model fitting",
        ],
        "limitation": (
            "Confirms consistency with saved PMData preparation, not independent timestamp truth, "
            "model accuracy or application serving parity. Application adapters and the separate "
            "research model artifact are not implemented by this step."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/generated/pmdata/feature_alignment_v11"),
    )
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not an empty directory. Choose a new output path.")
    result = verify(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "alignment_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Alignment report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
