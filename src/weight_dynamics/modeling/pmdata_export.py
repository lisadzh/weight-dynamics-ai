"""Replay frozen v08 fold-3 W/WA configurations; no new model selection."""

import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from math import isclose, isfinite, sqrt
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from weight_dynamics.modeling.research_artifact import (
    build_research_artifact,
    load_research_artifact,
    make_research_pipeline,
    predict_research_weight,
    research_input_vector,
    save_research_artifact,
)
from weight_dynamics.modeling.research_schema import (
    ResearchForecastContract,
    research_feature_names,
)

FOLD = {
    "fold": 3,
    "validation_start": "2019-12-21",
    "evaluation_start": "2020-01-11",
    "evaluation_end": "2020-01-18",
}
GROUPS = ("W", "WA")
ATOL = 1e-9


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, content):
    Path(path).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or not rows:
        raise ValueError(f"Empty CSV or duplicate columns: {path}")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV: {path}")
    return rows


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def candidate_key(row):
    return row["participant"], row["origin_date"], row["target_date"]


def partition(row):
    if int(row["horizon_days"]) != 7:
        return None
    origin = date.fromisoformat(row["origin_date"])
    target = date.fromisoformat(row["target_date"])
    available = datetime.fromisoformat(row["target_first_available_assumed"])
    cutoff = datetime.fromisoformat(row["forecast_cutoff_assumed"])
    if available.utcoffset() is None or cutoff.utcoffset() is None:
        raise ValueError("Candidate timestamps must include a timezone.")
    information = datetime.fromisoformat(row["latest_weight_information_time"])
    if information.utcoffset() is None or information > cutoff or cutoff.date() != origin:
        raise ValueError("Weight information is unavailable at the candidate origin cutoff.")
    if date.fromisoformat(row["latest_observation_date"]) > origin:
        raise ValueError("Latest weight observation is after the candidate origin.")
    if target != origin + timedelta(days=7):
        raise ValueError("Candidate target date differs from the seven-day horizon.")
    # Match the original date-based boundary policy exactly, including purging.
    label_end = max(str(target), row["target_first_available_assumed"][:10])
    day = str(origin)
    if day < FOLD["validation_start"] and label_end < FOLD["validation_start"]:
        return "train"
    if (
        FOLD["validation_start"] <= day < FOLD["evaluation_start"]
        and label_end < FOLD["evaluation_start"]
    ):
        return "validation"
    if FOLD["evaluation_start"] <= day < FOLD["evaluation_end"] and label_end < "2020-02-01":
        return "evaluation"
    return None


def contract_for(group, source_hash, protocol_hash):
    return ResearchForecastContract(
        source_kind="pmdata",
        source_name=f"pmdata_v08_fold3_{group}",
        source_sha256=source_hash,
        protocol_sha256=protocol_hash,
        horizon_days=7,
        feature_group=group,
        activity_lag_days=0 if group == "W" else 1,
        target_definition="weight_change_from_latest_kg",
        training_labels_available_before=datetime(2019, 12, 21, tzinfo=UTC),
    )


def feature_values(row, contract):
    return {
        name: float(row[name]) if row[name] else None for name in research_feature_names(contract)
    }


def score(rows, group, part):
    chosen = [row for row in rows if row["group"] == group and row["partition"] == part]
    errors = [abs(float(r["predicted_weight_kg"]) - float(r["actual_weight_kg"])) for r in chosen]
    baseline = [
        abs(float(r["persistence_weight_kg"]) - float(r["actual_weight_kg"])) for r in chosen
    ]
    return {
        "group": group,
        "partition": part,
        "n": len(chosen),
        "mae_kg": sum(errors) / len(errors),
        "rmse_kg": sqrt(sum(e * e for e in errors) / len(errors)),
        "persistence_mae_kg": sum(baseline) / len(baseline),
    }


def source_paths(original, activity, reference):
    return {
        "original_candidates": original / "forecast_candidates.csv",
        "activity_candidates": activity / "forecast_candidates_activity_lag1.csv",
        "activity_metadata": activity / "metadata.json",
        "reference_protocol": reference / "protocol.json",
        "reference_selection": reference / "selection_before_evaluation.json",
        "reference_metadata": reference / "run_metadata.json",
        "reference_predictions": reference / "predictions.csv",
        "reference_verification": reference / "independent_verification.json",
    }


def prepare_sources(original, activity, reference):
    paths = source_paths(original, activity, reference)
    hashes = {name: digest(path) for name, path in paths.items()}
    metadata, protocol = (
        read_json(paths["reference_metadata"]),
        read_json(paths["reference_protocol"]),
    )
    if read_json(paths["reference_verification"])["status"] != "PASS":
        raise ValueError("Reference v08 verification must pass before export.")
    expected_inputs = {
        hashes[name]
        for name in (
            "original_candidates",
            "activity_candidates",
            "activity_metadata",
        )
    }
    if set(metadata["input_sha256"].values()) != expected_inputs:
        raise ValueError("Export inputs differ from the v08 source fingerprints.")
    if (
        metadata["protocol_sha256"] != hashes["reference_protocol"]
        or metadata["selection_sha256"] != hashes["reference_selection"]
    ):
        raise ValueError("Reference protocol or selected parameters changed.")
    for name in ("numpy", "scikit-learn", "scipy", "joblib"):
        if metadata["versions"][name] != version(name):
            raise ValueError(
                f"Reference runtime mismatch for {name}; use the recorded environment."
            )
    if (
        protocol["horizon_days"],
        protocol["lag_days"],
        protocol["family"],
        protocol["target"],
        protocol["seed"],
    ) != (7, 1, "RandomForest", "delta", 42):
        raise ValueError("Unsupported v08 reference protocol.")
    if [fold for fold in protocol["folds"] if fold["fold"] == 3] != [FOLD]:
        raise ValueError("Reference fold 3 boundaries differ.")
    names = research_feature_names(contract_for("WA", "a" * 64, "b" * 64))
    if (
        protocol["original_features"]["W"] != list(names[:6])
        or protocol["activity_means"] != list(names[6:10])
        or protocol["activity_counts"] != list(names[10:])
    ):
        raise ValueError("Reference feature ordering differs from the research artifact schema.")
    preparation = read_json(paths["activity_metadata"])
    if (
        preparation["candidates_sha256"] != hashes["original_candidates"]
        or preparation["output_sha256"][paths["activity_candidates"].name]
        != hashes["activity_candidates"]
    ):
        raise ValueError("Activity preparation source fingerprints differ.")
    old, rows = read_csv(paths["original_candidates"]), read_csv(paths["activity_candidates"])
    if len(old) != len(rows):
        raise ValueError("Candidate counts differ.")
    keys = [(r["participant"], r["origin_date"], r["horizon_days"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate candidate keys.")
    for before, after in zip(old, rows, strict=True):
        if any(after.get(name) != value for name, value in before.items()):
            raise ValueError("Original candidate fields or order changed.")
    parts = {
        name: [row for row in rows if partition(row) == name]
        for name in ("train", "validation", "evaluation")
    }
    if not all(parts.values()):
        raise ValueError("Empty replay partition.")
    train_people = {row["participant"] for row in parts["train"]}
    if any(
        {row["participant"] for row in parts[part]} - train_people
        for part in ("validation", "evaluation")
    ):
        raise ValueError("Replay requires observed participants in every partition.")
    selections = read_json(paths["reference_selection"])
    selected = {}
    for group in GROUPS:
        choices = [r for r in selections if r["fold"] == 3 and r["group"] == group]
        if len(choices) != 1 or choices[0]["parameters"] not in protocol["grid"]:
            raise ValueError("Missing/ambiguous frozen selection or unsupported grid parameters.")
        selected[group] = choices[0]
    reference_rows = read_csv(paths["reference_predictions"])
    return paths, hashes, parts, selected, reference_rows


def export_pmdata_artifacts(original: Path, activity: Path, reference: Path, output: Path):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output is not empty. Use a new path to preserve existing files.")
    paths, hashes, parts, selected, reference_rows = prepare_sources(original, activity, reference)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "purpose": "Exact replay/export of two previously inspected v08 fold-3 configurations.",
        "fold": FOLD,
        "groups": GROUPS,
        "source_sha256": hashes,
        "selection": selected,
        "selection_policy": "Reuse frozen per-group parameters; no new search.",
        "training": "Train only, no train+validation refit. Seven-day delta, RandomForest seed42 n_jobs1.",
        "comparison": "Replay validation/evaluation predictions, then compare saved/reloaded artifacts.",
        "absolute_tolerance": ATOL,
        "limitation": "Not a new test, final production fit, group winner selection or superiority claim.",
    }
    write_json(output / "protocol.json", protocol)
    protocol_hash = digest(output / "protocol.json")
    artifacts, predictions, maximum = {}, [], 0.0
    for group in GROUPS:
        print(f"Replaying frozen v08 fold=3 group={group}", flush=True)
        contract = contract_for(group, hashes["activity_candidates"], protocol_hash)
        train = parts["train"]
        x = np.concatenate(
            [research_input_vector(contract, feature_values(row, contract)) for row in train]
        )
        y = np.asarray([float(r["target_weight_kg"]) - float(r["latest_weight_kg"]) for r in train])
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite training targets.")
        pipe = make_research_pipeline(
            contract,
            RandomForestRegressor(
                **selected[group]["parameters"],
                random_state=42,
                n_jobs=1,
            ),
        ).fit(x, y)
        artifacts[group] = build_research_artifact(contract, pipe, training_rows=len(train))
        for part in ("validation", "evaluation"):
            expected_rows = [
                r
                for r in reference_rows
                if r["fold"] == "3"
                and r["group"] == group
                and r["family"] == "RandomForest"
                and r["partition"] == part
            ]
            expected = {candidate_key(r): r for r in expected_rows}
            if len(expected) != len(expected_rows) or set(expected) != {
                candidate_key(r) for r in parts[part]
            }:
                raise ValueError("Reference replay rows differ or contain duplicates.")
            for row in parts[part]:
                result = predict_research_weight(
                    artifacts[group],
                    feature_values(row, contract),
                    horizon_days=7,
                    activity_lag_days=contract.activity_lag_days,
                )
                previous = expected[candidate_key(row)]
                if (
                    previous["actual_weight_kg"] != row["target_weight_kg"]
                    or previous["latest_weight_kg"] != row["latest_weight_kg"]
                    or previous["target_first_available_assumed"]
                    != row["target_first_available_assumed"]
                ):
                    raise ValueError("Reference labels or latest weight differ.")
                difference = abs(
                    result.predicted_weight_kg - float(previous["predicted_weight_kg"])
                )
                if not isfinite(difference) or difference > ATOL:
                    raise ValueError(
                        f"Replay differs from saved v08 predictions: {group}, {candidate_key(row)}"
                    )
                maximum = max(maximum, difference)
                predictions.append(
                    {
                        "group": group,
                        "partition": part,
                        **{
                            name: row[name]
                            for name in ("participant", "origin_date", "target_date")
                        },
                        "actual_weight_kg": row["target_weight_kg"],
                        "predicted_weight_kg": result.predicted_weight_kg,
                        "persistence_weight_kg": result.persistence_weight_kg,
                        "reference_prediction_kg": previous["predicted_weight_kg"],
                    }
                )
        validation_mae = score(predictions, group, "validation")["mae_kg"]
        if not isclose(
            validation_mae, selected[group]["validation_mae_kg"], rel_tol=1e-12, abs_tol=ATOL
        ):
            raise ValueError("Replayed validation MAE differs from the frozen selection record.")
    # Both refits must agree with prior predictions before either artifact is published.
    for group, artifact in artifacts.items():
        save_research_artifact(artifact, output / f"{group}.joblib")
        restored = load_research_artifact(output / f"{group}.joblib")
        for row in parts["validation"] + parts["evaluation"]:
            values = feature_values(row, restored.contract)
            args = {"horizon_days": 7, "activity_lag_days": restored.contract.activity_lag_days}
            if predict_research_weight(artifact, values, **args) != predict_research_weight(
                restored, values, **args
            ):
                raise ValueError("Prediction changed after artifact loading.")
    write_csv(output / "predictions.csv", predictions)
    memberships = [
        {
            "partition": part,
            **{
                k: row[k]
                for k in (
                    "participant",
                    "origin_date",
                    "target_date",
                    "target_first_available_assumed",
                )
            },
        }
        for part, rows in parts.items()
        for row in rows
    ]
    write_csv(output / "membership.csv", memberships)
    metrics = [
        score(predictions, group, part) for group in GROUPS for part in ("validation", "evaluation")
    ]
    write_csv(output / "metrics.csv", metrics)
    files = (
        "protocol.json",
        "W.joblib",
        "WA.joblib",
        "predictions.csv",
        "membership.csv",
        "metrics.csv",
    )
    manifest = {
        "status": "PASS",
        "source_sha256": hashes,
        "files_sha256": {name: digest(output / name) for name in files},
        "partition_counts": {name: len(rows) for name, rows in parts.items()},
        "models_exported": list(GROUPS),
        "predictions_checked": len(predictions),
        "maximum_reference_difference_kg": maximum,
        "module_sha256": digest(Path(__file__)),
        "runtime_versions": dict(artifacts["W"].runtime_versions),
        "limitation": protocol["limitation"],
    }
    write_json(output / "manifest.json", manifest)
    return manifest
