"""Reload exported models and verify source rows, predictions and arithmetic; no fit."""

import argparse
import json
from math import isclose, isfinite, sqrt
from pathlib import Path

from weight_dynamics.modeling.pmdata_export import (
    ATOL,
    GROUPS,
    candidate_key,
    digest,
    feature_values,
    prepare_sources,
    read_csv,
    read_json,
    write_json,
)
from weight_dynamics.modeling.research_artifact import load_research_artifact, research_input_vector


def verify(original, activity, reference, output):
    _, hashes, parts, selected, reference_rows = prepare_sources(original, activity, reference)
    manifest = read_json(output / "manifest.json")
    if manifest["status"] != "PASS" or manifest["source_sha256"] != hashes:
        raise ValueError("Export status/source fingerprints differ.")
    expected_files = {
        "protocol.json",
        "W.joblib",
        "WA.joblib",
        "predictions.csv",
        "membership.csv",
        "metrics.csv",
    }
    if set(manifest["files_sha256"]) != expected_files:
        raise ValueError("Export file list differs.")
    for name, fingerprint in manifest["files_sha256"].items():
        if digest(output / name) != fingerprint:
            raise ValueError(f"Saved export file changed: {name}")
    counts = {name: len(rows) for name, rows in parts.items()}
    if manifest["partition_counts"] != counts or manifest["models_exported"] != list(GROUPS):
        raise ValueError("Export partition counts or model list differ.")
    membership = read_csv(output / "membership.csv")
    expected_membership = [
        {
            "partition": part,
            **{
                name: row[name]
                for name in (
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
    if membership != expected_membership:
        raise ValueError("Saved train/validation/evaluation memberships differ.")
    saved = read_csv(output / "predictions.csv")
    keys = [(row["group"], row["partition"], *candidate_key(row)) for row in saved]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate exported prediction keys.")
    lookup = dict(zip(keys, saved, strict=True))
    expected_keys = {
        (group, part, *candidate_key(row))
        for group in GROUPS
        for part in ("validation", "evaluation")
        for row in parts[part]
    }
    if set(lookup) != expected_keys or manifest["predictions_checked"] != len(saved):
        raise ValueError("Exported prediction cohort differs.")
    source = {
        (r["group"], r["partition"], *candidate_key(r)): r
        for r in reference_rows
        if r["fold"] == "3" and r["group"] in GROUPS and r["family"] == "RandomForest"
    }
    if set(source) != expected_keys:
        raise ValueError("Reference forecast keys differ.")
    for group in GROUPS:
        artifact = load_research_artifact(output / f"{group}.joblib")
        contract = artifact.contract
        if (
            contract.source_kind,
            contract.feature_group,
            contract.horizon_days,
            contract.activity_lag_days,
            contract.target_definition,
        ) != ("pmdata", group, 7, 0 if group == "W" else 1, "weight_change_from_latest_kg"):
            raise ValueError("Loaded contract differs from the frozen replay scope.")
        if contract.source_sha256 != hashes[
            "activity_candidates"
        ] or contract.protocol_sha256 != digest(output / "protocol.json"):
            raise ValueError("Loaded contract fingerprints differ.")
        if (
            artifact.training_rows != counts["train"]
            or str(contract.training_labels_available_before.date()) != "2019-12-21"
        ):
            raise ValueError("Loaded training count or availability boundary differs.")
        params = artifact.pipeline.named_steps["model"].get_params()
        if (
            any(params[name] != value for name, value in selected[group]["parameters"].items())
            or params["random_state"] != 42
            or params["n_jobs"] != 1
        ):
            raise ValueError("Loaded estimator parameters differ from frozen selection.")
        for part in ("validation", "evaluation"):
            for row in parts[part]:
                key = (group, part, *candidate_key(row))
                prediction = lookup[key]
                vector = research_input_vector(contract, feature_values(row, contract))
                # Independent reconstruction of delta, rather than calling the forecast wrapper.
                actual_prediction = float(artifact.pipeline.predict(vector)[0]) + float(
                    row["latest_weight_kg"]
                )
                checks = (
                    (actual_prediction, float(prediction["predicted_weight_kg"])),
                    (actual_prediction, float(source[key]["predicted_weight_kg"])),
                    (
                        float(prediction["reference_prediction_kg"]),
                        float(source[key]["predicted_weight_kg"]),
                    ),
                    (float(prediction["persistence_weight_kg"]), float(row["latest_weight_kg"])),
                    (float(prediction["actual_weight_kg"]), float(row["target_weight_kg"])),
                )
                if any(not isfinite(a) or not isfinite(b) or abs(a - b) > ATOL for a, b in checks):
                    raise ValueError(
                        f"Loaded prediction, reference, label or baseline differs: {key}"
                    )
    metrics = read_csv(output / "metrics.csv")
    if {(r["group"], r["partition"]) for r in metrics} != {
        (group, part) for group in GROUPS for part in ("validation", "evaluation")
    } or len(metrics) != 4:
        raise ValueError("Metric group list differs.")
    for metric in metrics:
        rows = [
            r
            for r in saved
            if r["group"] == metric["group"] and r["partition"] == metric["partition"]
        ]
        errors = [abs(float(r["predicted_weight_kg"]) - float(r["actual_weight_kg"])) for r in rows]
        baseline = [
            abs(float(r["persistence_weight_kg"]) - float(r["actual_weight_kg"])) for r in rows
        ]
        if int(metric["n"]) != len(rows):
            raise ValueError("Metric row count differs.")
        expected = {
            "mae_kg": sum(errors) / len(rows),
            "rmse_kg": sqrt(sum(e**2 for e in errors) / len(rows)),
            "persistence_mae_kg": sum(baseline) / len(rows),
        }
        if any(
            not isclose(float(metric[name]), value, abs_tol=ATOL, rel_tol=1e-12)
            for name, value in expected.items()
        ):
            raise ValueError("Independently recalculated metrics differ.")
    return {
        "status": "PASS",
        "models_loaded": 2,
        "predictions_checked": len(saved),
        "memberships_checked": len(membership),
        "metric_groups_recalculated": 4,
        "checks": [
            "Source/output hashes",
            "Frozen parameters and training memberships",
            "Loaded pipeline delta reconstruction",
            "Reference prediction parity",
            "Independent MAE/RMSE/Persistence arithmetic",
        ],
        "limitation": "No refit in this verification; no new unseen test or superiority claim. Source partition helper is shared.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--reference", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/artifact_export_v13")
    )
    args = parser.parse_args()
    result = verify(args.original, args.input, args.reference, args.output)
    write_json(args.output / "independent_verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
