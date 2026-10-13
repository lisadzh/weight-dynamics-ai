"""Matched development comparison of delta forecasts with and without activity."""

import argparse
import hashlib
import json
import math
import platform
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
import run_pmdata_experiment as base
import run_pmdata_rolling_experiment as rolling
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

ACTIVITY = [
    f"activity_{metric}_{suffix}"
    for metric in (
        "lightly_active_minutes",
        "moderately_active_minutes",
        "very_active_minutes",
        "sedentary_minutes",
    )
    for suffix in ("mean_7", "observed_days_7")
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["participant"], row["origin_date"], int(row["horizon_days"])


def metrics(rows, predictions):
    errors, people = [], defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        value = float(prediction)
        if not math.isfinite(value):
            raise ValueError("Nonfinite forecast.")
        error = abs(float(row["target_weight_kg"]) - value)
        errors.append(error)
        people[row["participant"]].append(error)
    return {
        "n": len(errors),
        "participants": len(people),
        "mae_kg": mean(errors),
        "rmse_kg": math.sqrt(mean(error * error for error in errors)),
        "macro_participant_mae_kg": mean(mean(values) for values in people.values()),
    }


def forecast(entry, rows):
    last = np.asarray([float(row["latest_weight_kg"]) for row in rows])
    if entry["family"] == "Persistence":
        return last
    return entry["pipeline"].predict(base.matrix(rows, entry["group"])) + last


def identity(entry):
    return {
        field: entry[field] for field in ("fold", "horizon_days", "lag_days", "group", "family")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_experiment_v07")
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new output path.")
    original_path = args.original / "forecast_candidates.csv"
    original = base.read_rows(original_path)
    if not original or len({key(row) for row in original}) != len(original):
        parser.error("Empty or duplicate original candidates.")
    metadata_path = args.input / "metadata.json"
    feature_metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if feature_metadata["candidates_sha256"] != digest(original_path):
        parser.error("Original candidate hash does not match feature preparation.")
    prepared = {0: original}
    sources = {str(original_path): digest(original_path), str(metadata_path): digest(metadata_path)}
    for lag in (1, 2):
        path = args.input / f"forecast_candidates_activity_lag{lag}.csv"
        if feature_metadata["output_sha256"][path.name] != digest(path):
            parser.error(f"Prepared output hash mismatch: {path.name}")
        rows = base.read_rows(path)
        if len(rows) != len(original):
            parser.error("Activity candidate row count differs.")
        for old, new in zip(original, rows, strict=True):
            if any(new.get(field) != value for field, value in old.items()):
                parser.error("Original candidate fields or order changed.")
            for feature in ACTIVITY:
                value = new[feature]
                if feature.endswith("observed_days_7"):
                    count = int(value)
                    if not 0 <= count <= 7:
                        parser.error("Activity coverage outside 0..7.")
                elif value and (not math.isfinite(float(value)) or not 0 <= float(value) <= 1440):
                    parser.error("Invalid activity mean.")
            for feature in ACTIVITY[::2]:
                count = int(new[feature.replace("mean_7", "observed_days_7")])
                if bool(new[feature]) != (count >= 5):
                    parser.error("Activity mean contradicts prespecified minimum-day rule.")
        prepared[lag] = rows
        sources[str(path)] = digest(path)
    for row in original:
        cutoff = datetime.fromisoformat(row["forecast_cutoff_assumed"])
        if datetime.fromisoformat(row["latest_weight_information_time"]) > cutoff:
            parser.error("Weight information after forecast cutoff.")
        if (
            row["latest_wellness_information_time"]
            and datetime.fromisoformat(row["latest_wellness_information_time"]) > cutoff
        ):
            parser.error("Wellness information after forecast cutoff.")
        if (
            datetime.fromisoformat(row["target_date"]) - datetime.fromisoformat(row["origin_date"])
        ).days != int(row["horizon_days"]):
            parser.error("Target horizon mismatch.")
    # Register new feature groups in memory only; existing helper files are unchanged.
    base.GROUPS["WA"] = list(base.GROUPS["W"]) + ACTIVITY
    base.GROUPS["WPLA"] = list(base.GROUPS["WPL"]) + ACTIVITY
    grids = {
        "Ridge": [{"alpha": value} for value in base.CONFIG["ridge_alphas"]],
        "RandomForest": base.CONFIG["random_forest_grid"],
    }
    variants = [(0, "W"), (0, "WPL"), (1, "WA"), (1, "WPLA"), (2, "WA"), (2, "WPLA")]
    protocol = {
        "scope": "Development diagnostic on previously inspected PMData, not a fresh final test.",
        "folds": rolling.FOLDS,
        "outcome_availability_before": "2020-02-01",
        "horizons_days": [7, 14],
        "target": "delta from latest known weight",
        "numeric_features": {
            group: list(base.GROUPS[group]) for group in ("W", "WA", "WPL", "WPLA")
        },
        "profile_categorical_feature": "gender_source_normalized",
        "variants": [{"lag_days": lag, "group": group} for lag, group in variants],
        "grids": grids,
        "seed": 42,
        "selection": "Minimum pooled validation MAE per family/group/lag; first grid entry wins exact ties.",
        "fit_policy": "Train-only preprocessing and fitting; no refit on validation; controls fitted once and shared across lags.",
        "primary": "Lag 1 WA-W and WPLA-WPL; compare to persistence separately.",
        "sensitivity": "Lag 2 retrained with the same procedure, not chosen retrospectively as primary.",
        "cohort": "All original rows retained; identical partition keys for all feature variants.",
        "availability_limit": "Activity source calendar lags do not prove upload time. Existing weight/wellness timestamp assumptions are retained.",
        "statistical_limit": "Dependent forecast windows and small participant sample; no causal or population claim, no significance test.",
        "controls": "Fresh controls under current environment; no mixing with saved predictions from other runs.",
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    fitted, selections, trials, split_counts = [], [], [], []
    for fold in rolling.FOLDS:
        for horizon in (7, 14):
            partitions = {lag: rolling.parts(rows, fold, horizon) for lag, rows in prepared.items()}
            for part in ("train", "validation", "evaluation"):
                expected = [key(row) for row in partitions[0][part]]
                for lag in (1, 2):
                    if [key(row) for row in partitions[lag][part]] != expected:
                        raise ValueError("Unmatched partition cohorts.")
                examples = partitions[0][part]
                split_counts.append(
                    {
                        "fold": fold["fold"],
                        "horizon_days": horizon,
                        "partition": part,
                        "n": len(examples),
                        "participants": len({row["participant"] for row in examples}),
                    }
                )
            baseline = {
                "fold": fold["fold"],
                "horizon_days": horizon,
                "lag_days": 0,
                "group": "W",
                "family": "Persistence",
                "parameters": {},
            }
            fitted.append((baseline, partitions[0]))
            for lag, group in variants:
                subsets = partitions[lag]
                train, val = subsets["train"], subsets["validation"]
                x = base.matrix(train, group)
                y = np.asarray(
                    [
                        float(row["target_weight_kg"]) - float(row["latest_weight_kg"])
                        for row in train
                    ]
                )
                for family, grid in grids.items():
                    print(
                        f"Training fold={fold['fold']} horizon={horizon} lag={lag} group={group} family={family}",
                        flush=True,
                    )
                    choices = []
                    for parameters in grid:
                        model = (
                            Ridge(**parameters)
                            if family == "Ridge"
                            else RandomForestRegressor(**parameters, random_state=42, n_jobs=1)
                        )
                        pipe = base.pipeline(group, model).fit(x, y)
                        scale = (
                            pipe.named_steps["prepare"]
                            .named_transformers_["numeric"]
                            .named_steps["scale"]
                        )
                        if int(scale.n_samples_seen_) != len(train):
                            raise ValueError(
                                "Preprocessing sample count differs from training size."
                            )
                        entry = {
                            "fold": fold["fold"],
                            "horizon_days": horizon,
                            "lag_days": lag,
                            "group": group,
                            "family": family,
                            "parameters": parameters,
                            "pipeline": pipe,
                        }
                        score = metrics(val, forecast(entry, val))["mae_kg"]
                        trials.append(
                            {
                                **identity(entry),
                                "parameters": json.dumps(parameters, sort_keys=True),
                                "validation_mae_kg": score,
                            }
                        )
                        choices.append((score, entry))
                    score, chosen = min(choices, key=lambda item: item[0])
                    selections.append(
                        {
                            **identity(chosen),
                            "parameters": chosen["parameters"],
                            "validation_mae_kg": score,
                        }
                    )
                    fitted.append((chosen, subsets))
    # Freeze every per-variant parameter choice before evaluation scores are computed.
    (out / "selection_before_evaluation.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    predictions, scores, pooled = [], [], defaultdict(list)
    for entry, subsets in fitted:
        for part in ("validation", "evaluation"):
            examples = subsets[part]
            values = forecast(entry, examples)
            meta = {**identity(entry), "partition": part}
            scores.append(
                {
                    **meta,
                    "parameters": json.dumps(entry["parameters"], sort_keys=True),
                    **metrics(examples, values),
                }
            )
            for row, value in zip(examples, values, strict=True):
                predictions.append(
                    {
                        **meta,
                        "participant": row["participant"],
                        "origin_date": row["origin_date"],
                        "target_date": row["target_date"],
                        "target_first_available_assumed": row["target_first_available_assumed"],
                        "actual_weight_kg": row["target_weight_kg"],
                        "latest_weight_kg": row["latest_weight_kg"],
                        "predicted_weight_kg": float(value),
                        "absolute_error_kg": abs(float(row["target_weight_kg"]) - float(value)),
                    }
                )
                if part == "evaluation":
                    pooled[
                        (entry["horizon_days"], entry["lag_days"], entry["group"], entry["family"])
                    ].append((row, float(value)))
    summary, participant_scores = [], []
    for (horizon, lag, group, family), pairs in pooled.items():
        examples = [row for row, _ in pairs]
        if len({key(row) for row in examples}) != len(examples):
            raise ValueError("Repeated origins in pooled evaluation.")
        values = [value for _, value in pairs]
        meta = {"horizon_days": horizon, "lag_days": lag, "group": group, "family": family}
        summary.append({**meta, **metrics(examples, values)})
        by_person = defaultdict(list)
        for row, value in pairs:
            by_person[row["participant"]].append(abs(float(row["target_weight_kg"]) - value))
        for participant, errors in sorted(by_person.items()):
            participant_scores.append(
                {**meta, "participant": participant, "n": len(errors), "mae_kg": mean(errors)}
            )
    lookup = {
        (row["horizon_days"], row["lag_days"], row["group"], row["family"]): row for row in summary
    }
    paired = []
    for horizon in (7, 14):
        baseline = lookup[(horizon, 0, "W", "Persistence")]
        for lag in (1, 2):
            for control, augmented in (("W", "WA"), ("WPL", "WPLA")):
                for family in grids:
                    old, new = (
                        lookup[(horizon, 0, control, family)],
                        lookup[(horizon, lag, augmented, family)],
                    )
                    gaps = []
                    for fold in rolling.FOLDS:
                        a = next(
                            row
                            for row in scores
                            if row["partition"] == "evaluation"
                            and row["fold"] == fold["fold"]
                            and row["horizon_days"] == horizon
                            and row["lag_days"] == 0
                            and row["group"] == control
                            and row["family"] == family
                        )
                        b = next(
                            row
                            for row in scores
                            if row["partition"] == "evaluation"
                            and row["fold"] == fold["fold"]
                            and row["horizon_days"] == horizon
                            and row["lag_days"] == lag
                            and row["group"] == augmented
                            and row["family"] == family
                        )
                        gaps.append(b["mae_kg"] - a["mae_kg"])
                    paired.append(
                        {
                            "horizon_days": horizon,
                            "lag_days": lag,
                            "family": family,
                            "control_group": control,
                            "activity_group": augmented,
                            "control_mae_kg": old["mae_kg"],
                            "activity_mae_kg": new["mae_kg"],
                            "activity_minus_control_mae_kg": new["mae_kg"] - old["mae_kg"],
                            "activity_minus_control_macro_mae_kg": new["macro_participant_mae_kg"]
                            - old["macro_participant_mae_kg"],
                            "activity_minus_persistence_mae_kg": new["mae_kg"] - baseline["mae_kg"],
                            "activity_minus_persistence_macro_mae_kg": new[
                                "macro_participant_mae_kg"
                            ]
                            - baseline["macro_participant_mae_kg"],
                            "activity_better_folds": sum(gap < 0 for gap in gaps),
                            "folds": len(gaps),
                        }
                    )
    for filename, rows in (
        ("validation_trials.csv", trials),
        ("split_counts.csv", split_counts),
        ("metrics.csv", scores),
        ("predictions.csv", predictions),
        ("pooled_evaluation_metrics.csv", summary),
        ("participant_errors.csv", participant_scores),
        ("paired_activity_comparison.csv", paired),
    ):
        base.write_csv(out / filename, rows)
    metadata = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "scikit-learn", "scipy", "joblib")},
        "input_sha256": sources,
        "script_sha256": digest(Path(__file__)),
        "helper_sha256": {
            Path(module.__file__).name: digest(Path(module.__file__)) for module in (base, rolling)
        },
        "protocol_sha256": digest(out / "protocol.json"),
        "selection_sha256": digest(out / "selection_before_evaluation.json"),
        "warning": protocol["scope"],
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nPAIRED ACTIVITY COMPARISON: negative differences favor activity.")
    print(
        f"{'Days':>4} {'Lag':>3} {'Family':<13} {'Pair':<9} {'Control':>8} {'Activity':>8} {'Gap':>8} {'Vs base':>8} {'Folds':>5}"
    )
    for row in paired:
        pair = row["control_group"] + "->" + row["activity_group"]
        wins = str(row["activity_better_folds"]) + "/" + str(row["folds"])
        print(
            f"{row['horizon_days']:>4} {row['lag_days']:>3} {row['family']:<13} {pair:<9} {row['control_mae_kg']:>8.4f} {row['activity_mae_kg']:>8.4f} {row['activity_minus_control_mae_kg']:>8.4f} {row['activity_minus_persistence_mae_kg']:>8.4f} {wins:>5}"
        )
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
