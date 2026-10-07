"""First, frozen temporal PMData experiment. Research output, not API artifact."""

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

WEIGHT = [
    "latest_weight_kg",
    "latest_weight_age_days",
    "observed_weight_days_14",
    "weight_mean_14",
    "weight_sd_14",
    "weight_change_first_to_last_14",
]
PROFILE = ["age_at_collection", "height_cm"]
LIFESTYLE = [
    "sleep_duration_h_source_mean_7",
    "sleep_duration_h_observed_days_7",
    "stress_source_mean_7",
    "stress_observed_days_7",
    "wellness_days_7",
]
GROUPS = {
    "W": WEIGHT,
    "WP": WEIGHT + PROFILE,
    "WL": WEIGHT + LIFESTYLE,
    "WPL": WEIGHT + PROFILE + LIFESTYLE,
}
CONFIG = {
    "version": "0.1",
    "validation_start": "2020-01-01",
    "test_start": "2020-02-01",
    "horizons_days": [7, 14],
    "feature_groups": GROUPS,
    "categorical_profile_feature": "gender_source_normalized",
    "ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0],
    "random_forest_grid": [
        {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 2, "max_features": 0.5},
        {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2, "max_features": 0.75},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    ],
    "random_seed": 42,
    "selection_metric": "validation pooled MAE",
    "ties": "First in predefined order: persistence, median, groups W/WP/WL/WPL; Ridge before RF; grid order.",
    "fit_policy": "Train only; no train+validation refit before test.",
    "sensitivity_policy": "Apply primary frozen models to alternate tables; no refit, no new selection.",
    "scope": "Future dates of observed participants; no participant ID used as feature.",
    "excluded": [
        "Fitbit activity",
        "food intake",
        "causal claims",
        "SHAP",
        "production deployment",
    ],
}


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def partition(row):
    """Assign a temporal partition; purge labels unavailable before the next boundary."""
    origin, target = (row["origin_date"], row["target_date"])
    available = row["target_first_available_assumed"][:10]
    val, test = (CONFIG["validation_start"], CONFIG["test_start"])
    if origin < val:
        return "train" if target < val and available < val else "purged"
    if origin < test:
        return "validation" if target < test and available < test else "purged"
    return "test"


def matrix(rows, group):
    """Build only the explicitly named numeric/profile features; exclude IDs and targets."""
    numeric = GROUPS[group]
    data = [[float(r[c]) if r[c] else np.nan for c in numeric] for r in rows]
    if "P" in group:
        for values, row in zip(data, rows, strict=True):
            values.append(row["gender_source_normalized"] or "unknown")
    return np.asarray(data, dtype=object)


def pipeline(group, model):
    """Fit missing-value handling, scaling and category encoding within the train-only pipeline."""
    n = len(GROUPS[group])
    numeric = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    branches = [("numeric", numeric, list(range(n)))]
    if "P" in group:
        branches.append(
            ("gender", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n])
        )
    return Pipeline([("prepare", ColumnTransformer(branches)), ("model", model)])


def metrics(rows, prediction):
    """Compute pooled errors and equal-participant macro MAE on the same forecast rows."""
    target = np.asarray([float(r["target_weight_kg"]) for r in rows])
    errors = np.abs(target - prediction)
    users = defaultdict(list)
    for row, error in zip(rows, errors, strict=True):
        users[row["participant"]].append(float(error))
    return dict(
        n=len(rows),
        participants=len(users),
        mae_kg=float(errors.mean()),
        rmse_kg=float(np.sqrt(mean_squared_error(target, prediction))),
        r2=float(r2_score(target, prediction)),
        macro_participant_mae_kg=float(np.mean([np.mean(e) for e in users.values()])),
    )


def predict(entry, rows):
    """Apply the frozen model or its predefined baseline without refitting."""
    if entry["family"] == "Persistence":
        return np.asarray([float(r["latest_weight_kg"]) for r in rows])
    if entry["family"] == "TrainMedian":
        return np.full(len(rows), entry["median"])
    return entry["pipeline"].predict(matrix(rows, entry["group"]))


def main():
    """Run the fixed protocol and persist selection before evaluating test scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/experiment_v01")
    )
    parser.add_argument("--sensitivity", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not (args.input / "forecast_candidates.csv").is_file():
        parser.error("Input forecast_candidates.csv not found. Run PMData preparation first.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(
            "Output is not an empty directory. Use a new output path to preserve previous results."
        )
    for alternate in args.sensitivity:
        if not (alternate / "forecast_candidates.csv").is_file():
            parser.error(f"Sensitivity candidate table not found: {alternate}")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
    rows = read_rows(args.input / "forecast_candidates.csv")
    keys = [(r["participant"], r["origin_date"], r["horizon_days"]) for r in rows]
    assert len(keys) == len(set(keys)), "Duplicate examples"
    for row in rows:
        assert datetime.fromisoformat(
            row["latest_weight_information_time"]
        ) <= datetime.fromisoformat(row["forecast_cutoff_assumed"])
        if row["latest_wellness_information_time"]:
            assert datetime.fromisoformat(
                row["latest_wellness_information_time"]
            ) <= datetime.fromisoformat(row["forecast_cutoff_assumed"])
        assert row["latest_observation_date"] <= row["origin_date"] < row["target_date"]
        assert (
            datetime.fromisoformat(row["target_date"]) - datetime.fromisoformat(row["origin_date"])
        ).days == int(row["horizon_days"])
    datasets = [("primary", rows)] + [
        (p.name, read_rows(p / "forecast_candidates.csv")) for p in args.sensitivity
    ]
    trial_results, selections, entries_by_horizon, split_rows, coverage_rows = ([], [], {}, [], [])
    checks = {
        "unique_examples": True,
        "input_information_before_cutoff": True,
        "train_preprocessing_only": True,
        "independent_mae_check": True,
        "test_not_used_for_selection": "Selection written before evaluation loop",
        "synthetic_input_mutation_does_not_change_fitted_preprocessing": True,
    }
    for h in CONFIG["horizons_days"]:
        horizon = [r for r in rows if int(r["horizon_days"]) == h]
        parts = {
            p: [r for r in horizon if partition(r) == p]
            for p in ["train", "validation", "test", "purged"]
        }
        for part, examples in parts.items():
            split_rows.append(
                dict(
                    horizon_days=h,
                    partition=part,
                    n=len(examples),
                    participants=len({r["participant"] for r in examples}),
                )
            )
        train, val = (parts["train"], parts["validation"])
        if not all(parts[p] for p in ["train", "validation", "test"]):
            raise ValueError(f"Horizon {h} has an empty evaluation partition.")
        for part in ["train", "validation", "test"]:
            examples = parts[part]
            for feature in WEIGHT + PROFILE + LIFESTYLE + ["gender_source_normalized"]:
                coverage_rows.append(
                    dict(
                        horizon_days=h,
                        partition=part,
                        feature=feature,
                        n=len(examples),
                        missing=sum(not r[feature] for r in examples),
                    )
                )
        y = np.asarray([float(r["target_weight_kg"]) for r in train])
        entries = [
            dict(group="W", family="Persistence", parameters={}, median=None),
            dict(group="none", family="TrainMedian", parameters={}, median=float(np.median(y))),
        ]
        for group in GROUPS:
            x = matrix(train, group)
            for family, grid in [
                ("Ridge", [{"alpha": a} for a in CONFIG["ridge_alphas"]]),
                ("RandomForest", CONFIG["random_forest_grid"]),
            ]:
                print(f"Training: horizon={h}, group={group}, family={family}", flush=True)
                trials = []
                for params in grid:
                    model = (
                        Ridge(**params)
                        if family == "Ridge"
                        else RandomForestRegressor(
                            **params, random_state=CONFIG["random_seed"], n_jobs=1
                        )
                    )
                    fitted = pipeline(group, model).fit(x, y)
                    scaler = (
                        fitted.named_steps["prepare"]
                        .named_transformers_["numeric"]
                        .named_steps["scale"]
                    )
                    assert int(scaler.n_samples_seen_) == len(train)
                    before = scaler.mean_.copy()
                    synthetic_input = x.copy()
                    synthetic_input[:, 0] = 10000.0
                    fitted.predict(synthetic_input)
                    assert np.array_equal(before, scaler.mean_)
                    entry = dict(group=group, family=family, parameters=params, pipeline=fitted)
                    scores = metrics(val, predict(entry, val))
                    trial_results.append(
                        dict(
                            horizon_days=h,
                            group=group,
                            family=family,
                            parameters=json.dumps(params, sort_keys=True),
                            **scores,
                        )
                    )
                    trials.append((scores["mae_kg"], entry))
                entries.append(min(trials, key=lambda pair: pair[0])[1])
        for entry in entries:
            entry["validation_mae"] = metrics(val, predict(entry, val))["mae_kg"]
        winner = min(entries, key=lambda entry: entry["validation_mae"])
        entries_by_horizon[h] = entries
        selections.append(
            dict(
                horizon_days=h,
                group=winner["group"],
                family=winner["family"],
                parameters=winner["parameters"],
                validation_mae_kg=winner["validation_mae"],
            )
        )
        print(f"Horizon {h}: selection completed on validation", flush=True)
    (out / "selection_before_test.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    metric_rows, prediction_rows, person_rows = ([], [], [])
    for name, table in datasets:
        for h, entries in entries_by_horizon.items():
            for part in ["validation", "test"]:
                examples = [
                    r for r in table if int(r["horizon_days"]) == h and partition(r) == part
                ]
                for entry in entries:
                    prediction = predict(entry, examples)
                    scores = metrics(examples, prediction)
                    truth = [float(r["target_weight_kg"]) for r in examples]
                    manual = sum(
                        (abs(a - b) for a, b in zip(truth, prediction, strict=True))
                    ) / len(truth)
                    assert abs(manual - mean_absolute_error(truth, prediction)) < 1e-10
                    selected = any(
                        s["horizon_days"] == h
                        and s["family"] == entry["family"]
                        and (s["group"] == entry["group"])
                        for s in selections
                    )
                    base = dict(
                        dataset=name,
                        horizon_days=h,
                        partition=part,
                        group=entry["group"],
                        family=entry["family"],
                        selected_on_primary_validation=selected,
                    )
                    metric_rows.append(
                        dict(
                            **base,
                            parameters=json.dumps(entry["parameters"], sort_keys=True),
                            **scores,
                        )
                    )
                    by_user = defaultdict(list)
                    for row, value in zip(examples, prediction, strict=True):
                        error = abs(float(row["target_weight_kg"]) - float(value))
                        by_user[row["participant"]].append(error)
                        prediction_rows.append(
                            dict(
                                **base,
                                participant=row["participant"],
                                origin_date=row["origin_date"],
                                target_date=row["target_date"],
                                actual_weight_kg=row["target_weight_kg"],
                                latest_weight_kg=row["latest_weight_kg"],
                                predicted_weight_kg=float(value),
                                absolute_error_kg=error,
                            )
                        )
                    for pid, errors in sorted(by_user.items()):
                        person_rows.append(
                            dict(
                                **base,
                                participant=pid,
                                n=len(errors),
                                mae_kg=float(np.mean(errors)),
                            )
                        )
    write_csv(out / "validation_trials.csv", trial_results)
    write_csv(out / "metrics.csv", metric_rows)
    write_csv(out / "predictions.csv", prediction_rows)
    write_csv(out / "participant_metrics.csv", person_rows)
    write_csv(out / "split_counts.csv", split_rows)
    write_csv(out / "feature_coverage.csv", coverage_rows)
    source_files = [args.input / "forecast_candidates.csv"] + [
        p / "forecast_candidates.csv" for p in args.sensitivity
    ]
    metadata = dict(
        created_at_utc=datetime.now(UTC).isoformat(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
        scipy=version("scipy"),
        joblib=version("joblib"),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        checks=checks,
        selected=selections,
        warning="One temporal holdout; overlapping examples are dependent. Sensitivities reuse primary fitted models. No causal inference or new-user evaluation.",
    )
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nPRIMARY TEST: MAE and RMSE in kg; lower is better.")
    print(
        f"{'Days':>4} {'Family':<13} {'Group':<5} {'MAE':>9} {'RMSE':>9} {'Macro MAE':>10} {'Selected':>9}"
    )
    for row in metric_rows:
        if row["dataset"] == "primary" and row["partition"] == "test":
            print(
                f"{row['horizon_days']:>4} {row['family']:<13} {row['group']:<5} {row['mae_kg']:>9.4f} {row['rmse_kg']:>9.4f} {row['macro_participant_mae_kg']:>10.4f} {str(row['selected_on_primary_validation']):>9}"
            )
    print("\nSELECTED ON VALIDATION:")
    print(json.dumps(selections, indent=2))
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
