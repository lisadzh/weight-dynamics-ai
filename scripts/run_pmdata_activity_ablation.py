"""Exploratory 7-day RandomForest ablation of activity means and coverage."""

import argparse
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import run_pmdata_activity_experiment as experiment
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

base = experiment.base
rolling = experiment.rolling
MEANS = experiment.ACTIVITY[::2]
COUNTS = experiment.ACTIVITY[1::2]
VARIANTS = [
    (control, block) for control in ("W", "WPL") for block in ("none", "means", "coverage", "both")
]


def group_name(control, block):
    return control + {"none": "", "means": "V", "coverage": "C", "both": "A"}[block]


def features(block):
    return {"none": [], "means": MEANS, "coverage": COUNTS, "both": MEANS + COUNTS}[block]


def pipeline(control, block, parameters):
    n = len(base.GROUPS[control])
    extra = len(features(block))
    numeric = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            ),
            ("scale", StandardScaler()),
        ]
    )
    branches = [("original", numeric, list(range(n)))]
    if extra:
        activity = Pipeline(
            [
                (
                    "impute",
                    SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        branches.append(("activity", activity, list(range(n, n + extra))))
    if "P" in control:
        branches.append(
            ("gender", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n + extra])
        )
    return Pipeline(
        [
            ("prepare", ColumnTransformer(branches)),
            ("model", RandomForestRegressor(**parameters, random_state=42, n_jobs=1)),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a new output path.")
    original_path = args.original / "forecast_candidates.csv"
    activity_path = args.input / "forecast_candidates_activity_lag1.csv"
    metadata_path = args.input / "metadata.json"
    preparation = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if preparation["candidates_sha256"] != experiment.digest(original_path) or preparation[
        "output_sha256"
    ][activity_path.name] != experiment.digest(activity_path):
        parser.error("Input hashes differ from feature preparation.")
    original, rows = base.read_rows(original_path), base.read_rows(activity_path)
    if (
        not original
        or len(rows) != len(original)
        or len({experiment.key(row) for row in original}) != len(original)
    ):
        parser.error("Empty, duplicated or unmatched candidates.")
    for old, new in zip(original, rows, strict=True):
        if any(new.get(field) != value for field, value in old.items()):
            parser.error("Original candidate fields or order changed.")
    original_features = {control: list(base.GROUPS[control]) for control in ("W", "WPL")}
    for control, block in VARIANTS:
        base.GROUPS[group_name(control, block)] = original_features[control] + features(block)
    grid = base.CONFIG["random_forest_grid"]
    protocol = {
        "scope": "Exploratory follow-up chosen after v07; not independent confirmation.",
        "horizon_days": 7,
        "lag_days": 1,
        "family": "RandomForest",
        "target": "delta",
        "folds": rolling.FOLDS,
        "outcome_availability_before": "2020-02-01",
        "variants": [
            {"control_group": control, "block": block, "group": group_name(control, block)}
            for control, block in VARIANTS
        ],
        "original_features": original_features,
        "activity_means": MEANS,
        "activity_counts": COUNTS,
        "grid": grid,
        "seed": 42,
        "preprocessing": "Separate original-feature and activity branches. Original numeric imputation indicators retained; activity branch has no automatic missing indicators in any variant.",
        "selection": "Pooled validation MAE within each variant; first grid entry wins exact ties; train-only fit, no refit.",
        "controls": "All eight variants freshly trained with one coherent preprocessing scheme; do not mix their scores with v07.",
        "limitations": "Mean imputation can still encode missingness indirectly. Coverage may encode device/export differences. Added dimensions affect forest feature sampling. No causal, significance or population claim.",
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    fitted, selections, trials, counts = [], [], [], []
    for fold in rolling.FOLDS:
        subsets = rolling.parts(rows, fold, 7)
        for part, examples in subsets.items():
            counts.append(
                {
                    "fold": fold["fold"],
                    "partition": part,
                    "n": len(examples),
                    "participants": len({row["participant"] for row in examples}),
                }
            )
        fitted.append(
            (
                {
                    "fold": fold["fold"],
                    "horizon_days": 7,
                    "lag_days": 0,
                    "group": "W",
                    "family": "Persistence",
                    "control_group": "W",
                    "block": "baseline",
                    "parameters": {},
                },
                subsets,
            )
        )
        train, val = subsets["train"], subsets["validation"]
        y = np.asarray(
            [float(row["target_weight_kg"]) - float(row["latest_weight_kg"]) for row in train]
        )
        for control, block in VARIANTS:
            group = group_name(control, block)
            x = base.matrix(train, group)
            print(f"Training fold={fold['fold']} horizon=7 group={group} block={block}", flush=True)
            choices = []
            for parameters in grid:
                pipe = pipeline(control, block, parameters).fit(x, y)
                original_branch = pipe.named_steps["prepare"].named_transformers_["original"]
                if int(original_branch.named_steps["scale"].n_samples_seen_) != len(train):
                    raise ValueError("Original preprocessing training count mismatch.")
                if block != "none":
                    activity_branch = pipe.named_steps["prepare"].named_transformers_["activity"]
                    if activity_branch.named_steps["impute"].add_indicator or int(
                        activity_branch.named_steps["scale"].n_samples_seen_
                    ) != len(train):
                        raise ValueError("Activity preprocessing violates ablation policy.")
                entry = {
                    "fold": fold["fold"],
                    "horizon_days": 7,
                    "lag_days": 1 if block != "none" else 0,
                    "group": group,
                    "family": "RandomForest",
                    "control_group": control,
                    "block": block,
                    "parameters": parameters,
                    "pipeline": pipe,
                }
                score = experiment.metrics(val, experiment.forecast(entry, val))["mae_kg"]
                trials.append(
                    {
                        "fold": fold["fold"],
                        "group": group,
                        "parameters": json.dumps(parameters, sort_keys=True),
                        "validation_mae_kg": score,
                    }
                )
                choices.append((score, entry))
            score, chosen = min(choices, key=lambda item: item[0])
            selections.append(
                {
                    "fold": fold["fold"],
                    "group": group,
                    "parameters": chosen["parameters"],
                    "validation_mae_kg": score,
                }
            )
            fitted.append((chosen, subsets))
    (out / "selection_before_evaluation.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    predictions, scores, pooled = [], [], defaultdict(list)
    for entry, subsets in fitted:
        for part in ("validation", "evaluation"):
            examples = subsets[part]
            values = experiment.forecast(entry, examples)
            meta = {
                **experiment.identity(entry),
                "control_group": entry["control_group"],
                "block": entry["block"],
                "partition": part,
            }
            scores.append(
                {
                    **meta,
                    "parameters": json.dumps(entry["parameters"], sort_keys=True),
                    **experiment.metrics(examples, values),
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
                        (entry["group"], entry["family"], entry["control_group"], entry["block"])
                    ].append((row, float(value)))
    summary = []
    for (group, family, control, block), pairs in pooled.items():
        examples = [row for row, _ in pairs]
        if len({experiment.key(row) for row in examples}) != len(examples):
            raise ValueError("Repeated pooled origins.")
        summary.append(
            {
                "group": group,
                "family": family,
                "control_group": control,
                "block": block,
                **experiment.metrics(examples, [value for _, value in pairs]),
            }
        )
    lookup = {(row["group"], row["family"]): row for row in summary}
    baseline = lookup[("W", "Persistence")]
    comparisons = []
    for control in ("W", "WPL"):
        pairs = [(block, "none") for block in ("means", "coverage", "both")] + [
            ("both", block) for block in ("means", "coverage")
        ]
        for augmented, reference in pairs:
            new_group, old_group = group_name(control, augmented), group_name(control, reference)
            new, old = lookup[(new_group, "RandomForest")], lookup[(old_group, "RandomForest")]
            gaps = []
            for fold in rolling.FOLDS:
                a = next(
                    row
                    for row in scores
                    if row["fold"] == fold["fold"]
                    and row["group"] == new_group
                    and row["family"] == "RandomForest"
                    and row["partition"] == "evaluation"
                )
                b = next(
                    row
                    for row in scores
                    if row["fold"] == fold["fold"]
                    and row["group"] == old_group
                    and row["family"] == "RandomForest"
                    and row["partition"] == "evaluation"
                )
                gaps.append(a["mae_kg"] - b["mae_kg"])
            comparisons.append(
                {
                    "control_group": control,
                    "new_block": augmented,
                    "reference_block": reference,
                    "new_group": new_group,
                    "reference_group": old_group,
                    "mae_difference_kg": new["mae_kg"] - old["mae_kg"],
                    "macro_difference_kg": new["macro_participant_mae_kg"]
                    - old["macro_participant_mae_kg"],
                    "new_minus_persistence_mae_kg": new["mae_kg"] - baseline["mae_kg"],
                    "better_folds": sum(gap < 0 for gap in gaps),
                    "folds": 3,
                }
            )
    for filename, content in (
        ("split_counts.csv", counts),
        ("validation_trials.csv", trials),
        ("metrics.csv", scores),
        ("predictions.csv", predictions),
        ("pooled_evaluation_metrics.csv", summary),
        ("ablation_comparisons.csv", comparisons),
    ):
        base.write_csv(out / filename, content)
    metadata = {
        "versions": {name: version(name) for name in ("numpy", "scikit-learn", "scipy", "joblib")},
        "input_sha256": {
            str(path): experiment.digest(path)
            for path in (original_path, activity_path, metadata_path)
        },
        "helper_sha256": {
            Path(module.__file__).name: experiment.digest(Path(module.__file__))
            for module in (base, rolling, experiment)
        },
        "script_sha256": experiment.digest(Path(__file__)),
        "protocol_sha256": experiment.digest(out / "protocol.json"),
        "selection_sha256": experiment.digest(out / "selection_before_evaluation.json"),
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n7-DAY EXPLORATORY ABLATION: MAE in kg, lower is better.")
    print(f"{'Family':<13} {'Group':<6} {'Block':<9} {'MAE':>8} {'Macro':>8}")
    for row in summary:
        print(
            f"{row['family']:<13} {row['group']:<6} {row['block']:<9} {row['mae_kg']:>8.4f} {row['macro_participant_mae_kg']:>8.4f}"
        )
    print("\nCONTRASTS: negative differences favor the new block.")
    print(json.dumps(comparisons, indent=2))
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
