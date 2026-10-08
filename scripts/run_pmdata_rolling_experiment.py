"""Paired absolute/delta target comparison on development temporal folds."""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import run_pmdata_experiment as base
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

FOLDS = [
    {
        "fold": 1,
        "validation_start": "2019-12-11",
        "evaluation_start": "2020-01-01",
        "evaluation_end": "2020-01-06",
    },
    {
        "fold": 2,
        "validation_start": "2019-12-16",
        "evaluation_start": "2020-01-06",
        "evaluation_end": "2020-01-11",
    },
    {
        "fold": 3,
        "validation_start": "2019-12-21",
        "evaluation_start": "2020-01-11",
        "evaluation_end": "2020-01-18",
    },
]
CONFIG = {
    "version": "0.2",
    "scope": "Development rolling comparison, not a new unseen test",
    "folds": FOLDS,
    "outcome_availability_before": "2020-02-01",
    "horizons_days": [7, 14],
    "groups": ["W", "WPL"],
    "targets": ["absolute", "delta"],
    "features": {g: base.GROUPS[g] for g in ["W", "WPL"]},
    "profile_categorical_feature": "gender_source_normalized",
    "ridge_grid": [{"alpha": a} for a in base.CONFIG["ridge_alphas"]],
    "forest_grid": base.CONFIG["random_forest_grid"],
    "seed": 42,
    "selection": "Validation weight-space MAE; persistence wins exact ties",
    "fit_policy": "Train only, no refit before evaluation",
    "summary": "Pool nonoverlapping origin intervals; windows/labels still dependent",
    "warning": "February outcomes excluded; January data already inspected in v0.1. No significance, causal or new-user claim.",
}


def parts(rows, fold, horizon):
    """Purge unknown training/validation labels and exclude February outcomes."""
    result = {p: [] for p in ["train", "validation", "evaluation"]}
    for row in rows:
        if int(row["horizon_days"]) != horizon:
            continue
        origin = row["origin_date"]
        label_end = max(row["target_date"], row["target_first_available_assumed"][:10])
        if origin < fold["validation_start"] and label_end < fold["validation_start"]:
            result["train"].append(row)
        elif (
            fold["validation_start"] <= origin < fold["evaluation_start"]
            and label_end < fold["evaluation_start"]
        ):
            result["validation"].append(row)
        elif (
            fold["evaluation_start"] <= origin < fold["evaluation_end"]
            and label_end < CONFIG["outcome_availability_before"]
        ):
            result["evaluation"].append(row)
    if not all(result.values()):
        raise ValueError(f"Empty partition: fold {fold['fold']}, horizon {horizon}")
    known = {r["participant"] for r in result["train"]}
    for part in ["validation", "evaluation"]:
        if {r["participant"] for r in result[part]} - known:
            raise ValueError("This protocol requires observed participants in every fold.")
    return result


def forecast(entry, rows):
    """Convert delta forecasts back into kg before all metric comparisons."""
    last = np.asarray([float(r["latest_weight_kg"]) for r in rows])
    if entry["family"] == "Persistence":
        return last
    values = entry["pipeline"].predict(base.matrix(rows, entry["group"]))
    return values + last if entry["target"] == "delta" else values


def identifier(entry):
    return {k: entry[k] for k in ["group", "family", "target"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--output", type=Path, default=Path("reports/generated/pmdata/rolling_v02"))
    args = parser.parse_args()
    if not (args.input / "forecast_candidates.csv").is_file():
        parser.error("Prepared forecast_candidates.csv not found.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not empty; use a new directory to preserve the previous run.")
    rows = base.read_rows(args.input / "forecast_candidates.csv")
    keys = [(r["participant"], r["origin_date"], r["horizon_days"]) for r in rows]
    assert len(keys) == len(set(keys))
    for r in rows:
        cutoff = datetime.fromisoformat(r["forecast_cutoff_assumed"])
        assert datetime.fromisoformat(r["latest_weight_information_time"]) <= cutoff
        if r["latest_wellness_information_time"]:
            assert datetime.fromisoformat(r["latest_wellness_information_time"]) <= cutoff
        assert (
            datetime.fromisoformat(r["target_date"]) - datetime.fromisoformat(r["origin_date"])
        ).days == int(r["horizon_days"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
    fitted, selections, trials, counts = {}, [], [], []
    for fold in FOLDS:
        for horizon in CONFIG["horizons_days"]:
            subsets = parts(rows, fold, horizon)
            for part, examples in subsets.items():
                counts.append(
                    dict(
                        fold=fold["fold"],
                        horizon_days=horizon,
                        partition=part,
                        n=len(examples),
                        participants=len({r["participant"] for r in examples}),
                    )
                )
            train, val = subsets["train"], subsets["validation"]
            truth = np.asarray([float(r["target_weight_kg"]) for r in train])
            last = np.asarray([float(r["latest_weight_kg"]) for r in train])
            entries = [dict(group="W", family="Persistence", target="none", parameters={})]
            for group in CONFIG["groups"]:
                x = base.matrix(train, group)
                for target in CONFIG["targets"]:
                    y = truth - last if target == "delta" else truth
                    for family, grid in [
                        ("Ridge", CONFIG["ridge_grid"]),
                        ("RandomForest", CONFIG["forest_grid"]),
                    ]:
                        print(
                            f"Training fold={fold['fold']} horizon={horizon} group={group} target={target} family={family}",
                            flush=True,
                        )
                        variants = []
                        for params in grid:
                            model = (
                                Ridge(**params)
                                if family == "Ridge"
                                else RandomForestRegressor(
                                    **params, random_state=CONFIG["seed"], n_jobs=1
                                )
                            )
                            pipeline = base.pipeline(group, model).fit(x, y)
                            scale = (
                                pipeline.named_steps["prepare"]
                                .named_transformers_["numeric"]
                                .named_steps["scale"]
                            )
                            assert int(scale.n_samples_seen_) == len(train)
                            entry = dict(
                                group=group,
                                family=family,
                                target=target,
                                parameters=params,
                                pipeline=pipeline,
                            )
                            scores = base.metrics(val, forecast(entry, val))
                            trials.append(
                                dict(
                                    fold=fold["fold"],
                                    horizon_days=horizon,
                                    **identifier(entry),
                                    parameters=json.dumps(params, sort_keys=True),
                                    **scores,
                                )
                            )
                            variants.append((scores["mae_kg"], entry))
                        entries.append(min(variants, key=lambda p: p[0])[1])
            for entry in entries:
                entry["validation_mae_kg"] = base.metrics(val, forecast(entry, val))["mae_kg"]
            winner = min(entries, key=lambda e: e["validation_mae_kg"])
            selections.append(
                dict(
                    fold=fold["fold"],
                    horizon_days=horizon,
                    **identifier(winner),
                    parameters=winner["parameters"],
                    validation_mae_kg=winner["validation_mae_kg"],
                )
            )
            fitted[(fold["fold"], horizon)] = (subsets, entries)
    # Every fold/horizon choice is fixed before evaluation metrics are computed.
    (out / "selection_before_evaluation.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    score_rows, prediction_rows = [], []
    pooled = defaultdict(list)
    pooled_keys = defaultdict(set)
    for (fold_id, horizon), (subsets, entries) in fitted.items():
        for entry in entries:
            selected = any(
                s["fold"] == fold_id
                and s["horizon_days"] == horizon
                and all(s[k] == entry[k] for k in ["group", "family", "target"])
                for s in selections
            )
            for part in ["validation", "evaluation"]:
                examples = subsets[part]
                predictions = forecast(entry, examples)
                meta = dict(
                    fold=fold_id,
                    horizon_days=horizon,
                    partition=part,
                    **identifier(entry),
                    selected_on_validation=selected,
                )
                score_rows.append(
                    dict(
                        **meta,
                        parameters=json.dumps(entry["parameters"], sort_keys=True),
                        **base.metrics(examples, predictions),
                    )
                )
                for r, value in zip(examples, predictions, strict=True):
                    prediction_rows.append(
                        dict(
                            **meta,
                            participant=r["participant"],
                            origin_date=r["origin_date"],
                            target_date=r["target_date"],
                            target_first_available_assumed=r["target_first_available_assumed"],
                            actual_weight_kg=r["target_weight_kg"],
                            latest_weight_kg=r["latest_weight_kg"],
                            predicted_weight_kg=float(value),
                            absolute_error_kg=abs(float(r["target_weight_kg"]) - value),
                        )
                    )
                    if part == "evaluation":
                        key = (horizon, entry["group"], entry["family"], entry["target"])
                        sample = (r["participant"], r["origin_date"])
                        assert sample not in pooled_keys[key]
                        pooled_keys[key].add(sample)
                        pooled[key].append((r, float(value)))
    summary = []
    for (h, group, family, target), pairs in pooled.items():
        examples, values = zip(*pairs, strict=True)
        summary.append(
            dict(
                horizon_days=h,
                group=group,
                family=family,
                target=target,
                **base.metrics(list(examples), np.asarray(values)),
            )
        )
    paired = []
    for h in CONFIG["horizons_days"]:
        for group in CONFIG["groups"]:
            for family in ["Ridge", "RandomForest"]:
                subset = {
                    r["target"]: r
                    for r in summary
                    if r["horizon_days"] == h and r["group"] == group and r["family"] == family
                }
                abs_score, delta_score = subset["absolute"], subset["delta"]
                fold_gaps = []
                for f in FOLDS:
                    scores = {
                        r["target"]: r["mae_kg"]
                        for r in score_rows
                        if r["fold"] == f["fold"]
                        and r["horizon_days"] == h
                        and r["partition"] == "evaluation"
                        and r["group"] == group
                        and r["family"] == family
                    }
                    fold_gaps.append(scores["delta"] - scores["absolute"])
                paired.append(
                    dict(
                        horizon_days=h,
                        group=group,
                        family=family,
                        absolute_mae_kg=abs_score["mae_kg"],
                        delta_mae_kg=delta_score["mae_kg"],
                        delta_minus_absolute_mae_kg=delta_score["mae_kg"] - abs_score["mae_kg"],
                        delta_minus_absolute_macro_mae_kg=delta_score["macro_participant_mae_kg"]
                        - abs_score["macro_participant_mae_kg"],
                        delta_better_folds=sum(gap < 0 for gap in fold_gaps),
                        folds=len(FOLDS),
                    )
                )
    for filename, values in [
        ("validation_trials.csv", trials),
        ("split_counts.csv", counts),
        ("metrics.csv", score_rows),
        ("predictions.csv", prediction_rows),
        ("pooled_evaluation_metrics.csv", summary),
        ("paired_target_comparison.csv", paired),
    ]:
        base.write_csv(out / filename, values)
    metadata = dict(
        created_at_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        versions={p: version(p) for p in ["numpy", "scikit-learn", "scipy", "joblib"]},
        source_sha256=hashlib.sha256(
            (args.input / "forecast_candidates.csv").read_bytes()
        ).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
        warning=CONFIG["warning"],
    )
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nPOOLED DEVELOPMENT EVALUATION: errors in kg; lower is better.")
    print(f"{'Days':>4} {'Family':<13} {'Group':<5} {'Target':<9} {'MAE':>8} {'Macro MAE':>10}")
    for r in summary:
        print(
            f"{r['horizon_days']:>4} {r['family']:<13} {r['group']:<5} {r['target']:<9} {r['mae_kg']:>8.4f} {r['macro_participant_mae_kg']:>10.4f}"
        )
    print("\nPAIRED TARGET COMPARISON: negative delta-minus-absolute favors delta.")
    print(json.dumps(paired, indent=2))
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
