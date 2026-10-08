"""Temporal grouped participant holdout with matched known-user controls."""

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
import run_pmdata_rolling_experiment as rolling
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument(
        "--reference", type=Path, default=Path("reports/generated/pmdata/rolling_v02")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/participant_transfer_v04")
    )
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not empty; choose a new directory.")
    assert (
        json.loads((args.reference / "independent_verification.json").read_text())["status"]
        == "PASS"
    )
    original = json.loads((args.reference / "protocol.json").read_text())
    metadata = json.loads((args.reference / "run_metadata.json").read_text())
    if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest() != metadata["helper_sha256"]:
        parser.error("First-experiment helper changed since the warm reference run.")
    for field in ["ridge_grid", "forest_grid", "features", "seed"]:
        if original[field] != rolling.CONFIG[field]:
            parser.error(f"Reference protocol differs: {field}")
    for package, recorded in metadata["versions"].items():
        if version(package) != recorded:
            parser.error(f"Package version differs from warm reference: {package}")
    candidates = args.input / "forecast_candidates.csv"
    if hashlib.sha256(candidates.read_bytes()).hexdigest() != metadata["source_sha256"]:
        parser.error("Candidate table differs from the warm reference.")
    rows = base.read_rows(candidates)
    fold = original["folds"][2]
    pids = sorted({r["participant"] for r in rows})
    assignments = {pid: i % 5 + 1 for i, pid in enumerate(pids)}
    protocol = dict(
        version="0.4",
        scope="Development participant transfer with available personal history",
        time_fold=fold,
        outcome_availability_before="2020-02-01",
        groups=["W", "WPL"],
        target="delta",
        participant_assignment=assignments,
        grouping="Sorted candidate participant IDs, round-robin five groups, not gender-stratified",
        ridge_grid=original["ridge_grid"],
        forest_grid=original["forest_grid"],
        seed=42,
        selection="Validation MAE on other participants only; persistence wins ties",
        warning="Dataset already inspected. No new independent test or zero-history cold-start claim.",
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    reference_rows = [
        r
        for r in base.read_rows(args.reference / "predictions.csv")
        if r["fold"] == str(fold["fold"]) and r["partition"] == "evaluation"
    ]
    warm = defaultdict(dict)
    for r in reference_rows:
        key = (int(r["horizon_days"]), r["group"], r["family"], r["target"])
        identity = (r["participant"], r["origin_date"])
        assert identity not in warm[key]
        warm[key][identity] = r
    bundles, counts, membership, trials, selections = [], [], [], [], []
    for group_id in range(1, 6):
        held = {pid for pid, group in assignments.items() if group == group_id}
        for horizon in [7, 14]:
            parts = rolling.parts(rows, fold, horizon)
            train = [r for r in parts["train"] if r["participant"] not in held]
            val = [r for r in parts["validation"] if r["participant"] not in held]
            evaluation = [r for r in parts["evaluation"] if r["participant"] in held]
            assert train and val and evaluation
            for name, examples in [
                ("train", train),
                ("validation", val),
                ("evaluation", evaluation),
            ]:
                ids = {r["participant"] for r in examples}
                assert (ids <= held) if name == "evaluation" else not (ids & held)
                counts.append(
                    dict(
                        holdout_group=group_id,
                        horizon_days=horizon,
                        partition=name,
                        n=len(examples),
                        participants=len(ids),
                    )
                )
                for pid in sorted(ids):
                    membership.append(
                        dict(
                            holdout_group=group_id,
                            horizon_days=horizon,
                            partition=name,
                            participant=pid,
                        )
                    )
            truth = np.asarray([float(r["target_weight_kg"]) for r in train])
            last = np.asarray([float(r["latest_weight_kg"]) for r in train])
            entries = [dict(group="W", family="Persistence", target="none", parameters={})]
            for features in protocol["groups"]:
                x = base.matrix(train, features)
                for family, grid in [
                    ("Ridge", protocol["ridge_grid"]),
                    ("RandomForest", protocol["forest_grid"]),
                ]:
                    print(
                        f"Training holdout={group_id} horizon={horizon} features={features} family={family}",
                        flush=True,
                    )
                    options = []
                    for params in grid:
                        model = (
                            Ridge(**params)
                            if family == "Ridge"
                            else RandomForestRegressor(**params, random_state=42, n_jobs=1)
                        )
                        pipeline = base.pipeline(features, model).fit(x, truth - last)
                        assert int(
                            pipeline.named_steps["prepare"]
                            .named_transformers_["numeric"]
                            .named_steps["scale"]
                            .n_samples_seen_
                        ) == len(train)
                        entry = dict(
                            group=features,
                            family=family,
                            target="delta",
                            parameters=params,
                            pipeline=pipeline,
                        )
                        score = base.metrics(val, rolling.forecast(entry, val))
                        trials.append(
                            dict(
                                holdout_group=group_id,
                                horizon_days=horizon,
                                group=features,
                                family=family,
                                parameters=json.dumps(params, sort_keys=True),
                                **score,
                            )
                        )
                        options.append((score["mae_kg"], entry))
                    entries.append(min(options, key=lambda p: p[0])[1])
            for entry in entries:
                entry["validation_mae_kg"] = base.metrics(val, rolling.forecast(entry, val))[
                    "mae_kg"
                ]
            winner = min(entries, key=lambda e: e["validation_mae_kg"])
            selections.append(
                dict(
                    holdout_group=group_id,
                    horizon_days=horizon,
                    group=winner["group"],
                    family=winner["family"],
                    target=winner["target"],
                    parameters=winner["parameters"],
                    validation_mae_kg=winner["validation_mae_kg"],
                )
            )
            bundles.append((group_id, horizon, evaluation, entries, winner))
    (out / "selection_before_evaluation.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    predictions, pooled = [], defaultdict(list)
    for group_id, h, examples, entries, winner in bundles:
        variants = [
            (
                "cold",
                entry["group"],
                entry["family"],
                entry["target"],
                rolling.forecast(entry, examples),
            )
            for entry in entries
        ]
        variants.append(
            ("cold", "mixed", "ValidationPolicy", "mixed", rolling.forecast(winner, examples))
        )
        for features in protocol["groups"]:
            for family in ["Ridge", "RandomForest"]:
                mapping = warm[(h, features, family, "delta")]
                values = []
                for row in examples:
                    ref = mapping[(row["participant"], row["origin_date"])]
                    assert (
                        row["target_weight_kg"] == ref["actual_weight_kg"]
                        and row["target_date"] == ref["target_date"]
                    )
                    values.append(float(ref["predicted_weight_kg"]))
                variants.append(("warm", features, family, "delta", np.asarray(values)))
        for mode, features, family, target, values in variants:
            for row, value in zip(examples, values, strict=True):
                predictions.append(
                    dict(
                        holdout_group=group_id,
                        horizon_days=h,
                        mode=mode,
                        group=features,
                        family=family,
                        target=target,
                        participant=row["participant"],
                        origin_date=row["origin_date"],
                        target_date=row["target_date"],
                        target_first_available_assumed=row["target_first_available_assumed"],
                        actual_weight_kg=row["target_weight_kg"],
                        latest_weight_kg=row["latest_weight_kg"],
                        predicted_weight_kg=float(value),
                        absolute_error_kg=abs(float(row["target_weight_kg"]) - value),
                    )
                )
                pooled[(h, mode, features, family, target)].append((row, float(value)))
    scores = []
    for (h, mode, features, family, target), pairs in pooled.items():
        examples, values = zip(*pairs, strict=True)
        ids = [(r["participant"], r["origin_date"]) for r in examples]
        assert len(ids) == len(set(ids))
        scores.append(
            dict(
                horizon_days=h,
                mode=mode,
                group=features,
                family=family,
                target=target,
                **base.metrics(list(examples), np.asarray(values)),
            )
        )
    paired = []
    for h in [7, 14]:
        baseline = next(
            r for r in scores if r["horizon_days"] == h and r["family"] == "Persistence"
        )
        for features in protocol["groups"]:
            for family in ["Ridge", "RandomForest"]:
                pair = {
                    r["mode"]: r
                    for r in scores
                    if r["horizon_days"] == h and r["group"] == features and r["family"] == family
                }
                paired.append(
                    dict(
                        horizon_days=h,
                        group=features,
                        family=family,
                        cold_mae_kg=pair["cold"]["mae_kg"],
                        warm_mae_kg=pair["warm"]["mae_kg"],
                        persistence_mae_kg=baseline["mae_kg"],
                        cold_minus_warm_mae_kg=pair["cold"]["mae_kg"] - pair["warm"]["mae_kg"],
                        cold_minus_persistence_mae_kg=pair["cold"]["mae_kg"] - baseline["mae_kg"],
                        cold_minus_warm_macro_mae_kg=pair["cold"]["macro_participant_mae_kg"]
                        - pair["warm"]["macro_participant_mae_kg"],
                    )
                )
    for name, values in [
        ("split_counts.csv", counts),
        ("participant_membership.csv", membership),
        ("validation_trials.csv", trials),
        ("predictions.csv", predictions),
        ("metrics.csv", scores),
        ("paired_transfer_comparison.csv", paired),
    ]:
        base.write_csv(out / name, values)
    meta = dict(
        created_at_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        versions={p: version(p) for p in metadata["versions"]},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        rolling_helper_sha256=hashlib.sha256(Path(rolling.__file__).read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(candidates.read_bytes()).hexdigest(),
        reference_predictions_sha256=hashlib.sha256(
            (args.reference / "predictions.csv").read_bytes()
        ).hexdigest(),
    )
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nMATCHED PARTICIPANT TRANSFER: MAE in kg, lower is better.")
    print(
        f"{'Days':>4} {'Family':<13} {'Group':<5} {'Cold':>8} {'Warm':>8} {'Baseline':>9} {'Cold-warm':>10}"
    )
    for r in paired:
        print(
            f"{r['horizon_days']:>4} {r['family']:<13} {r['group']:<5} {r['cold_mae_kg']:>8.4f} {r['warm_mae_kg']:>8.4f} {r['persistence_mae_kg']:>9.4f} {r['cold_minus_warm_mae_kg']:>10.4f}"
        )
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
