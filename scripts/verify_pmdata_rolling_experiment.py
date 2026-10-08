"""Independently check saved rolling forecasts, pairing and temporal boundaries."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compute(rows):
    errors, users = [], defaultdict(list)
    for row in rows:
        error = float(row["actual_weight_kg"]) - float(row["predicted_weight_kg"])
        assert abs(abs(error) - float(row["absolute_error_kg"])) < 1e-10
        errors.append(error)
        users[row["participant"]].append(abs(error))
    truth = [float(row["actual_weight_kg"]) for row in rows]
    mean = sum(truth) / len(truth)
    variance = sum((v - mean) ** 2 for v in truth)
    return dict(
        n=len(rows),
        participants=len(users),
        mae_kg=sum(abs(e) for e in errors) / len(errors),
        rmse_kg=math.sqrt(sum(e * e for e in errors) / len(errors)),
        macro_participant_mae_kg=sum(sum(v) / len(v) for v in users.values()) / len(users),
        r2=1 - sum(e * e for e in errors) / variance if variance else None,
    )


def compare(score, examples):
    calculated = compute(examples)
    for key, value in calculated.items():
        if value is not None:
            assert abs(value - float(score[key])) < 1e-10, key


def prediction_identity(row):
    return (
        row["participant"],
        row["origin_date"],
        row["actual_weight_kg"],
        row["latest_weight_kg"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/generated/pmdata/rolling_v02"))
    args = parser.parse_args()
    out = args.output
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    folds = {str(f["fold"]): f for f in protocol["folds"]}
    predictions = read(out / "predictions.csv")
    fields = ["fold", "horizon_days", "partition", "group", "family", "target"]
    grouped, pooled = defaultdict(list), defaultdict(list)
    for row in predictions:
        fold = folds[row["fold"]]
        origin = row["origin_date"]
        label_end = max(row["target_date"], row["target_first_available_assumed"][:10])
        if row["partition"] == "validation":
            assert fold["validation_start"] <= origin < fold["evaluation_start"]
            assert label_end < fold["evaluation_start"]
        else:
            assert row["partition"] == "evaluation"
            assert fold["evaluation_start"] <= origin < fold["evaluation_end"]
            assert label_end < protocol["outcome_availability_before"]
            pooled[tuple(row[k] for k in ["horizon_days", "group", "family", "target"])].append(row)
        if row["family"] == "Persistence":
            assert float(row["predicted_weight_kg"]) == float(row["latest_weight_kg"])
        grouped[tuple(row[k] for k in fields)].append(row)
    for examples in list(grouped.values()) + list(pooled.values()):
        keys = [(r["participant"], r["origin_date"]) for r in examples]
        assert len(keys) == len(set(keys))
    metrics = read(out / "metrics.csv")
    for score in metrics:
        compare(score, grouped[tuple(score[k] for k in fields)])
    pooled_scores = read(out / "pooled_evaluation_metrics.csv")
    for score in pooled_scores:
        compare(
            score, pooled[tuple(score[k] for k in ["horizon_days", "group", "family", "target"])]
        )
    for key, absolute in grouped.items():
        if key[-1] != "absolute":
            continue
        delta = grouped[(*key[:-1], "delta")]
        assert {prediction_identity(r) for r in absolute} == {prediction_identity(r) for r in delta}
    for selected in json.loads(
        (out / "selection_before_evaluation.json").read_text(encoding="utf-8")
    ):
        choices = [
            r
            for r in metrics
            if int(r["fold"]) == selected["fold"]
            and int(r["horizon_days"]) == selected["horizon_days"]
            and r["partition"] == "validation"
        ]
        winner = min(choices, key=lambda r: float(r["mae_kg"]))
        assert all(winner[k] == selected[k] for k in ["group", "family", "target"])
    for pair in read(out / "paired_target_comparison.csv"):
        scores = {
            r["target"]: r
            for r in pooled_scores
            if all(r[k] == pair[k] for k in ["horizon_days", "group", "family"])
        }
        for metric in ["mae_kg", "macro_participant_mae_kg"]:
            gap = float(scores["delta"][metric]) - float(scores["absolute"][metric])
            key = (
                "delta_minus_absolute_mae_kg"
                if metric == "mae_kg"
                else "delta_minus_absolute_macro_mae_kg"
            )
            assert abs(gap - float(pair[key])) < 1e-10
        wins = 0
        for fold in folds:
            scores = {
                r["target"]: r
                for r in metrics
                if r["fold"] == fold
                and r["partition"] == "evaluation"
                and all(r[k] == pair[k] for k in ["horizon_days", "group", "family"])
            }
            wins += float(scores["delta"]["mae_kg"]) < float(scores["absolute"]["mae_kg"])
        assert wins == int(pair["delta_better_folds"])
    result = dict(
        status="PASS",
        predictions_checked=len(predictions),
        metric_groups_checked=len(metrics) + len(pooled_scores),
        paired_comparisons_checked=len(read(out / "paired_target_comparison.csv")),
        checks=[
            "Independent MAE/RMSE/R2/macro MAE",
            "Temporal evaluation/validation boundaries",
            "No February outcomes",
            "Nonduplicate pooled origins",
            "Absolute and delta use identical rows",
            "Validation selection consistency",
            "Paired differences and fold win counts",
        ],
        limitation="Checks verify saved arithmetic and boundaries, not causality, timestamp truth or statistical significance.",
    )
    (out / "independent_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
