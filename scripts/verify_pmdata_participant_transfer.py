"""Independent arithmetic, participant exclusion and reference pairing checks."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert abs(float(a) - float(b)) < 1e-10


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
    out = args.output
    protocol = json.loads((out / "protocol.json").read_text())
    assignment = protocol["participant_assignment"]
    time = protocol["time_fold"]
    membership = defaultdict(set)
    for row in read(out / "participant_membership.csv"):
        same = assignment[row["participant"]] == int(row["holdout_group"])
        assert same if row["partition"] == "evaluation" else not same
        membership[(row["holdout_group"], row["horizon_days"], row["partition"])].add(
            row["participant"]
        )
    candidates = read(args.input / "forecast_candidates.csv")
    for count in read(out / "split_counts.csv"):
        eligible = []
        for r in candidates:
            if r["horizon_days"] != count["horizon_days"]:
                continue
            is_held = assignment[r["participant"]] == int(count["holdout_group"])
            end = max(r["target_date"], r["target_first_available_assumed"][:10])
            if count["partition"] == "train":
                keep = (
                    not is_held
                    and r["origin_date"] < time["validation_start"]
                    and end < time["validation_start"]
                )
            elif count["partition"] == "validation":
                keep = (
                    not is_held
                    and time["validation_start"] <= r["origin_date"] < time["evaluation_start"]
                    and end < time["evaluation_start"]
                )
            else:
                keep = (
                    is_held
                    and time["evaluation_start"] <= r["origin_date"] < time["evaluation_end"]
                    and end < protocol["outcome_availability_before"]
                )
            if keep:
                eligible.append(r)
        assert len(eligible) == int(count["n"])
        ids = {r["participant"] for r in eligible}
        assert (
            ids == membership[(count["holdout_group"], count["horizon_days"], count["partition"])]
        )
        assert len(ids) == int(count["participants"])
    reference = {}
    for r in read(args.reference / "predictions.csv"):
        if r["fold"] == str(time["fold"]) and r["partition"] == "evaluation":
            reference[
                tuple(
                    r[k]
                    for k in [
                        "horizon_days",
                        "group",
                        "family",
                        "target",
                        "participant",
                        "origin_date",
                    ]
                )
            ] = r
    predictions = read(out / "predictions.csv")
    grouped, stored = defaultdict(list), {}
    for r in predictions:
        assert assignment[r["participant"]] == int(r["holdout_group"])
        assert time["evaluation_start"] <= r["origin_date"] < time["evaluation_end"]
        assert (
            max(r["target_date"], r["target_first_available_assumed"][:10])
            < protocol["outcome_availability_before"]
        )
        identity = tuple(
            r[k]
            for k in [
                "holdout_group",
                "horizon_days",
                "mode",
                "group",
                "family",
                "target",
                "participant",
                "origin_date",
            ]
        )
        assert identity not in stored
        stored[identity] = r
        if r["mode"] == "warm":
            ref = reference[
                tuple(
                    r[k]
                    for k in [
                        "horizon_days",
                        "group",
                        "family",
                        "target",
                        "participant",
                        "origin_date",
                    ]
                )
            ]
            for field in ["actual_weight_kg", "predicted_weight_kg", "latest_weight_kg"]:
                close(r[field], ref[field])
        grouped[tuple(r[k] for k in ["horizon_days", "mode", "group", "family", "target"])].append(
            r
        )
    baseline = {k[0]: v for k, v in grouped.items() if k[3] == "Persistence"}
    for identity, examples in grouped.items():
        keys = {
            (r["participant"], r["origin_date"], r["actual_weight_kg"], r["target_date"])
            for r in examples
        }
        assert len(keys) == len(examples)
        assert keys == {
            (r["participant"], r["origin_date"], r["actual_weight_kg"], r["target_date"])
            for r in baseline[identity[0]]
        }
    scores = read(out / "metrics.csv")
    for score in scores:
        examples = grouped[
            tuple(score[k] for k in ["horizon_days", "mode", "group", "family", "target"])
        ]
        absolute, squared, people = [], [], defaultdict(list)
        for r in examples:
            difference = float(r["actual_weight_kg"]) - float(r["predicted_weight_kg"])
            close(abs(difference), r["absolute_error_kg"])
            absolute.append(abs(difference))
            squared.append(difference * difference)
            people[r["participant"]].append(abs(difference))
            if r["family"] == "Persistence":
                close(r["predicted_weight_kg"], r["latest_weight_kg"])
        assert len(examples) == int(score["n"]) and len(people) == int(score["participants"])
        close(sum(absolute) / len(examples), score["mae_kg"])
        close(math.sqrt(sum(squared) / len(examples)), score["rmse_kg"])
        close(
            sum(sum(v) / len(v) for v in people.values()) / len(people),
            score["macro_participant_mae_kg"],
        )
    for selected in json.loads((out / "selection_before_evaluation.json").read_text()):
        validation = [
            r
            for r in candidates
            if int(r["horizon_days"]) == selected["horizon_days"]
            and assignment[r["participant"]] != selected["holdout_group"]
            and time["validation_start"] <= r["origin_date"] < time["evaluation_start"]
            and max(r["target_date"], r["target_first_available_assumed"][:10])
            < time["evaluation_start"]
        ]
        baseline_mae = sum(
            abs(float(r["target_weight_kg"]) - float(r["latest_weight_kg"])) for r in validation
        ) / len(validation)
        trials = [
            r
            for r in read(out / "validation_trials.csv")
            if int(r["holdout_group"]) == selected["holdout_group"]
            and int(r["horizon_days"]) == selected["horizon_days"]
        ]
        close(
            selected["validation_mae_kg"],
            min([baseline_mae] + [float(r["mae_kg"]) for r in trials]),
        )
        if selected["family"] != "Persistence":
            matching = [
                r
                for r in trials
                if r["group"] == selected["group"]
                and r["family"] == selected["family"]
                and json.loads(r["parameters"]) == selected["parameters"]
            ]
            assert len(matching) == 1
            close(matching[0]["mae_kg"], selected["validation_mae_kg"])
        for r in predictions:
            if (
                int(r["holdout_group"]) == selected["holdout_group"]
                and int(r["horizon_days"]) == selected["horizon_days"]
                and r["family"] == "ValidationPolicy"
            ):
                ref = stored[
                    (
                        r["holdout_group"],
                        r["horizon_days"],
                        "cold",
                        selected["group"],
                        selected["family"],
                        selected["target"],
                        r["participant"],
                        r["origin_date"],
                    )
                ]
                close(r["predicted_weight_kg"], ref["predicted_weight_kg"])
    for pair in read(out / "paired_transfer_comparison.csv"):
        variants = {
            r["mode"]: r
            for r in scores
            if all(r[k] == pair[k] for k in ["horizon_days", "group", "family"])
        }
        base = next(
            r
            for r in scores
            if r["horizon_days"] == pair["horizon_days"] and r["family"] == "Persistence"
        )
        close(
            float(variants["cold"]["mae_kg"]) - float(variants["warm"]["mae_kg"]),
            pair["cold_minus_warm_mae_kg"],
        )
        close(
            float(variants["cold"]["mae_kg"]) - float(base["mae_kg"]),
            pair["cold_minus_persistence_mae_kg"],
        )
    result = dict(
        status="PASS",
        predictions_checked=len(predictions),
        metric_groups_checked=len(scores),
        checks=[
            "Held participants excluded from training/validation memberships",
            "Split counts from original candidates",
            "Temporal boundaries",
            "Identical evaluation rows",
            "Warm predictions equal saved controls",
            "Validation minimum consistency",
            "Cold selection applied as recorded",
            "Independent MAE/RMSE/macro arithmetic",
        ],
        limitation="Not independent new data; checks do not establish population generalization.",
    )
    (out / "independent_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
