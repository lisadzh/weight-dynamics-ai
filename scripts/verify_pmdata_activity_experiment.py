"""Independently verify saved activity comparisons using the standard library."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

FOLDS = {
    1: ("2019-12-11", "2020-01-01", "2020-01-06"),
    2: ("2019-12-16", "2020-01-06", "2020-01-11"),
    3: ("2019-12-21", "2020-01-11", "2020-01-18"),
}
VARIANTS = [(0, "W", "Persistence")] + [
    (lag, group, family)
    for lag, group in ((0, "W"), (0, "WPL"), (1, "WA"), (1, "WPLA"), (2, "WA"), (2, "WPLA"))
    for family in ("Ridge", "RandomForest")
]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    require(math.isfinite(float(left)) and math.isfinite(float(right)), "Nonfinite metric")
    require(
        math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9),
        f"Metric mismatch: {left} vs {right}",
    )


def sample_key(row):
    return row["participant"], row["origin_date"], int(row["horizon_days"])


def metric_key(row):
    return (
        int(row["fold"]),
        int(row["horizon_days"]),
        int(row["lag_days"]),
        row["group"],
        row["family"],
        row["partition"],
    )


def pool_key(row):
    return int(row["horizon_days"]), int(row["lag_days"]), row["group"], row["family"]


def recalculate(rows):
    require(bool(rows), "Empty metric group")
    people, errors = defaultdict(list), []
    for row in rows:
        actual, prediction = float(row["actual_weight_kg"]), float(row["predicted_weight_kg"])
        require(math.isfinite(actual) and math.isfinite(prediction), "Nonfinite forecast/target")
        error = abs(actual - prediction)
        close(error, row["absolute_error_kg"])
        people[row["participant"]].append(error)
        errors.append(error)
    return {
        "n": len(errors),
        "participants": len(people),
        "mae_kg": sum(errors) / len(errors),
        "rmse_kg": math.sqrt(sum(error**2 for error in errors) / len(errors)),
        "macro_participant_mae_kg": sum(sum(values) / len(values) for values in people.values())
        / len(people),
    }


def check_metrics(saved, calculated):
    for field in ("n", "participants"):
        require(int(saved[field]) == calculated[field], f"Count mismatch: {field}")
    for field in ("mae_kg", "rmse_kg", "macro_participant_mae_kg"):
        close(saved[field], calculated[field])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_experiment_v07")
    )
    args = parser.parse_args()
    out = args.output
    metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8-sig"))
    for path, expected in metadata["input_sha256"].items():
        require(digest(Path(path)) == expected, f"Input changed after run: {path}")
    require(digest(out / "protocol.json") == metadata["protocol_sha256"], "Protocol hash mismatch")
    require(
        digest(out / "selection_before_evaluation.json") == metadata["selection_sha256"],
        "Selection hash mismatch",
    )
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8-sig"))
    require(protocol["outcome_availability_before"] == "2020-02-01", "Changed outcome boundary")
    require(
        protocol["seed"] == 42 and protocol["horizons_days"] == [7, 14], "Changed seed or horizons"
    )
    require(
        {
            int(row["fold"]): (
                row["validation_start"],
                row["evaluation_start"],
                row["evaluation_end"],
            )
            for row in protocol["folds"]
        }
        == FOLDS,
        "Changed temporal folds",
    )
    original = read(args.original / "forecast_candidates.csv")
    original_map = {sample_key(row): row for row in original}
    require(len(original_map) == len(original) and bool(original), "Duplicate or empty candidates")
    for lag in (1, 2):
        prepared = read(args.input / f"forecast_candidates_activity_lag{lag}.csv")
        require(len(prepared) == len(original), "Prepared cohort count differs")
        for old, new in zip(original, prepared, strict=True):
            require(
                all(new.get(field) == value for field, value in old.items()),
                "Original fields/order changed",
            )
    expected = defaultdict(set)
    for fold, (val, start, end) in FOLDS.items():
        for row in original:
            h = int(row["horizon_days"])
            if h not in (7, 14):
                continue
            origin = row["origin_date"]
            label_end = max(row["target_date"], row["target_first_available_assumed"][:10])
            part = None
            if origin < val and label_end < val:
                part = "train"
            elif val <= origin < start and label_end < start:
                part = "validation"
            elif start <= origin < end and label_end < "2020-02-01":
                part = "evaluation"
            if part:
                expected[(fold, h, part)].add(sample_key(row))
    counts = read(out / "split_counts.csv")
    require(len(counts) == 18, "Unexpected split count rows")
    count_keys = set()
    for row in counts:
        k = int(row["fold"]), int(row["horizon_days"]), row["partition"]
        require(k not in count_keys, "Duplicate split count row")
        count_keys.add(k)
        require(int(row["n"]) == len(expected[k]), "Split count mismatch")
        require(
            int(row["participants"]) == len({item[0] for item in expected[k]}),
            "Participant count mismatch",
        )
    expected_metric_keys = {
        (fold, h, lag, group, family, part)
        for fold in FOLDS
        for h in (7, 14)
        for lag, group, family in VARIANTS
        for part in ("validation", "evaluation")
    }
    predictions = read(out / "predictions.csv")
    grouped, pooled = defaultdict(list), defaultdict(list)
    unique = set()
    for row in predictions:
        mk, sk = metric_key(row), sample_key(row)
        require((mk, sk) not in unique, "Duplicate saved prediction")
        unique.add((mk, sk))
        require(mk in expected_metric_keys, "Unexpected prediction variant")
        require(
            sk in expected[(mk[0], mk[1], mk[5])], "Prediction outside original temporal cohort"
        )
        source = original_map[sk]
        for field, source_field in (
            ("actual_weight_kg", "target_weight_kg"),
            ("latest_weight_kg", "latest_weight_kg"),
        ):
            close(row[field], source[source_field])
        for field in ("target_date", "target_first_available_assumed"):
            require(row[field] == source[field], f"Source label mismatch: {field}")
        if row["family"] == "Persistence":
            close(row["predicted_weight_kg"], source["latest_weight_kg"])
        grouped[mk].append(row)
        if row["partition"] == "evaluation":
            pooled[pool_key(row)].append(row)
    require(set(grouped) == expected_metric_keys, "Missing prediction variant")
    for k, rows in grouped.items():
        require(
            {sample_key(row) for row in rows} == expected[(k[0], k[1], k[5])],
            "Unmatched prediction cohort",
        )
    scores = read(out / "metrics.csv")
    score_map = {metric_key(row): row for row in scores}
    require(
        len(score_map) == len(scores) and set(score_map) == expected_metric_keys,
        "Invalid metric groups",
    )
    for k, row in score_map.items():
        check_metrics(row, recalculate(grouped[k]))
    selections = json.loads(
        (out / "selection_before_evaluation.json").read_text(encoding="utf-8-sig")
    )
    trials = read(out / "validation_trials.csv")
    selection_map = {}
    for row in selections:
        k = (
            int(row["fold"]),
            int(row["horizon_days"]),
            int(row["lag_days"]),
            row["group"],
            row["family"],
        )
        require(k not in selection_map, "Duplicate parameter selection")
        selection_map[k] = row
        variants = [
            trial
            for trial in trials
            if (
                int(trial["fold"]),
                int(trial["horizon_days"]),
                int(trial["lag_days"]),
                trial["group"],
                trial["family"],
            )
            == k
        ]
        grid = protocol["grids"][row["family"]]
        require(
            [json.loads(trial["parameters"]) for trial in variants] == grid,
            "Incomplete or reordered parameter trials",
        )
        best = min(variants, key=lambda trial: float(trial["validation_mae_kg"]))
        require(
            json.loads(best["parameters"]) == row["parameters"],
            "Selection differs from validation minimum",
        )
        close(best["validation_mae_kg"], row["validation_mae_kg"])
        close(row["validation_mae_kg"], score_map[k + ("validation",)]["mae_kg"])
        for part in ("validation", "evaluation"):
            require(
                json.loads(score_map[k + (part,)]["parameters"]) == row["parameters"],
                "Selected parameters changed between partitions",
            )
    expected_selections = {k[:5] for k in expected_metric_keys if k[4] != "Persistence"}
    require(
        set(selection_map) == expected_selections and len(trials) == 288,
        "Missing selections or unexpected trial count",
    )
    summary = read(out / "pooled_evaluation_metrics.csv")
    pooled_map = {pool_key(row): row for row in summary}
    require(
        len(pooled_map) == len(summary) and set(pooled_map) == set(pooled),
        "Invalid pooled metric groups",
    )
    for k, row in pooled_map.items():
        require(
            len({sample_key(item) for item in pooled[k]}) == len(pooled[k]),
            "Duplicate pooled origins",
        )
        check_metrics(row, recalculate(pooled[k]))
    people = read(out / "participant_errors.csv")
    expected_people = {}
    for k, rows in pooled.items():
        by_person = defaultdict(list)
        for row in rows:
            by_person[row["participant"]].append(
                abs(float(row["actual_weight_kg"]) - float(row["predicted_weight_kg"]))
            )
        for participant, errors in by_person.items():
            expected_people[k + (participant,)] = (len(errors), sum(errors) / len(errors))
    seen_people = set()
    for row in people:
        k = pool_key(row) + (row["participant"],)
        require(k in expected_people and k not in seen_people, "Invalid participant error row")
        seen_people.add(k)
        n, mae = expected_people[k]
        require(int(row["n"]) == n, "Participant error count mismatch")
        close(row["mae_kg"], mae)
    require(seen_people == set(expected_people), "Missing participant errors")
    paired = read(out / "paired_activity_comparison.csv")
    seen_pairs = set()
    expected_pairs = {
        (h, lag, control, family)
        for h in (7, 14)
        for lag in (1, 2)
        for control in ("W", "WPL")
        for family in ("Ridge", "RandomForest")
    }
    for row in paired:
        h, lag = int(row["horizon_days"]), int(row["lag_days"])
        control, augmented, family = row["control_group"], row["activity_group"], row["family"]
        pk = h, lag, control, family
        require(pk in expected_pairs and pk not in seen_pairs, "Invalid paired comparison")
        seen_pairs.add(pk)
        require(augmented == {"W": "WA", "WPL": "WPLA"}[control], "Wrong activity comparison")
        old, new = pooled_map[(h, 0, control, family)], pooled_map[(h, lag, augmented, family)]
        baseline = pooled_map[(h, 0, "W", "Persistence")]
        close(row["control_mae_kg"], old["mae_kg"])
        close(row["activity_mae_kg"], new["mae_kg"])
        for suffix, metric in (("mae_kg", "mae_kg"), ("macro_mae_kg", "macro_participant_mae_kg")):
            close(row[f"activity_minus_control_{suffix}"], float(new[metric]) - float(old[metric]))
            close(
                row[f"activity_minus_persistence_{suffix}"],
                float(new[metric]) - float(baseline[metric]),
            )
        wins = sum(
            float(score_map[(fold, h, lag, augmented, family, "evaluation")]["mae_kg"])
            < float(score_map[(fold, h, 0, control, family, "evaluation")]["mae_kg"])
            for fold in FOLDS
        )
        require(
            int(row["folds"]) == 3 and int(row["activity_better_folds"]) == wins,
            "Fold win count mismatch",
        )
    require(seen_pairs == expected_pairs, "Missing paired comparisons")
    report = {
        "status": "PASS",
        "predictions_checked": len(predictions),
        "metric_groups_checked": len(scores) + len(summary),
        "parameter_selections_checked": len(selections),
        "paired_comparisons_checked": len(paired),
        "checks": [
            "Input/protocol/selection hashes",
            "Original fields and matched temporal cohorts",
            "Label availability boundaries and no February outcomes",
            "Saved forecast uniqueness and persistence formula",
            "Independent MAE/RMSE/participant-macro MAE",
            "Validation-grid minima and fixed selected parameters",
            "Participant errors, paired differences and fold win counts",
        ],
        "limitation": "Checks do not prove source availability, fitted model correctness, statistical significance or population generalization.",
    }
    (out / "independent_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
