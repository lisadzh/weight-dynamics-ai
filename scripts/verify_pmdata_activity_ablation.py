"""Verify saved exploratory activity ablation without importing ML code."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import verify_pmdata_activity_experiment as check

BLOCK_SUFFIX = {"none": "", "means": "V", "coverage": "C", "both": "A"}
VARIANTS = {("W", "Persistence"): ("W", "baseline")}
VARIANTS.update(
    {
        (control + suffix, "RandomForest"): (control, block)
        for control in ("W", "WPL")
        for block, suffix in BLOCK_SUFFIX.items()
    }
)


def group_key(row):
    return int(row["fold"]), row["group"], row["family"], row["partition"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("data/processed/pmdata/v01"))
    parser.add_argument("--input", type=Path, default=Path("data/processed/pmdata/activity_v06"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    args = parser.parse_args()
    out = args.output
    metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8-sig"))
    for path, value in metadata["input_sha256"].items():
        check.require(check.digest(Path(path)) == value, f"Input hash mismatch: {path}")
    for filename, field in (
        ("protocol.json", "protocol_sha256"),
        ("selection_before_evaluation.json", "selection_sha256"),
    ):
        check.require(check.digest(out / filename) == metadata[field], f"Hash mismatch: {filename}")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8-sig"))
    check.require(
        protocol["horizon_days"] == 7
        and protocol["lag_days"] == 1
        and protocol["family"] == "RandomForest",
        "Changed ablation scope",
    )
    check.require(
        protocol["seed"] == 42 and protocol["outcome_availability_before"] == "2020-02-01",
        "Changed seed or outcome boundary",
    )
    check.require(
        {
            int(row["fold"]): (
                row["validation_start"],
                row["evaluation_start"],
                row["evaluation_end"],
            )
            for row in protocol["folds"]
        }
        == check.FOLDS,
        "Changed temporal folds",
    )
    original = check.read(args.original / "forecast_candidates.csv")
    prepared = check.read(args.input / "forecast_candidates_activity_lag1.csv")
    check.require(len(original) == len(prepared), "Unmatched prepared cohort")
    for old, new in zip(original, prepared, strict=True):
        check.require(
            all(new.get(field) == value for field, value in old.items()),
            "Changed original fields or row order",
        )
    source = {check.sample_key(row): row for row in original}
    check.require(len(source) == len(original), "Duplicate original keys")
    expected = defaultdict(set)
    for fold, (val, start, end) in check.FOLDS.items():
        for row in original:
            if int(row["horizon_days"]) != 7:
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
                expected[(fold, part)].add(check.sample_key(row))
    split = check.read(out / "split_counts.csv")
    seen_split = set()
    for row in split:
        k = int(row["fold"]), row["partition"]
        check.require(k in expected and k not in seen_split, "Invalid split row")
        seen_split.add(k)
        check.require(int(row["n"]) == len(expected[k]), "Split row count mismatch")
        check.require(
            int(row["participants"]) == len({item[0] for item in expected[k]}),
            "Split participant count mismatch",
        )
    check.require(seen_split == set(expected), "Missing split rows")
    predictions = check.read(out / "predictions.csv")
    grouped, pooled = defaultdict(list), defaultdict(list)
    seen = set()
    for row in predictions:
        k, sk = group_key(row), check.sample_key(row)
        variant = row["group"], row["family"]
        check.require(
            variant in VARIANTS and k[0] in check.FOLDS and k[3] in ("validation", "evaluation"),
            "Unexpected prediction variant",
        )
        check.require(
            (k, sk) not in seen and sk in expected[(k[0], k[3])],
            "Duplicate or out-of-cohort forecast",
        )
        seen.add((k, sk))
        control, block = VARIANTS[variant]
        check.require(
            row["control_group"] == control and row["block"] == block, "Variant block mismatch"
        )
        check.require(
            int(row["horizon_days"]) == 7
            and int(row["lag_days"]) == (0 if block in ("none", "baseline") else 1),
            "Forecast horizon/lag mismatch",
        )
        original_row = source[sk]
        for saved, field in (
            ("actual_weight_kg", "target_weight_kg"),
            ("latest_weight_kg", "latest_weight_kg"),
        ):
            check.close(row[saved], original_row[field])
        for field in ("target_date", "target_first_available_assumed"):
            check.require(row[field] == original_row[field], "Source target mismatch")
        if row["family"] == "Persistence":
            check.close(row["predicted_weight_kg"], row["latest_weight_kg"])
        grouped[k].append(row)
        if row["partition"] == "evaluation":
            pooled[variant].append(row)
    expected_groups = {
        (fold, group, family, part)
        for fold in check.FOLDS
        for group, family in VARIANTS
        for part in ("validation", "evaluation")
    }
    check.require(set(grouped) == expected_groups, "Missing forecast groups")
    for k, rows in grouped.items():
        check.require(
            {check.sample_key(row) for row in rows} == expected[(k[0], k[3])],
            "Unmatched variant cohort",
        )
    scores = check.read(out / "metrics.csv")
    score_map = {group_key(row): row for row in scores}
    check.require(
        len(score_map) == len(scores) and set(score_map) == expected_groups, "Invalid metric groups"
    )
    for k, row in score_map.items():
        check.check_metrics(row, check.recalculate(grouped[k]))
    trials = check.read(out / "validation_trials.csv")
    selections = json.loads(
        (out / "selection_before_evaluation.json").read_text(encoding="utf-8-sig")
    )
    selected_keys = set()
    for row in selections:
        k = int(row["fold"]), row["group"]
        check.require(k not in selected_keys, "Duplicate parameter selection")
        selected_keys.add(k)
        variants = [trial for trial in trials if (int(trial["fold"]), trial["group"]) == k]
        check.require(
            [json.loads(trial["parameters"]) for trial in variants] == protocol["grid"],
            "Incomplete or reordered parameter trials",
        )
        best = min(variants, key=lambda trial: float(trial["validation_mae_kg"]))
        check.require(
            json.loads(best["parameters"]) == row["parameters"], "Wrong validation parameter choice"
        )
        check.close(best["validation_mae_kg"], row["validation_mae_kg"])
        check.close(
            row["validation_mae_kg"], score_map[k + ("RandomForest", "validation")]["mae_kg"]
        )
        for part in ("validation", "evaluation"):
            check.require(
                json.loads(score_map[k + ("RandomForest", part)]["parameters"])
                == row["parameters"],
                "Parameters changed between partitions",
            )
    check.require(
        selected_keys
        == {
            (fold, group)
            for fold in check.FOLDS
            for group, family in VARIANTS
            if family == "RandomForest"
        }
        and len(trials) == 72,
        "Missing choices or unexpected trial count",
    )
    summary = check.read(out / "pooled_evaluation_metrics.csv")
    summary_map = {(row["group"], row["family"]): row for row in summary}
    check.require(
        len(summary_map) == len(summary) and set(summary_map) == set(VARIANTS),
        "Invalid pooled groups",
    )
    for variant, rows in pooled.items():
        check.require(
            len({check.sample_key(row) for row in rows}) == len(rows), "Duplicate pooled origins"
        )
        check.check_metrics(summary_map[variant], check.recalculate(rows))
    comparisons = check.read(out / "ablation_comparisons.csv")
    expected_pairs = {
        (control, new, reference)
        for control in ("W", "WPL")
        for new, reference in (
            ("means", "none"),
            ("coverage", "none"),
            ("both", "none"),
            ("both", "means"),
            ("both", "coverage"),
        )
    }
    seen_pairs = set()
    baseline = summary_map[("W", "Persistence")]
    for row in comparisons:
        k = row["control_group"], row["new_block"], row["reference_block"]
        check.require(k in expected_pairs and k not in seen_pairs, "Invalid ablation contrast")
        seen_pairs.add(k)
        new_group = k[0] + BLOCK_SUFFIX[k[1]]
        old_group = k[0] + BLOCK_SUFFIX[k[2]]
        check.require(
            row["new_group"] == new_group and row["reference_group"] == old_group,
            "Wrong contrast groups",
        )
        new, old = (
            summary_map[(new_group, "RandomForest")],
            summary_map[(old_group, "RandomForest")],
        )
        check.close(row["mae_difference_kg"], float(new["mae_kg"]) - float(old["mae_kg"]))
        check.close(
            row["macro_difference_kg"],
            float(new["macro_participant_mae_kg"]) - float(old["macro_participant_mae_kg"]),
        )
        check.close(
            row["new_minus_persistence_mae_kg"], float(new["mae_kg"]) - float(baseline["mae_kg"])
        )
        wins = sum(
            float(score_map[(fold, new_group, "RandomForest", "evaluation")]["mae_kg"])
            < float(score_map[(fold, old_group, "RandomForest", "evaluation")]["mae_kg"])
            for fold in check.FOLDS
        )
        check.require(
            int(row["folds"]) == 3 and int(row["better_folds"]) == wins, "Wrong fold win count"
        )
    check.require(seen_pairs == expected_pairs, "Missing contrasts")
    report = {
        "status": "PASS",
        "predictions_checked": len(predictions),
        "metric_groups_checked": len(scores) + len(summary),
        "parameter_selections_checked": len(selections),
        "contrasts_checked": len(comparisons),
        "checks": [
            "Input/protocol/selection hashes",
            "Matched source cohorts and temporal boundaries",
            "Saved errors and persistence formula",
            "Independent MAE/RMSE/participant-macro MAE",
            "Validation minima and fixed parameters",
            "Ablation contrasts and fold win counts",
        ],
        "limitation": "No model refitting, causal attribution, timestamp validation or statistical-significance proof.",
    }
    (out / "independent_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
