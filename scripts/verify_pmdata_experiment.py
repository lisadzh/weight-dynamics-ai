"""Independently verify saved forecasts and metrics without scikit-learn."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    """Recompute saved metrics independently using only the Python standard library."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/experiment_v01")
    )
    args = parser.parse_args()
    groups = defaultdict(list)
    fields = ["dataset", "horizon_days", "partition", "group", "family"]
    for row in read(args.output / "predictions.csv"):
        groups[tuple(row[k] for k in fields)].append(row)
    checked = 0
    for score in read(args.output / "metrics.csv"):
        rows = groups[tuple(score[k] for k in fields)]
        assert len(rows) == int(score["n"])
        ids = [(r["participant"], r["origin_date"]) for r in rows]
        assert len(set(ids)) == len(ids)
        absolute, squared, by_user = ([], [], defaultdict(list))
        for r in rows:
            error = float(r["actual_weight_kg"]) - float(r["predicted_weight_kg"])
            assert abs(abs(error) - float(r["absolute_error_kg"])) < 1e-10
            if r["family"] == "Persistence":
                assert float(r["predicted_weight_kg"]) == float(r["latest_weight_kg"])
            absolute.append(abs(error))
            squared.append(error * error)
            by_user[r["participant"]].append(abs(error))
        mae = sum(absolute) / len(rows)
        rmse = math.sqrt(sum(squared) / len(rows))
        macro = sum(sum(v) / len(v) for v in by_user.values()) / len(by_user)
        truth = [float(r["actual_weight_kg"]) for r in rows]
        mean_truth = sum(truth) / len(truth)
        total_variance = sum((t - mean_truth) ** 2 for t in truth)
        if total_variance > 0:
            r2 = 1 - sum(squared) / total_variance
            assert abs(r2 - float(score["r2"])) < 1e-10
        assert abs(mae - float(score["mae_kg"])) < 1e-10
        assert abs(rmse - float(score["rmse_kg"])) < 1e-10
        assert abs(macro - float(score["macro_participant_mae_kg"])) < 1e-10
        checked += 1
    selections = json.loads((args.output / "selection_before_test.json").read_text())
    primary_val = [
        r
        for r in read(args.output / "metrics.csv")
        if r["dataset"] == "primary" and r["partition"] == "validation"
    ]
    for selected in selections:
        choices = [r for r in primary_val if int(r["horizon_days"]) == selected["horizon_days"]]
        winner = min(choices, key=lambda r: float(r["mae_kg"]))
        assert (winner["group"], winner["family"]) == (selected["group"], selected["family"])
    result = dict(
        status="PASS",
        metric_groups_recalculated=checked,
        predictions_checked=sum(map(len, groups.values())),
        methods=[
            "stdlib independent MAE/RMSE/R2/macro MAE",
            "unique saved forecast keys",
            "persistence formula",
            "winner agrees with validation minimum",
        ],
        limitation="Arithmetic and selection consistency checks do not prove source timestamps or deployment generalization.",
    )
    (args.output / "independent_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
