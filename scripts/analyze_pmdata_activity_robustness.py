"""Describe participant-level robustness of saved v08 forecasts; no refitting."""

import argparse
import csv
import hashlib
import html
import json
import math
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path

SUFFIX = {"none": "", "means": "V", "coverage": "C", "both": "A"}
BASELINE = ("W", "Persistence")
VARIANTS = [BASELINE] + [
    (control + suffix, "RandomForest") for control in ("W", "WPL") for suffix in SUFFIX.values()
]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[min(low + 1, len(ordered) - 1)] * fraction


def contrasts():
    result = []
    for control in ("W", "WPL"):
        for new, reference in (
            ("means", "none"),
            ("coverage", "none"),
            ("both", "none"),
            ("both", "means"),
            ("both", "coverage"),
        ):
            result.append(
                (
                    f"{control}_{new}_vs_{reference}",
                    (control + SUFFIX[new], "RandomForest"),
                    (control + SUFFIX[reference], "RandomForest"),
                )
            )
    result.extend(
        (f"{group}_vs_Persistence", (group, family), BASELINE) for group, family in VARIANTS[1:]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_robustness_v09")
    )
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 1000:
        parser.error("Use at least 1000 bootstrap replicates.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new output path.")
    verified = json.loads(
        (args.input / "independent_verification.json").read_text(encoding="utf-8-sig")
    )
    if verified["status"] != "PASS":
        parser.error("Reverify the v08 experiment before this analysis.")
    source = read(args.input / "predictions.csv")
    if len(source) != int(verified["predictions_checked"]):
        parser.error("Prediction count differs from preceding verification.")
    grouped = defaultdict(dict)
    for row in source:
        if row["partition"] != "evaluation":
            continue
        variant = row["group"], row["family"]
        sample = row["participant"], row["origin_date"]
        if variant not in VARIANTS or sample in grouped[variant] or int(row["horizon_days"]) != 7:
            raise ValueError("Unexpected variant, duplicate origin or wrong horizon.")
        actual, predicted = float(row["actual_weight_kg"]), float(row["predicted_weight_kg"])
        if not math.isfinite(actual) or not math.isfinite(predicted):
            raise ValueError("Nonfinite target/forecast.")
        error = abs(actual - predicted)
        if not math.isclose(error, float(row["absolute_error_kg"]), abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError("Stored absolute error differs.")
        if max(row["target_date"], row["target_first_available_assumed"][:10]) >= "2020-02-01":
            raise ValueError("February outcome included.")
        grouped[variant][sample] = (row, error)
    if set(grouped) != set(VARIANTS):
        raise ValueError("Missing evaluation variants.")
    reference = grouped[BASELINE]
    for variant, records in grouped.items():
        if records.keys() != reference.keys():
            raise ValueError("Evaluation cohorts differ.")
        for sample, (row, _) in records.items():
            ref = reference[sample][0]
            if any(
                row[field] != ref[field]
                for field in (
                    "fold",
                    "target_date",
                    "target_first_available_assumed",
                    "actual_weight_kg",
                    "latest_weight_kg",
                )
            ):
                raise ValueError(f"Source fields differ for {variant}.")
    participants = sorted({participant for participant, _ in reference})
    if len(participants) < 3:
        raise ValueError("Need at least three participants for this diagnostic.")
    stats, error_rows = {}, []
    for variant, records in grouped.items():
        people = defaultdict(list)
        for (participant, _), (_, error) in records.items():
            people[participant].append(error)
        stats[variant] = {pid: (len(people[pid]), math.fsum(people[pid])) for pid in participants}
        for pid, (n, total) in stats[variant].items():
            error_rows.append(
                {
                    "group": variant[0],
                    "family": variant[1],
                    "participant": pid,
                    "n": n,
                    "sum_absolute_error_kg": total,
                    "mae_kg": total / n,
                }
            )
    rng = random.Random(args.seed)
    draws = [
        [participants[rng.randrange(len(participants))] for _ in participants]
        for _ in range(args.replicates)
    ]
    weights = [Counter(draw) for draw in draws]
    comparisons, personal, omissions = [], [], []
    for contrast, new, old in contrasts():
        n = {pid: stats[new][pid][0] for pid in participants}
        delta = {pid: stats[new][pid][1] - stats[old][pid][1] for pid in participants}
        gaps = {pid: delta[pid] / n[pid] for pid in participants}
        total_n = sum(n.values())
        pooled = math.fsum(delta.values()) / total_n
        macro = math.fsum(gaps.values()) / len(participants)
        boot_pool, boot_macro = [], []
        for weight in weights:
            boot_pool.append(
                math.fsum(weight[pid] * delta[pid] for pid in weight)
                / sum(weight[pid] * n[pid] for pid in weight)
            )
            boot_macro.append(
                math.fsum(weight[pid] * gaps[pid] for pid in weight) / len(participants)
            )
        removed_pooled, removed_macro = [], []
        for pid in participants:
            personal.append(
                {
                    "contrast": contrast,
                    "participant": pid,
                    "n": n[pid],
                    "new_group": new[0],
                    "new_family": new[1],
                    "reference_group": old[0],
                    "reference_family": old[1],
                    "new_mae_kg": stats[new][pid][1] / n[pid],
                    "reference_mae_kg": stats[old][pid][1] / n[pid],
                    "difference_mae_kg": gaps[pid],
                }
            )
            without_pool = math.fsum(delta[person] for person in participants if person != pid) / (
                total_n - n[pid]
            )
            without_macro = math.fsum(gaps[person] for person in participants if person != pid) / (
                len(participants) - 1
            )
            removed_pooled.append(without_pool)
            removed_macro.append(without_macro)
            omissions.append(
                {
                    "contrast": contrast,
                    "omitted_participant": pid,
                    "pooled_difference_kg": without_pool,
                    "macro_difference_kg": without_macro,
                }
            )
        comparisons.append(
            {
                "contrast": contrast,
                "new_group": new[0],
                "new_family": new[1],
                "reference_group": old[0],
                "reference_family": old[1],
                "n": total_n,
                "participants": len(participants),
                "pooled_difference_kg": pooled,
                "pooled_percentile_low_kg": percentile(boot_pool, 0.025),
                "pooled_percentile_high_kg": percentile(boot_pool, 0.975),
                "macro_difference_kg": macro,
                "macro_percentile_low_kg": percentile(boot_macro, 0.025),
                "macro_percentile_high_kg": percentile(boot_macro, 0.975),
                "participants_better": sum(value < -1e-12 for value in gaps.values()),
                "participants_tied": sum(abs(value) <= 1e-12 for value in gaps.values()),
                "participants_worse": sum(value > 1e-12 for value in gaps.values()),
                "omission_pooled_min_kg": min(removed_pooled),
                "omission_pooled_max_kg": max(removed_pooled),
                "omission_macro_min_kg": min(removed_macro),
                "omission_macro_max_kg": max(removed_macro),
            }
        )
    protocol = {
        "scope": "Exploratory descriptive robustness of fixed v08 development forecasts; no training.",
        "horizon_days": 7,
        "activity_lag_days": 1,
        "replicates": args.replicates,
        "seed": args.seed,
        "participants": participants,
        "bootstrap": "Paired whole-participant sampling with replacement, equal participant sampling probabilities; all dates/folds for a person travel together.",
        "paired_draws": "Exactly the same saved participant draws for all 18 contrasts.",
        "pooled_statistic": "Sum of sampled participant error-sum differences divided by sum of sampled participant forecast counts.",
        "macro_statistic": "Mean of sampled participant MAE differences, counting multiplicities.",
        "range": "2.5 and 97.5 percentiles with linear interpolation; conditional pointwise ranges, no simultaneous coverage or multiplicity adjustment.",
        "omission": "Remove one person's evaluation errors only; do not refit or reselect models. This is not leave-one-participant-out training.",
        "limitations": [
            "Small convenience sample",
            "Models, hyperparameters and development choices fixed",
            "No training or selection uncertainty",
            "Shared calendar/cross-person dependence not modeled",
            "No individual prediction interval, significance, causal or population claim",
        ],
        "method_reference": "Harrell, Hmisc rm.boot documentation: https://search.r-project.org/CRAN/refmans/Hmisc/html/rm.boot.html (whole-subject resampling principle only; our procedure resamples fixed forecast errors, not regression fits).",
    }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "participant_errors.csv": error_rows,
        "participant_contrasts.csv": personal,
        "robustness_summary.csv": comparisons,
        "participant_omission.csv": omissions,
        "bootstrap_draws.csv": [
            {"replicate": number, "sampled_participants": ";".join(draw)}
            for number, draw in enumerate(draws, 1)
        ],
    }
    for filename, rows in tables.items():
        write(out / filename, rows)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    headings = (
        "Comparison",
        "MAE gap, kg",
        "Conditional percentile range",
        "Macro gap, kg",
        "Better/tied/worse",
    )
    body = []
    for row in comparisons:
        values = (
            row["contrast"],
            f"{row['pooled_difference_kg']:.4f}",
            f"[{row['pooled_percentile_low_kg']:.4f}, {row['pooled_percentile_high_kg']:.4f}]",
            f"{row['macro_difference_kg']:.4f}",
            f"{row['participants_better']}/{row['participants_tied']}/{row['participants_worse']}",
        )
        body.append(
            "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in values) + "</tr>"
        )
    report = "<!doctype html><html lang='en'><meta charset='utf-8'><title>Activity robustness</title><style>body{font:16px system-ui;color:#18302f;max-width:1150px;margin:40px auto;padding:0 20px;background:#f5f8f7}table{border-collapse:collapse;background:white;width:100%;font-size:14px}td,th{padding:10px;text-align:left;border-bottom:1px solid #dce5e2}th{background:#e2eeea}h1{font-size:30px}p{line-height:1.6}@media print{body{background:white;margin:0}thead{display:table-header-group}tr{break-inside:avoid}}</style>"
    report += "<h1>Activity forecast robustness</h1><p>7-day RandomForest development ablation. Negative differences favor the first condition. The intervals below are conditional descriptive percentile ranges for fixed predictions. They are not individual prediction intervals or proof of significance/generalization.</p>"
    report += (
        "<table><thead><tr>"
        + "".join(f"<th>{heading}</th>" for heading in headings)
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table>"
    )
    report += "<p>All comparisons are retained. Consult protocol.json and the CSV files for assumptions, macro ranges and omission sensitivity. Whole-person draws preserve each person's forecast history; shared calendar dependence and training/selection uncertainty remain outside this diagnostic.</p></html>"
    (out / "report.html").write_text(report, encoding="utf-8")
    metadata = {
        "python": platform.python_version(),
        "script_sha256": digest(Path(__file__)),
        "input_sha256": {
            name: digest(args.input / name)
            for name in (
                "predictions.csv",
                "independent_verification.json",
                "protocol.json",
                "selection_before_evaluation.json",
            )
        },
        "output_sha256": {
            name: digest(out / name) for name in (*tables, "protocol.json", "report.html")
        },
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("CONDITIONAL PARTICIPANT ROBUSTNESS: negative favors first condition.")
    print(f"{'Contrast':<28} {'Gap':>8} {'Percentile range':>23} {'Better/tied/worse':>18}")
    for row in comparisons:
        interval = (
            f"[{row['pooled_percentile_low_kg']:.4f}, {row['pooled_percentile_high_kg']:.4f}]"
        )
        people = (
            f"{row['participants_better']}/{row['participants_tied']}/{row['participants_worse']}"
        )
        print(
            f"{row['contrast']:<28} {row['pooled_difference_kg']:>8.4f} {interval:>23} {people:>18}"
        )
    print(f"Results saved: {out.resolve()}")


if __name__ == "__main__":
    main()
