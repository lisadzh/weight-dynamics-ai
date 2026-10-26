"""Replay saved whole-participant draws and independently verify v09 arithmetic."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

import verify_pmdata_activity_experiment as check

SUFFIX = {"none": "", "means": "V", "coverage": "C", "both": "A"}
BASELINE = ("W", "Persistence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/activity_robustness_v09")
    )
    args = parser.parse_args()
    out = args.output
    metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8-sig"))
    for name, value in metadata["input_sha256"].items():
        check.require(check.digest(args.input / name) == value, f"Input changed: {name}")
    for name, value in metadata["output_sha256"].items():
        check.require(check.digest(out / name) == value, f"Output changed: {name}")
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8-sig"))
    check.require(
        protocol["horizon_days"] == 7 and protocol["activity_lag_days"] == 1, "Wrong analysis scope"
    )
    source = defaultdict(dict)
    for row in check.read(args.input / "predictions.csv"):
        if row["partition"] != "evaluation":
            continue
        variant = row["group"], row["family"]
        key = row["participant"], row["origin_date"]
        check.require(
            key not in source[variant] and int(row["horizon_days"]) == 7,
            "Duplicate source forecast or wrong horizon",
        )
        check.require(
            max(row["target_date"], row["target_first_available_assumed"][:10]) < "2020-02-01",
            "February outcome included",
        )
        error = abs(float(row["actual_weight_kg"]) - float(row["predicted_weight_kg"]))
        check.close(error, row["absolute_error_kg"])
        source[variant][key] = (row, error)
    variants = {BASELINE} | {
        (control + suffix, "RandomForest") for control in ("W", "WPL") for suffix in SUFFIX.values()
    }
    check.require(set(source) == variants, "Wrong source variant set")
    baseline = source[BASELINE]
    people = sorted({key[0] for key in baseline})
    check.require(protocol["participants"] == people and len(people) >= 3, "Wrong participant set")
    statistics = {}
    for variant, records in source.items():
        check.require(records.keys() == baseline.keys(), "Unmatched source cohorts")
        errors = defaultdict(list)
        for key, (row, error) in records.items():
            ref = baseline[key][0]
            check.require(
                all(
                    row[field] == ref[field]
                    for field in (
                        "fold",
                        "target_date",
                        "target_first_available_assumed",
                        "actual_weight_kg",
                        "latest_weight_kg",
                    )
                ),
                "Source label mismatch",
            )
            errors[key[0]].append(error)
        statistics[variant] = {pid: (len(values), sum(values)) for pid, values in errors.items()}
    error_rows = check.read(out / "participant_errors.csv")
    error_seen = set()
    for row in error_rows:
        k = (row["group"], row["family"]), row["participant"]
        check.require(
            k not in error_seen and k[0] in variants and k[1] in people,
            "Invalid participant error row",
        )
        error_seen.add(k)
        n, total = statistics[k[0]][k[1]]
        check.require(int(row["n"]) == n, "Wrong participant count")
        check.close(row["sum_absolute_error_kg"], total)
        check.close(row["mae_kg"], total / n)
    check.require(
        error_seen == {(variant, pid) for variant in variants for pid in people},
        "Missing participant errors",
    )
    contrasts = {}
    for control in ("W", "WPL"):
        for new, old in (
            ("means", "none"),
            ("coverage", "none"),
            ("both", "none"),
            ("both", "means"),
            ("both", "coverage"),
        ):
            contrasts[f"{control}_{new}_vs_{old}"] = (
                (control + SUFFIX[new], "RandomForest"),
                (control + SUFFIX[old], "RandomForest"),
            )
    contrasts.update(
        {
            f"{group}_vs_Persistence": ((group, family), BASELINE)
            for group, family in variants
            if family != "Persistence"
        }
    )
    personal = check.read(out / "participant_contrasts.csv")
    personal_seen = set()
    for row in personal:
        k = row["contrast"], row["participant"]
        check.require(
            k not in personal_seen and k[0] in contrasts and k[1] in people,
            "Invalid personal contrast",
        )
        personal_seen.add(k)
        new, old = contrasts[k[0]]
        check.require(
            (row["new_group"], row["new_family"]) == new
            and (row["reference_group"], row["reference_family"]) == old,
            "Wrong personal comparison labels",
        )
        n, total = statistics[new][k[1]]
        old_n, old_total = statistics[old][k[1]]
        check.require(int(row["n"]) == n == old_n, "Unpaired person counts")
        check.close(row["new_mae_kg"], total / n)
        check.close(row["reference_mae_kg"], old_total / n)
        check.close(row["difference_mae_kg"], (total - old_total) / n)
    expected_personal = {(name, pid) for name in contrasts for pid in people}
    check.require(personal_seen == expected_personal, "Missing personal contrasts")
    draw_rows = check.read(out / "bootstrap_draws.csv")
    check.require(len(draw_rows) == int(protocol["replicates"]) >= 1000, "Wrong replicate count")
    draws = []
    for number, row in enumerate(draw_rows, 1):
        draw = row["sampled_participants"].split(";")
        check.require(
            int(row["replicate"]) == number
            and len(draw) == len(people)
            and set(draw) <= set(people),
            "Invalid participant draw",
        )
        draws.append(draw)
    summary_rows = check.read(out / "robustness_summary.csv")
    summary = {row["contrast"]: row for row in summary_rows}
    check.require(
        len(summary) == len(summary_rows) and set(summary) == set(contrasts),
        "Invalid comparison summary",
    )
    omission_rows = check.read(out / "participant_omission.csv")
    omissions = {(row["contrast"], row["omitted_participant"]): row for row in omission_rows}
    check.require(
        len(omissions) == len(omission_rows) and set(omissions) == expected_personal,
        "Invalid omission rows",
    )
    for name, (new, old) in contrasts.items():
        saved = summary[name]
        check.require(
            (saved["new_group"], saved["new_family"]) == new
            and (saved["reference_group"], saved["reference_family"]) == old,
            "Wrong comparison labels",
        )
        n = {pid: statistics[new][pid][0] for pid in people}
        differences = {pid: statistics[new][pid][1] - statistics[old][pid][1] for pid in people}
        gaps = {pid: differences[pid] / n[pid] for pid in people}
        check.require(
            int(saved["n"]) == sum(n.values()) and int(saved["participants"]) == len(people),
            "Wrong summary counts",
        )
        check.close(saved["pooled_difference_kg"], sum(differences.values()) / sum(n.values()))
        check.close(saved["macro_difference_kg"], sum(gaps.values()) / len(people))
        # Replay participant multiplicities directly, without the analyzer's Counter implementation.
        pool_samples = [
            sum(differences[pid] for pid in draw) / sum(n[pid] for pid in draw) for draw in draws
        ]
        macro_samples = [sum(gaps[pid] for pid in draw) / len(draw) for draw in draws]
        pool_quantiles = quantiles(pool_samples, n=40, method="inclusive")
        macro_quantiles = quantiles(macro_samples, n=40, method="inclusive")
        for field, value in (
            ("pooled_percentile_low_kg", pool_quantiles[0]),
            ("pooled_percentile_high_kg", pool_quantiles[-1]),
            ("macro_percentile_low_kg", macro_quantiles[0]),
            ("macro_percentile_high_kg", macro_quantiles[-1]),
        ):
            check.close(saved[field], value)
        for field, number in (
            ("participants_better", sum(value < -1e-12 for value in gaps.values())),
            ("participants_tied", sum(abs(value) <= 1e-12 for value in gaps.values())),
            ("participants_worse", sum(value > 1e-12 for value in gaps.values())),
        ):
            check.require(int(saved[field]) == number, "Wrong better/tied/worse count")
        pool_omissions, macro_omissions = [], []
        for pid in people:
            remaining = [person for person in people if person != pid]
            pool_gap = sum(differences[person] for person in remaining) / sum(
                n[person] for person in remaining
            )
            macro_gap = sum(gaps[person] for person in remaining) / len(remaining)
            pool_omissions.append(pool_gap)
            macro_omissions.append(macro_gap)
            check.close(omissions[(name, pid)]["pooled_difference_kg"], pool_gap)
            check.close(omissions[(name, pid)]["macro_difference_kg"], macro_gap)
        for field, value in (
            ("omission_pooled_min_kg", min(pool_omissions)),
            ("omission_pooled_max_kg", max(pool_omissions)),
            ("omission_macro_min_kg", min(macro_omissions)),
            ("omission_macro_max_kg", max(macro_omissions)),
        ):
            check.close(saved[field], value)
    report = {
        "status": "PASS",
        "participant_error_rows_checked": len(error_rows),
        "participant_contrasts_checked": len(personal),
        "comparisons_checked": len(summary),
        "saved_draws_replayed": len(draws),
        "omission_rows_checked": len(omission_rows),
        "checks": [
            "Source/output hashes",
            "Matched saved source forecasts and original errors",
            "Participant pairing and error totals",
            "Pooled and equal-participant differences",
            "Conditional percentile ranges from saved whole-person draws",
            "Better/tied/worse counts and omission sensitivity",
        ],
        "limitation": "Arithmetic verification does not establish bootstrap coverage, model superiority, causality or population representativeness.",
    }
    (out / "independent_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
