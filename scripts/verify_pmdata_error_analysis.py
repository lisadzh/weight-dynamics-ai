"""Verify participant errors and bootstrap arithmetic without NumPy/sklearn."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def quantile(values, q):
    ordered = sorted(values)
    location = (len(ordered) - 1) * q
    lower, upper = math.floor(location), math.ceil(location)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (location - lower)


def close(a, b):
    assert abs(float(a) - float(b)) < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reports/generated/pmdata/rolling_v02"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/error_analysis_v03")
    )
    args = parser.parse_args()
    rows = [r for r in read(args.input / "predictions.csv") if r["partition"] == "evaluation"]
    baseline = {
        (r["horizon_days"], r["participant"], r["origin_date"]): r
        for r in rows
        if r["family"] == "Persistence"
    }
    source = defaultdict(list)
    for r in rows:
        ref = baseline[(r["horizon_days"], r["participant"], r["origin_date"])]
        pair = (
            abs(float(r["actual_weight_kg"]) - float(r["predicted_weight_kg"])),
            abs(float(ref["actual_weight_kg"]) - float(ref["predicted_weight_kg"])),
        )
        source[
            tuple(r[k] for k in ["horizon_days", "group", "family", "target", "participant"])
        ].append(pair)
        if r["selected_on_validation"] == "True":
            source[
                (r["horizon_days"], "mixed", "ValidationPolicy", "mixed", r["participant"])
            ].append(pair)
    personal = {}
    for r in read(args.output / "participant_errors.csv"):
        identity = tuple(r[k] for k in ["horizon_days", "group", "family", "target", "participant"])
        assert identity not in personal
        pairs = source[identity]
        assert len(pairs) == int(r["n"])
        model = sum(p[0] for p in pairs) / len(pairs)
        base = sum(p[1] for p in pairs) / len(pairs)
        close(model, r["model_mae_kg"])
        close(base, r["persistence_mae_kg"])
        close(model - base, r["difference_mae_kg"])
        personal[identity] = r
    protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    draws = defaultdict(list)
    for row in read(args.output / "bootstrap_draws.csv"):
        assert int(row["replicate"]) == len(draws[row["horizon_days"]]) + 1
        draws[row["horizon_days"]].append(row["sampled_participants"].split(";"))
    summaries = read(args.output / "comparison_with_persistence.csv")
    for summary in summaries:
        identity = tuple(summary[k] for k in ["horizon_days", "group", "family", "target"])
        people = {k[-1]: r for k, r in personal.items() if k[:-1] == identity}
        assert len(people) == int(summary["participants"])
        count = sum(int(r["n"]) for r in people.values())
        assert count == int(summary["n"])
        weighted = sum(int(r["n"]) * float(r["difference_mae_kg"]) for r in people.values()) / count
        macro = sum(float(r["difference_mae_kg"]) for r in people.values()) / len(people)
        close(weighted, summary["pooled_difference_kg"])
        close(macro, summary["macro_difference_kg"])
        boot_pooled, boot_macro = [], []
        for sampled in draws[identity[0]]:
            assert len(sampled) == len(people) and set(sampled) <= people.keys()
            n = sum(int(people[p]["n"]) for p in sampled)
            boot_pooled.append(
                sum(int(people[p]["n"]) * float(people[p]["difference_mae_kg"]) for p in sampled)
                / n
            )
            boot_macro.append(
                sum(float(people[p]["difference_mae_kg"]) for p in sampled) / len(sampled)
            )
        assert len(boot_pooled) == protocol["replicates"]
        for prefix, values in [("pooled", boot_pooled), ("macro", boot_macro)]:
            close(quantile(values, 0.025), summary[prefix + "_interval_low_kg"])
            close(quantile(values, 0.975), summary[prefix + "_interval_high_kg"])
        for label, condition in [
            ("better", lambda v: v < -1e-12),
            ("tied", lambda v: abs(v) <= 1e-12),
            ("worse", lambda v: v > 1e-12),
        ]:
            assert sum(condition(float(r["difference_mae_kg"])) for r in people.values()) == int(
                summary["participants_" + label]
            )
    for omission in read(args.output / "participant_omission_sensitivity.csv"):
        identity = tuple(omission[k] for k in ["horizon_days", "group", "family", "target"])
        retained = [
            r
            for k, r in personal.items()
            if k[:-1] == identity and k[-1] != omission["omitted_participant"]
        ]
        gap = sum(int(r["n"]) * float(r["difference_mae_kg"]) for r in retained) / sum(
            int(r["n"]) for r in retained
        )
        close(gap, omission["pooled_difference_without_participant_kg"])
    result = dict(
        status="PASS",
        participant_rows_checked=len(personal),
        comparisons_checked=len(summaries),
        replicates_per_horizon=protocol["replicates"],
        checks=[
            "Source forecast errors",
            "Participant pairing",
            "Pooled/macro differences",
            "Percentile intervals from saved whole-participant draws",
            "Better/tied/worse counts",
            "Omission sensitivity",
        ],
        limitation="Arithmetic verification does not validate population representativeness or bootstrap coverage.",
    )
    (args.output / "independent_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
