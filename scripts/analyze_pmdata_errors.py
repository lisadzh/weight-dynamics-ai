"""Paired participant error analysis; conditional cluster-bootstrap intervals."""

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return (row["participant"], row["origin_date"])


def error(row):
    value = abs(float(row["actual_weight_kg"]) - float(row["predicted_weight_kg"]))
    assert abs(value - float(row["absolute_error_kg"])) < 1e-10
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reports/generated/pmdata/rolling_v02"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/error_analysis_v03")
    )
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 1000:
        parser.error("Use at least 1000 bootstrap replicates.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output is not empty; use a new directory to preserve results.")
    input_path = args.input / "predictions.csv"
    verified = json.loads(
        (args.input / "independent_verification.json").read_text(encoding="utf-8")
    )
    if verified["status"] != "PASS":
        parser.error("Verify the rolling experiment before this analysis.")
    selections = json.loads(
        (args.input / "selection_before_evaluation.json").read_text(encoding="utf-8")
    )
    selected = {
        (str(s["fold"]), str(s["horizon_days"])): (s["group"], s["family"], s["target"])
        for s in selections
    }
    grouped = defaultdict(list)
    for row in read(input_path):
        if row["partition"] != "evaluation":
            continue
        variant = (row["group"], row["family"], row["target"])
        grouped[(int(row["horizon_days"]), *variant)].append(row)
        is_selected = selected[(row["fold"], row["horizon_days"])] == variant
        assert (row["selected_on_validation"] == "True") == is_selected
        if is_selected:
            grouped[(int(row["horizon_days"]), "mixed", "ValidationPolicy", "mixed")].append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        version="0.3",
        bootstrap_unit="participant, all observations together",
        replicates=args.replicates,
        seed=args.seed,
        paired=True,
        interval="95% percentile, conditional on saved predictions",
        metrics=["pooled MAE difference", "equal-participant macro MAE difference"],
        sign="negative favors model; positive favors Persistence",
        multiplicity="pointwise, unadjusted; no significance claims",
        scope="Already observed development sample, not new-user or independent test evaluation",
        limitations=[
            "15 convenience-sampled participants",
            "No model refitting in bootstrap",
            "Shared calendar dependence not modeled",
            "Training and selection uncertainty not included",
        ],
    )
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    summaries, participants, influence, draws = [], [], [], []
    for horizon in sorted({k[0] for k in grouped}):
        baseline = grouped[(horizon, "W", "Persistence", "none")]
        reference = {key(r): r for r in baseline}
        assert len(reference) == len(baseline)
        pids = sorted({r["participant"] for r in baseline})
        if len(pids) < 2:
            raise ValueError("At least two participants are required.")
        indices = rng.integers(0, len(pids), size=(args.replicates, len(pids)))
        for number, sampled in enumerate(indices, 1):
            draws.append(
                dict(
                    horizon_days=horizon,
                    replicate=number,
                    sampled_participants=";".join(pids[i] for i in sampled),
                )
            )
        for (h, group, family, target), examples in grouped.items():
            if h != horizon:
                continue
            records = {key(r): r for r in examples}
            assert len(records) == len(examples) and records.keys() == reference.keys()
            by_user = defaultdict(list)
            for identity, row in records.items():
                ref = reference[identity]
                assert all(
                    row[c] == ref[c]
                    for c in ["fold", "target_date", "actual_weight_kg", "latest_weight_kg"]
                )
                by_user[row["participant"]].append((error(row), error(ref)))
            counts, sums, baseline_sums, gaps = [], [], [], []
            for pid in pids:
                pairs = by_user[pid]
                count = len(pairs)
                model_sum = sum(p[0] for p in pairs)
                base_sum = sum(p[1] for p in pairs)
                gap = (model_sum - base_sum) / count
                counts.append(count)
                sums.append(model_sum)
                baseline_sums.append(base_sum)
                gaps.append(gap)
                participants.append(
                    dict(
                        horizon_days=h,
                        group=group,
                        family=family,
                        target=target,
                        participant=pid,
                        n=count,
                        model_mae_kg=model_sum / count,
                        persistence_mae_kg=base_sum / count,
                        difference_mae_kg=gap,
                    )
                )
            if family == "Persistence":
                continue
            counts, sums, baseline_sums, gaps = map(np.asarray, [counts, sums, baseline_sums, gaps])
            difference_sums = sums - baseline_sums
            pooled = float(difference_sums.sum() / counts.sum())
            macro = float(gaps.mean())
            boot_pooled = difference_sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
            boot_macro = gaps[indices].mean(axis=1)
            low, high = np.quantile(boot_pooled, [0.025, 0.975], method="linear")
            macro_low, macro_high = np.quantile(boot_macro, [0.025, 0.975], method="linear")
            omissions = []
            for i, pid in enumerate(pids):
                gap_without = float(
                    (difference_sums.sum() - difference_sums[i]) / (counts.sum() - counts[i])
                )
                omissions.append(gap_without)
                influence.append(
                    dict(
                        horizon_days=h,
                        group=group,
                        family=family,
                        target=target,
                        omitted_participant=pid,
                        pooled_difference_without_participant_kg=gap_without,
                        full_pooled_difference_kg=pooled,
                    )
                )
            summaries.append(
                dict(
                    horizon_days=h,
                    group=group,
                    family=family,
                    target=target,
                    n=int(counts.sum()),
                    participants=len(pids),
                    model_mae_kg=float(sums.sum() / counts.sum()),
                    persistence_mae_kg=float(baseline_sums.sum() / counts.sum()),
                    pooled_difference_kg=pooled,
                    pooled_interval_low_kg=float(low),
                    pooled_interval_high_kg=float(high),
                    macro_difference_kg=macro,
                    macro_interval_low_kg=float(macro_low),
                    macro_interval_high_kg=float(macro_high),
                    participants_better=int((gaps < -1e-12).sum()),
                    participants_tied=int((np.abs(gaps) <= 1e-12).sum()),
                    participants_worse=int((gaps > 1e-12).sum()),
                    omission_min_difference_kg=min(omissions),
                    omission_max_difference_kg=max(omissions),
                )
            )
    for name, values in [
        ("comparison_with_persistence.csv", summaries),
        ("participant_errors.csv", participants),
        ("participant_omission_sensitivity.csv", influence),
        ("bootstrap_draws.csv", draws),
    ]:
        write(args.output / name, values)
    metadata = dict(
        created_at_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        numpy=np.__version__,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_sha256={
            name: hashlib.sha256((args.input / name).read_bytes()).hexdigest()
            for name in [
                "predictions.csv",
                "selection_before_evaluation.json",
                "independent_verification.json",
            ]
        },
    )
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        "\nPAIRED DIFFERENCE VS PERSISTENCE: negative favors model. Conditional pointwise intervals."
    )
    print(
        f"{'Days':>4} {'Family':<16} {'Group':<5} {'Target':<9} {'Gap':>8} {'95% interval':>22} {'Better/tied/worse':>18}"
    )
    for r in summaries:
        interval = f"[{r['pooled_interval_low_kg']:.4f}, {r['pooled_interval_high_kg']:.4f}]"
        people = f"{r['participants_better']}/{r['participants_tied']}/{r['participants_worse']}"
        print(
            f"{r['horizon_days']:>4} {r['family']:<16} {r['group']:<5} {r['target']:<9} {r['pooled_difference_kg']:>8.4f} {interval:>22} {people:>18}"
        )
    print(f"Results saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
