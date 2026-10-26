"""Export thesis tables and figures from verified activity research; no fitting."""

import argparse
import csv
import hashlib
import html
import json
import math
import platform
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

matplotlib.use("Agg")

SUFFIX = {"none": "", "means": "V", "coverage": "C", "both": "A"}
BLOCK_UK = {"none": "контроль", "means": "середні", "coverage": "заповненість", "both": "разом"}
VARIANTS = [("W", "Persistence")] + [
    (control + suffix, "RandomForest") for control in ("W", "WPL") for suffix in SUFFIX.values()
]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    require(math.isfinite(float(left)) and math.isfinite(float(right)), "Nonfinite plotted value")
    require(
        math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9),
        "Inconsistent source numbers",
    )


def unique(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    require(len(result) == len(rows), f"Duplicate table keys: {fields}")
    return result


def label(group, family):
    if family == "Persistence":
        return "Persistence"
    for control in ("WPL", "W"):
        for block, suffix in SUFFIX.items():
            if group == control + suffix:
                return f"{group}: {BLOCK_UK[block]}"
    raise ValueError(f"Unknown group: {group}")


def contrast_label(name):
    if name.endswith("_vs_Persistence"):
        return name.removesuffix("_vs_Persistence") + " − Persistence"
    for control in ("WPL", "W"):
        for new, old in (
            ("means", "none"),
            ("coverage", "none"),
            ("both", "none"),
            ("both", "means"),
            ("both", "coverage"),
        ):
            if name == f"{control}_{new}_vs_{old}":
                return f"{control}: {BLOCK_UK[new]} − {BLOCK_UK[old]}"
    raise ValueError(f"Unknown contrast: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path, default=Path("reports/generated/pmdata/activity_experiment_v07")
    )
    parser.add_argument(
        "--ablation", type=Path, default=Path("reports/generated/pmdata/activity_ablation_v08")
    )
    parser.add_argument(
        "--robustness", type=Path, default=Path("reports/generated/pmdata/activity_robustness_v09")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("reports/generated/pmdata/thesis_figures_v10")
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Choose a new output path.")
    source_hashes = {}

    def source(folder, name):
        path = folder / name
        source_hashes[str(path)] = digest(path)
        return path

    for folder in (args.experiment, args.ablation, args.robustness):
        verified = json.loads(
            source(folder, "independent_verification.json").read_text(encoding="utf-8-sig")
        )
        require(verified["status"] == "PASS", f"Unverified stage: {folder}")
        source(folder, "run_metadata.json")
    robustness_metadata = json.loads(
        (args.robustness / "run_metadata.json").read_text(encoding="utf-8-sig")
    )
    for name, expected in robustness_metadata["input_sha256"].items():
        require(
            digest(args.ablation / name) == expected,
            f"Ablation changed after robustness analysis: {name}",
        )
    for name, expected in robustness_metadata["output_sha256"].items():
        require(digest(args.robustness / name) == expected, f"Robustness output changed: {name}")
    activity = read(source(args.experiment, "paired_activity_comparison.csv"))
    first_summary = unique(
        read(source(args.experiment, "pooled_evaluation_metrics.csv")),
        ("horizon_days", "lag_days", "group", "family"),
    )
    primary = [row for row in activity if row["lag_days"] == "1"]
    require(len(primary) == 8, "Expected eight primary activity comparisons")
    primary_map = unique(primary, ("horizon_days", "family", "control_group"))
    for h in ("7", "14"):
        for family in ("Ridge", "RandomForest"):
            for control in ("W", "WPL"):
                row = primary_map[(h, family, control)]
                augmented = control + "A"
                require(row["activity_group"] == augmented, "Wrong activity group")
                old = first_summary[(h, "0", control, family)]
                new = first_summary[(h, "1", augmented, family)]
                baseline = first_summary[(h, "0", "W", "Persistence")]
                close(row["control_mae_kg"], old["mae_kg"])
                close(row["activity_mae_kg"], new["mae_kg"])
                close(
                    row["activity_minus_control_mae_kg"],
                    float(new["mae_kg"]) - float(old["mae_kg"]),
                )
                close(
                    row["activity_minus_persistence_mae_kg"],
                    float(new["mae_kg"]) - float(baseline["mae_kg"]),
                )
    ablation_rows = read(source(args.ablation, "pooled_evaluation_metrics.csv"))
    ablation = unique(ablation_rows, ("group", "family"))
    require(set(ablation) == set(VARIANTS), "Unexpected ablation variants")
    robustness_rows = read(source(args.robustness, "robustness_summary.csv"))
    robustness = unique(robustness_rows, ("contrast",))
    require(len(robustness) == 18, "Expected all 18 robustness contrasts")
    for row in robustness_rows:
        new = ablation[(row["new_group"], row["new_family"])]
        old = ablation[(row["reference_group"], row["reference_family"])]
        close(row["pooled_difference_kg"], float(new["mae_kg"]) - float(old["mae_kg"]))
        close(
            row["macro_difference_kg"],
            float(new["macro_participant_mae_kg"]) - float(old["macro_participant_mae_kg"]),
        )
        require(
            int(row["participants_better"])
            + int(row["participants_tied"])
            + int(row["participants_worse"])
            == int(row["participants"]),
            "Participant counts differ",
        )
        for prefix in ("pooled", "macro"):
            lo, hi = (
                float(row[f"{prefix}_percentile_low_kg"]),
                float(row[f"{prefix}_percentile_high_kg"]),
            )
            require(
                math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "Invalid percentile endpoints"
            )
    participant_rows = read(source(args.robustness, "participant_contrasts.csv"))
    people = sorted({row["participant"] for row in participant_rows})
    personal = unique(participant_rows, ("contrast", "participant"))
    require(len(personal) == len(robustness) * len(people), "Incomplete participant contrast table")
    for row in participant_rows:
        close(row["difference_mae_kg"], float(row["new_mae_kg"]) - float(row["reference_mae_kg"]))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    tables = out / "tables"
    tables.mkdir()
    ordered_ablation = [ablation[variant] for variant in VARIANTS]
    heat_rows = [
        personal[(group + "_vs_Persistence", pid)] for group, _ in VARIANTS[1:] for pid in people
    ]
    for name, rows in (
        ("01_activity_primary.csv", primary),
        ("02_ablation.csv", ordered_ablation),
        ("03_robustness.csv", robustness_rows),
        ("04_participant_vs_persistence.csv", heat_rows),
    ):
        write(tables / name, rows)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    captions, exports = [], []

    def save(fig, stem, title, note):
        for extension in ("png", "svg", "pdf"):
            path = out / f"{stem}.{extension}"
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
            exports.append(path.name)
        plt.close(fig)
        captions.append({"stem": stem, "title": title, "note": note})

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4), sharey=True, layout="constrained")
    common_max = (
        max(float(row[field]) for row in primary for field in ("control_mae_kg", "activity_mae_kg"))
        * 1.12
    )
    for ax, h in zip(axes, ("7", "14"), strict=True):
        labels = []
        for position, (family, control) in enumerate(
            (family, control) for family in ("Ridge", "RandomForest") for control in ("W", "WPL")
        ):
            row = primary_map[(h, family, control)]
            old, new = float(row["control_mae_kg"]), float(row["activity_mae_kg"])
            ax.plot([old, new], [position, position], color="#afbfbe", lw=2)
            ax.scatter(
                old,
                position,
                color="#64748b",
                marker="s",
                s=46,
                zorder=3,
                label="Без активності" if position == 0 else None,
            )
            ax.scatter(
                new,
                position,
                color="#087f8c",
                marker="o",
                s=46,
                zorder=3,
                label="З активністю" if position == 0 else None,
            )
            labels.append(f"{family}: {control} → {control}A")
        baseline = float(first_summary[(h, "0", "W", "Persistence")]["mae_kg"])
        ax.axvline(baseline, color="#b66a17", ls="--", lw=1.5, label="Persistence")
        ax.set_yticks(range(4), labels)
        ax.set_xlim(0, common_max)
        ax.set_xlabel("MAE, кг (менше — краще)")
        ax.set_title(f"Горизонт {h} днів")
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        fontsize=10,
        ncol=3,
    )
    save(
        fig,
        "01_activity_comparison",
        "Вплив додавання активності на MAE",
        "Джерело: v07, основний варіант затримки 1 день. Параметри обрано за валідацією. Лінія Persistence — окремий базовий прогноз. Це аналіз уже досліджених даних.",
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 6), sharey=True, layout="constrained")
    labels = [label(*variant) for variant in VARIANTS]
    colors = ["#b66a17"] + ["#64748b", "#087f8c", "#a8b8c4", "#176b58"] * 2
    ablation_max = (
        max(
            float(row[metric])
            for row in ordered_ablation
            for metric in ("mae_kg", "macro_participant_mae_kg")
        )
        * 1.22
    )
    for ax, metric, title in zip(
        axes,
        ("mae_kg", "macro_participant_mae_kg"),
        ("Однакова вага прогнозів", "Однакова вага учасників"),
        strict=True,
    ):
        values = [float(row[metric]) for row in ordered_ablation]
        bars = ax.barh(range(9), values, color=colors, height=0.65)
        ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4, fontsize=10)
        ax.axvline(values[0], color="#b66a17", ls="--", alpha=0.6)
        ax.set_yticks(range(9), labels)
        ax.set_xlim(0, ablation_max)
        ax.set_xlabel("MAE, кг (менше — краще)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    save(
        fig,
        "02_activity_ablation",
        "Розділення середніх активності та заповненості",
        "Джерело: v08. RandomForest, 7 днів, затримка 1 день; усі варіанти переобучено за спільною схемою підготовки. Числа не змішуються з v07. W — історія ваги; WPL — історія, профіль і показники самопочуття. Заповненість — кількість днів із даними; разом — середні та заповненість; Persistence — остання відома маса тіла.",
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(8.2, 9.3), sharey=True, sharex=True, layout="constrained"
    )
    ordered_contrasts = [row["contrast"] for row in robustness_rows]
    for ax, prefix, title in zip(
        axes,
        ("pooled", "macro"),
        ("Однакова вага прогнозів", "Однакова вага учасників"),
        strict=True,
    ):
        for position, name in enumerate(ordered_contrasts):
            row = robustness[(name,)]
            low, high = (
                float(row[f"{prefix}_percentile_low_kg"]),
                float(row[f"{prefix}_percentile_high_kg"]),
            )
            value = float(row[f"{prefix}_difference_kg"])
            color = "#087f8c" if not name.endswith("_vs_Persistence") else "#8754a3"
            ax.hlines(position, low, high, color=color, lw=2)
            ax.scatter(value, position, color=color, s=25, zorder=3)
        ax.axvline(0, color="#52616b", lw=1, ls="--")
        ax.axhline(9.5, color="#b5c0c8", lw=1)
        ax.set_yticks(range(18), [contrast_label(name) for name in ordered_contrasts], fontsize=10)
        ax.set_xlabel("Δ MAE, кг: перша умова − друга")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.18)
    axes[0].invert_yaxis()
    save(
        fig,
        "03_conditional_ranges",
        "Умовні перцентильні інтервали різниці помилок",
        "Джерело: v09; усі 18 порівнянь. Разом — середні та заповненість. Точки — оцінки різниці; відрізки — перцентилі 2,5–97,5 за 10 000 парних вибірок учасників. Від’ємне значення на користь першої умови. Інтервали описові, умовні, без корекції множинності; це не доказ статистичної значущості чи індивідуальні інтервали прогнозу ваги.",
    )
    matrix = [
        [float(personal[(group + "_vs_Persistence", pid)]["difference_mae_kg"]) for pid in people]
        for group, _ in VARIANTS[1:]
    ]
    bound = max(abs(value) for row in matrix for value in row) or 1e-6
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    image = ax.imshow(
        matrix, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), aspect="auto"
    )
    ax.set_yticks(range(8), [label(group, family) for group, family in VARIANTS[1:]], fontsize=9)
    ax.set_xticks(
        range(len(people)),
        [f"{pid}\n(n={personal[('W_vs_Persistence', pid)]['n']})" for pid in people],
        fontsize=9,
    )
    for i, values in enumerate(matrix):
        for j, value in enumerate(values):
            ax.text(
                j,
                i,
                f"{value:+.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(value) > 0.55 * bound else "#172b35",
            )
    ax.set_xlabel("Учасники (порядок за ідентифікатором; n — кількість прогнозів)")
    fig.colorbar(image, ax=ax, shrink=0.85, label="Δ MAE, кг: модель − Persistence")
    save(
        fig,
        "04_participant_errors",
        "Різниця MAE з Persistence для кожного учасника",
        "Джерело: v09, прогнози v08. Від’ємне значення означає меншу помилку моделі. Єдина симетрична шкала кольору центрована в нулі; усіх учасників показано в порядку ідентифікаторів. Це ретроспективна оцінка, не рекомендація обирати метод для конкретної людини за її оцінювальними помилками.",
    )
    captions_md = "# Підписи та межі інтерпретації\n\n"
    for item in captions:
        captions_md += f"## {item['stem']}: {item['title']}\n\n{item['note']}\n\n"
    captions_md += "Нумерація рисунків у дисертації визначається структурою розділу. Графіки не є новими експериментами. Поточний демонстраційний артефакт застосунку цим скриптом не змінюється.\n"
    (out / "captions_uk.md").write_text(captions_md, encoding="utf-8")
    blocks = []
    for item in captions:
        blocks.append(
            f"<section><h2>{html.escape(item['title'])}</h2><img src='{item['stem']}.png' alt='{html.escape(item['title'])}'><p>{html.escape(item['note'])}</p></section>"
        )
    report = (
        "<!doctype html><html lang='uk'><meta charset='utf-8'><title>Результати дослідження активності</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#20343a;background:#f5f8f7}h1{font-size:30px}section{background:white;padding:24px;margin:24px 0;border:1px solid #dbe5e1;border-radius:12px}img{max-width:100%;height:auto}p{line-height:1.6}@media print{body{background:white}section{border:0;break-before:page}h2{break-after:avoid}}</style><h1>Дослідження активності та прогнозування ваги</h1><p>Попередні результати на PMData. Графіки створено з перевірених таблиць; навчання моделей не виконувалося. Точні значення збережено в папці tables.</p>"
        + "".join(blocks)
        + "</html>"
    )
    (out / "index.html").write_text(report, encoding="utf-8")
    checks = {
        "status": "PASS",
        "primary_comparisons": len(primary),
        "ablation_variants": len(ablation),
        "robustness_contrasts": len(robustness),
        "participants": len(people),
        "participant_cells": len(heat_rows),
        "figures": 4,
        "image_exports": len(exports),
        "checks": [
            "Verified source stages and v08-v09 hash linkage",
            "Consistent activity/control/baseline differences",
            "Pooled and macro consistency across v08-v09",
            "All contrasts and participants retained",
            "Zero-centered participant color scale; no model fitting",
        ],
        "limitation": "Plot consistency checks do not establish scientific validity or significance.",
    }
    (out / "figure_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    outputs = [path for path in out.rglob("*") if path.is_file()]
    metadata = {
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "script_sha256": digest(Path(__file__)),
        "input_sha256": source_hashes,
        "output_sha256": {str(path.relative_to(out)): digest(path) for path in outputs},
        "note": "PNG 300 dpi; SVG keeps text; PDF embeds TrueType. Byte-identical PDF output across runs is not promised.",
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    print(f"Open report: {(out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
