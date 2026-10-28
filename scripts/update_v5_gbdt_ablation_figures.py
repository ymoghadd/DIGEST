#!/usr/bin/env python3
"""Merge the isolated baseline-driver ablation into the v5 ablation summary."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5/gbdt_ablations"
DRIVER = OUT / "baseline_driver_isolation"
NEW = "no_baseline_drivers"
LABELS = {
    "full_selected2d": "Selected 2D (full)",
    "no_ekf": "No EKF / personalization",
    "online_ridge": "Online ridge instead of EKF",
    "no_food_state": "No food × state interactions",
    "linear_food": "Linear food-response features only",
    "no_exposure_memory": "No exposure memory",
    "no_fodmap": "No FODMAP features",
    NEW: "No baseline drivers",
}
COLORS = {
    "full_selected2d": "#4c78a8", "no_ekf": "#f58518",
    "online_ridge": "#e45756", "no_food_state": "#72b7b2",
    "linear_food": "#54a24b", "no_exposure_memory": "#b279a2",
    "no_fodmap": "#9d755d", NEW: "#ff9da6",
}
PLOT_METRICS = (("top1_agreement", "Top-1 agreement (%)", True),
                ("top3_inclusion", "Top-3 inclusion (%)", True),
                ("top5_inclusion", "Top-5 shortlist inclusion (%)", True),
                ("top1_regret", "Top-1 regret", False),
                ("factual_mse", "Factual MSE", False))


def main() -> None:
    report_path = OUT / "report.json"
    report = json.loads(report_path.read_text())
    driver = json.loads((DRIVER / "report.json").read_text())
    report["aggregate"][NEW] = driver["aggregate"][NEW]
    report["paired_vs_full_selected2d"][NEW] = driver["paired_difference_no_baseline_minus_full"]
    report["by_scenario"][NEW] = {
        scenario: values[NEW] for scenario, values in driver["by_scenario"].items()}
    report["validation_mse"][NEW] = {
        "mean": driver["validation_mse"]["no_baseline_drivers_mean"], "n": 45}
    report["per_cohort"] = [r for r in report["per_cohort"] if r["model"] != NEW]
    report["per_cohort"].extend(
        r for r in driver["per_cohort"] if r["model"] == NEW)
    report["per_seed_cluster"] = [r for r in report["per_seed_cluster"]
                                  if r["model"] != NEW]
    for seed in sorted({int(r["seed"]) for r in driver["per_cohort"]}):
        rows = [r for r in driver["per_cohort"]
                if r["model"] == NEW and int(r["seed"]) == seed]
        report["per_seed_cluster"].append({
            "model": NEW, "seed": seed,
            **{metric: float(np.mean([r[metric] for r in rows]))
               for metric in rows[0] if metric in driver["aggregate"][NEW]},
        })
    report["additional_ablation"] = {
        "name": NEW,
        "description": "Removes the four static baseline drivers only; retains temporal symptom state, scalar context, exposure memory, food basis, and EKF patient filter.",
        "detailed_results": "baseline_driver_isolation/README.md",
        "validation_mse": driver["validation_mse"],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    with (OUT / "per_cohort_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cohort", "scenario", "seed", "model",
                                               "top1_agreement", "top1_regret",
                                               "top3_inclusion", "top3_overlap",
                                               "top5_inclusion", "factual_mse"])
        writer.writeheader(); writer.writerows(report["per_cohort"])
    with (OUT / "paired_seed_differences.csv").open("r", newline="") as f:
        existing = list(csv.DictReader(f))
    existing = [r for r in existing if r["variant"] != NEW]
    with (OUT / "paired_seed_differences.csv").open("w", newline="") as f:
        fields = ["variant", "metric", "mean_difference", "ci95_low", "ci95_high", "per_seed_differences"]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(existing)
        for metric, values in driver["paired_difference_no_baseline_minus_full"].items():
            writer.writerow({"variant": NEW, "metric": metric,
                             "mean_difference": values["estimate"],
                             "ci95_low": values["ci95"][0],
                             "ci95_high": values["ci95"][1],
                             "per_seed_differences": json.dumps(values["per_seed_differences"])})

    order = list(LABELS)
    fig, axs = plt.subplots(1, len(PLOT_METRICS), figsize=(22, 5.4))
    for ax, (metric, title, percent) in zip(axs, PLOT_METRICS):
        scale = 100 if percent else 1
        vals = np.array([report["aggregate"][m][metric]["estimate"] * scale for m in order])
        lo = np.array([(report["aggregate"][m][metric]["estimate"] -
                        report["aggregate"][m][metric]["ci95"][0]) * scale for m in order])
        hi = np.array([(report["aggregate"][m][metric]["ci95"][1] -
                        report["aggregate"][m][metric]["estimate"]) * scale for m in order])
        bars = ax.bar(range(len(order)), vals, color=[COLORS[m] for m in order],
                      yerr=np.array([lo, hi]), capsize=3)
        ax.set_title(title); ax.set_xticks(range(len(order)))
        ax.set_xticklabels([LABELS[m] for m in order], rotation=70, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.25)
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                    f"{value:.1f}" if percent else f"{value:.4f}",
                    ha="center", va="bottom", fontsize=7)
    fig.suptitle("Selected 2D v5 GBDT ablations (development seeds; includes baseline-driver isolation)")
    fig.tight_layout(); fig.savefig(OUT / "ablation_metrics.png", dpi=180)
    fig.savefig(OUT / "ablation_metrics.svg"); plt.close(fig)

    variants = order[1:]
    fig, axs = plt.subplots(1, len(PLOT_METRICS), figsize=(25, 6.5))
    for ax, (metric, title, percent) in zip(axs, PLOT_METRICS):
        scale = 100 if percent else 1
        for yi, model in enumerate(variants):
            item = report["paired_vs_full_selected2d"][model][metric]
            point = item["estimate"] * scale
            lo, hi = np.asarray(item["ci95"]) * scale
            ax.errorbar(point, yi, xerr=[[point-lo], [hi-point]], fmt="o",
                        color=COLORS[model], capsize=3)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_yticks(range(len(variants)))
        ax.set_yticklabels([LABELS[m] for m in variants], fontsize=8)
        ax.set_title(title + " Δ vs full", fontsize=10); ax.grid(axis="x", alpha=.25)
    fig.suptitle("Paired seed-cluster differences; 95% bootstrap intervals (ablation − full)")
    fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig(OUT / "paired_ablation_differences.png", dpi=180)
    fig.savefig(OUT / "paired_ablation_differences.svg"); plt.close(fig)

    lines = (OUT / "README.md").read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| No FODMAP features Δ |"):
            def fmt(metric: str, multiplier: float, digits: int) -> str:
                x = report["paired_vs_full_selected2d"][NEW][metric]
                return (f"{x['estimate']*multiplier:+.{digits}f} "
                        f"[{x['ci95'][0]*multiplier:+.{digits}f}, {x['ci95'][1]*multiplier:+.{digits}f}]")
            row = (f"| No baseline drivers Δ | {fmt('top1_agreement',100,2)} | "
                   f"{fmt('top3_inclusion',100,2)} | {fmt('top5_inclusion',100,2)} | "
                   f"{fmt('top1_regret',1,5)} | {fmt('factual_mse',1,6)} |")
            lines.insert(i + 1, row)
            break
    variant_heading = "- **No FODMAP:**"
    for i, line in enumerate(lines):
        if line.startswith(variant_heading):
            lines.insert(i + 1, "- **No baseline drivers:** removes only the four static predictors (GI abdominal pain, GI bloating, depressed mood, and stress); retains current symptom state, time context, exposure memory, food-response basis, and the EKF patient filter. Fitted and selected on factual training/validation data.")
            break
    lines.append("")
    lines.append("The isolated baseline-driver run, its protocol, and its per-scenario results are documented in [`baseline_driver_isolation/README.md`](baseline_driver_isolation/README.md). The updated overview charts above include this additional ablation.")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Updated overview figures and summaries in {OUT}")


if __name__ == "__main__":
    main()
