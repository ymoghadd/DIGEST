#!/usr/bin/env python3
"""Add paired seed-cluster metric differences and plot to saved pruned ablations."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5/gbdt_ablations/pruned_gbdt_component_ablations"
METRICS = ("top1_agreement", "top3_inclusion", "top5_inclusion", "top1_regret", "factual_mse")
LABELS = {
    "no_patient_personalization": "No patient personalization",
    "no_food_context": "No food × context",
    "linear_food_only": "Linear food terms only",
    "no_positive_part": "No positive-part terms",
    "no_squared_food_terms": "No squared food terms",
    "no_pairwise_food_terms": "No pairwise food terms",
    "no_fodmap_features": "No FODMAP features",
    "no_baseline_drivers": "No baseline drivers",
}
COLORS = {k:c for k,c in zip(LABELS, ("#f58518", "#72b7b2", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#ff9da6", "#79706e"))}

def main():
    report_path = OUT / "report.json"
    report = json.loads(report_path.read_text())
    rows = list(csv.DictReader((OUT / "per_seed_cluster_metrics.csv").open()))
    by_variant = {k:{} for k in ("pruned_digest", "pruned_gbdt", *LABELS)}
    for row in rows:
        variant = "pruned_digest" if row["variant"] == "pruned_gbdt" else row["variant"]
        by_variant[variant][int(row["seed"])] = {m:float(row[m]) for m in METRICS}
    seeds = sorted(by_variant["pruned_digest"] or by_variant["pruned_gbdt"])
    rng = np.random.default_rng(20261030)
    paired = {}
    for variant in LABELS:
        paired[variant] = {}
        for metric in METRICS:
            delta = np.asarray([by_variant[variant][s][metric] - by_variant["pruned_digest"][s][metric] for s in seeds])
            sample = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
            paired[variant][metric] = {"mean":float(delta.mean()), "ci95":[float(x) for x in np.quantile(sample,[.025,.975])], "per_seed_differences":delta.tolist()}
    report["paired_differences_vs_pruned_digest"] = paired
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    fig, axes = plt.subplots(1, 5, figsize=(22, 6.4))
    specs = (("top1_agreement", "Top-1 agreement (pp)", 100),
             ("top3_inclusion", "Top-3 inclusion (pp)", 100),
             ("top5_inclusion", "Top-5 inclusion (pp)", 100),
             ("top1_regret", "Top-1 regret", 1),
             ("factual_mse", "Factual MSE", 1))
    variants = list(LABELS)
    for ax, (metric, title, scale) in zip(axes, specs):
        for yi, variant in enumerate(variants):
            item = paired[variant][metric]
            point = item["mean"] * scale
            low, high = np.asarray(item["ci95"]) * scale
            ax.errorbar(point, yi, xerr=[[point-low],[high-point]], fmt="o", color=COLORS[variant], capsize=3)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_yticks(range(len(variants)), [LABELS[k] for k in variants], fontsize=7)
        ax.grid(axis="x", alpha=.25)
    fig.suptitle("Paired seed-cluster differences from full Pruned GBDT (variant − full)")
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(OUT / "paired_ablation_differences.png", dpi=180)
    fig.savefig(OUT / "paired_ablation_differences.svg")
    plt.close(fig)

    # Paper-friendly split of paired differences: ranking metrics versus
    # prediction-error metrics. Both figures retain the same zero reference,
    # paired seed-cluster intervals, and variant-minus-full sign convention.
    paired_specs = (
        ("paired_ablation_ranking_differences",
         (("top1_agreement", "Top-1 agreement (pp)", 100),
          ("top3_inclusion", "Top-3 inclusion (pp)", 100),
          ("top5_inclusion", "Top-5 inclusion (pp)", 100)),
         (17, 6.2)),
        ("paired_ablation_error_differences",
         (("top1_regret", "Top-1 regret", 1),
          ("factual_mse", "Factual MSE", 1)),
         (13, 6.2)),
    )
    for filename, group, figsize in paired_specs:
        fig, axes = plt.subplots(1, len(group), figsize=figsize)
        for ax, (metric, title, scale) in zip(axes, group):
            for yi, variant in enumerate(variants):
                item = paired[variant][metric]
                point = item["mean"] * scale
                low, high = np.asarray(item["ci95"]) * scale
                ax.errorbar(point, yi,
                            xerr=[[point - low], [high - point]],
                            fmt="o", color=COLORS[variant], capsize=3,
                            markersize=5, linewidth=1.4)
            ax.axvline(0, color="black", lw=1, ls="--")
            ax.set_title(title)
            ax.set_yticks(range(len(variants)),
                          [LABELS[k] for k in variants], fontsize=8)
            ax.grid(axis="x", alpha=.25)
            ax.set_axisbelow(True)
        fig.suptitle("Paired seed-cluster differences from full Pruned GBDT (variant − full)")
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(OUT / f"{filename}.png", dpi=180, bbox_inches="tight")
        fig.savefig(OUT / f"{filename}.svg", bbox_inches="tight")
        plt.close(fig)

    # Paper-friendly split of the five-panel absolute-metric overview.
    order = ("pruned_digest", *LABELS)
    colors = {"pruned_digest": "#2a9d8f", **COLORS}
    absolute_specs = (("top1_agreement", "Top-1 agreement (%)", 100),
                      ("top3_inclusion", "Top-3 inclusion (%)", 100),
                      ("top5_inclusion", "Top-5 inclusion (%)", 100),
                      ("top1_regret", "Top-1 regret", 1),
                      ("factual_mse", "Factual MSE", 1))
    for filename, group, figsize in (
        ("ablation_ranking_metrics", absolute_specs[:3], (18, 6.2)),
        ("ablation_prediction_error_metrics", absolute_specs[3:], (12, 6.2)),
    ):
        fig, axes = plt.subplots(1, len(group), figsize=figsize)
        if len(group) == 1:
            axes = [axes]
        for ax, (metric, title, scale) in zip(axes, group):
            means = np.asarray([report["aggregate_seed_cluster"][k][metric]["mean"] * scale for k in order])
            lows = np.asarray([(report["aggregate_seed_cluster"][k][metric]["mean"] - report["aggregate_seed_cluster"][k][metric]["ci95"][0]) * scale for k in order])
            highs = np.asarray([(report["aggregate_seed_cluster"][k][metric]["ci95"][1] - report["aggregate_seed_cluster"][k][metric]["mean"]) * scale for k in order])
            bars = ax.bar(range(len(order)), means, color=[colors[k] for k in order], yerr=[lows, highs], capsize=4)
            ax.set_title(title)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(["Pruned GBDT (full)" if k == "pruned_digest" else LABELS[k] for k in order], rotation=60, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=.25)
            for bar, val in zip(bars, means):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{val:.1f}" if scale == 100 else f"{val:.4f}", ha="center", va="bottom", fontsize=7)
        fig.suptitle("Pruned GBDT component ablations (examined v5 development cohorts)")
        fig.tight_layout()
        fig.savefig(OUT / f"{filename}.png", dpi=180)
        fig.savefig(OUT / f"{filename}.svg")
        plt.close(fig)

    readme = OUT / "README.md"
    text = readme.read_text()
    text = text.replace("![Pruned GBDT component ablation metrics](ablation_metrics.png)",
        "![Ranking metrics: top-1, top-3, and top-5](ablation_ranking_metrics.png)\n\n![Prediction metrics: regret and factual MSE](ablation_prediction_error_metrics.png)\n\n![Full five-metric overview](ablation_metrics.png)")
    text = text.replace(
        "![Paired seed-cluster differences from full Pruned GBDT](paired_ablation_differences.png)",
        "![Paired ranking-metric differences from full Pruned GBDT](paired_ablation_ranking_differences.png)\n\n"
        "![Paired regret and factual-MSE differences from full Pruned GBDT](paired_ablation_error_differences.png)")
    if "paired_ablation_ranking_differences.png" not in text:
        text = text.replace("![Prediction sensitivity relative to Pruned GBDT](prediction_shift_by_ablation.png)",
            "![Paired ranking-metric differences from full Pruned GBDT](paired_ablation_ranking_differences.png)\n\n"
            "![Paired regret and factual-MSE differences from full Pruned GBDT](paired_ablation_error_differences.png)\n\n"
            "![Prediction sensitivity relative to Pruned GBDT](prediction_shift_by_ablation.png)")
    text = text.replace("Error bars are 95% percentile bootstrap intervals over 15 seed clusters, keeping scenarios paired.",
        "Absolute-metric and paired-difference error bars are 95% percentile bootstrap intervals over 15 seed clusters, keeping scenarios paired. Paired differences are variant minus full Pruned GBDT; higher agreement/inclusion and lower regret/MSE are favorable.")
    readme.write_text(text)
    print("Saved paired seed-cluster results and figure.")

if __name__ == "__main__":
    main()
