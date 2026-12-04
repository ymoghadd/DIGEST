#!/usr/bin/env python3
"""Create the single-step chart set for the pruned v5 GBDT comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "comparisons/food_recommendation_augmented"
DATA = BASE / "dataset_nutrition_fodmap_v5"
OUT = BASE / "results_nutrition_fodmap_v5/gbdt_pruned_components_comparison"
SAVED = BASE / "results_nutrition_fodmap_v5/single_step_results"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
METHODS = ("digest_pruned", "selected2d", "doflow", "g_transformer", "g_net", "causal_transformer")
PLOT_METHODS = tuple(m for m in METHODS if m != "selected2d")
LABELS = {
    "digest_pruned": "Pruned GBDT (online ridge)",
    "selected2d": "Selected 2D (saved EKF)",
    "doflow": "DoFlow adaptation",
    "g_transformer": "G-Transformer adaptation",
    "g_net": "G-Net adaptation",
    "causal_transformer": "Causal Transformer adaptation",
}
COLORS = {
    "digest_pruned": "#2a9d8f", "selected2d": "#4c78a8", "doflow": "#f58518",
    "g_transformer": "#54a24b", "g_net": "#e45756", "causal_transformer": "#b279a2",
}
METRICS = ("agreement", "top3_shortlist", "top5_shortlist", "top3_overlap",
           "top1_regret", "top3_regret", "factual_mse")


def score(pred, oracle, raw, actions, ids):
    truth = oracle.mean(axis=-1)  # equal-weight GI/MH burden for each food
    predicted = pred.mean(axis=-1)
    chosen = predicted.argmin(axis=-1)
    chosen_truth = np.take_along_axis(truth, chosen[..., None], axis=-1)[..., 0]
    best = truth.min(axis=-1)
    oracle_order = np.argsort(truth, axis=-1)
    pred_order = np.argsort(predicted, axis=-1)
    pred3, pred5 = pred_order[..., :3], pred_order[..., :5]
    oracle3 = oracle_order[..., :3]
    oracle_best = oracle_order[..., 0]
    overlap = np.sum(np.any(pred3[..., :, None] == oracle3[..., None, :], axis=-1), axis=-1) / 3.0
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return {
        "agreement": (chosen_truth <= best + 1e-8).astype(float),
        # Requested shortlist definition: the oracle-best food is included
        # among the model's k lowest predicted-burden candidates.
        "top3_shortlist": np.any(pred3 == oracle_best[..., None], axis=-1).astype(float),
        "top5_shortlist": np.any(pred5 == oracle_best[..., None], axis=-1).astype(float),
        "top3_overlap": overlap,
        "top1_regret": chosen_truth - best,
        "top3_regret": np.take_along_axis(truth, pred3, axis=-1).min(axis=-1) - best,
        "factual_mse": ((factual - target) ** 2).mean(axis=-1),
        "margin": np.partition(truth, 1, axis=-1)[..., 1] - best,
    }


def ci(values, rng, n_boot=20000):
    vals = np.asarray(values, dtype=float)
    draw = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    return np.quantile(vals[draw].mean(axis=1), [0.025, 0.975]).tolist()


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    per_cohort = {m: {} for m in METHODS}
    margins = {m: [] for m in METHODS}
    records = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            manifest = json.loads((folder / "manifest.json").read_text())
            ids = np.asarray(manifest["splits"]["test"], dtype=int)
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"][ids]
            with np.load(OUT / "predictions" / f"{cohort}.npz") as znew:
                new_pred = znew["selected2d_pruned"]
                if not np.array_equal(znew["patient_ids"], ids):
                    raise ValueError(f"Pruned prediction split mismatch: {cohort}")
            with np.load(SAVED / "predictions" / f"{cohort}.npz") as zold:
                if not np.array_equal(zold["patient_ids"], ids):
                    raise ValueError(f"Saved baseline split mismatch: {cohort}")
                predictions = {"digest_pruned": new_pred,
                               **{m: zold[m] for m in METHODS if m != "digest_pruned"}}
            records[cohort] = {}
            for method, pred in predictions.items():
                vals = score(pred, oracle, raw, actions, ids)
                margins[method].extend(zip(vals.pop("margin").ravel(),
                                           vals["agreement"].ravel()))
                per_cohort[method][cohort] = vals
                records[cohort][method] = {metric: float(np.mean(arr))
                                           for metric, arr in vals.items()}

    seed_values = {m: {metric: [] for metric in METRICS} for m in METHODS}
    scenario_seed_values = {m: {s: {metric: [] for metric in METRICS}
                                for s in SCENARIOS} for m in METHODS}
    for method in METHODS:
        for seed in SEEDS:
            for metric in METRICS:
                seed_values[method][metric].append(float(np.concatenate([
                    per_cohort[method][f"{s}_{seed}"][metric].ravel() for s in SCENARIOS
                ]).mean()))
            for scenario in SCENARIOS:
                for metric in METRICS:
                    scenario_seed_values[method][scenario][metric].append(
                        float(per_cohort[method][f"{scenario}_{seed}"][metric].mean()))

    rng = np.random.default_rng(20261024)
    summary = {
        m: {
            metric: {
                "mean": float(np.mean(seed_values[m][metric])),
                "ci95": ci(seed_values[m][metric], rng),
            }
            for metric in METRICS
        }
        for m in METHODS
    }
    by_scenario = {m: {s: {metric: float(np.mean(scenario_seed_values[m][s][metric]))
                            for metric in METRICS} for s in SCENARIOS} for m in METHODS}
    reference = "digest_pruned"
    paired = {m: {metric: {
        "mean": float(np.mean(np.asarray(seed_values[m][metric]) -
                               np.asarray(seed_values[reference][metric]))),
        "ci95": ci(np.asarray(seed_values[m][metric]) -
                    np.asarray(seed_values[reference][metric]), rng),
    } for metric in METRICS} for m in METHODS if m != reference}
    report = {"status": "Development-only; architecture selected after oracle-scored ablations on these cohorts.",
              "metric_definitions": {
                  "top3_shortlist": "Oracle-best food is among the model's three lowest predicted-burden foods.",
                  "top5_shortlist": "Oracle-best food is among the model's five lowest predicted-burden foods.",
                  "top3_overlap": "Fractional overlap between the model's predicted top-three set and oracle top-three set.",
              },
              "absolute_seed_cluster_summary": summary,
              "scenario_summary": by_scenario,
              "paired_difference_vs_pruned": paired,
              "per_cohort": records,
              "margin_curves": {},
              "seed_cluster_count": len(SEEDS), "cohort_count": len(SEEDS)*len(SCENARIOS),
              "test_patients": len(SEEDS)*len(SCENARIOS)*15,
              "test_decisions": len(SEEDS)*len(SCENARIOS)*15*29}
    for method, points in margins.items():
        arr = np.asarray(points, dtype=float)
        report["margin_curves"][method] = []
        for ix in np.array_split(np.argsort(arr[:, 0]), 10):
            report["margin_curves"][method].append({
                "mean_margin": float(arr[ix, 0].mean()),
                "agreement": float(arr[ix, 1].mean()), "n": int(len(ix))})
    (OUT / "chart_data.json").write_text(json.dumps(report, indent=2) + "\n")
    make_charts(report)
    update_readme()
    print(f"Created the single-step chart set in {OUT}")


def make_charts(r):
    methods = PLOT_METHODS
    x = np.arange(len(methods))
    labels = [LABELS[m] for m in methods]
    colors = [COLORS[m] for m in methods]

    # Same three-panel headline comparison.
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, metric, title, percent in (
        (axes[0], "agreement", "One-step top-1 agreement", True),
        (axes[1], "top1_regret", "Expected burden regret", False),
        (axes[2], "factual_mse", "Factual next-outcome MSE", False)):
        vals = np.array([r["absolute_seed_cluster_summary"][m][metric]["mean"] for m in methods])
        lo = np.array([r["absolute_seed_cluster_summary"][m][metric]["ci95"][0] for m in methods])
        hi = np.array([r["absolute_seed_cluster_summary"][m][metric]["ci95"][1] for m in methods])
        bars = ax.bar(x, vals, color=colors)
        ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="#222", capsize=3)
        for bar, val in zip(bars, vals):
            ax.annotate(f"{val:.1%}" if percent else f"{val:.4f}",
                        (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
        ax.margins(y=.16)
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=9)
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Fraction"); axes[1].set_ylabel("Lower is better")
    axes[2].set_ylabel("Probability scale"); fig.tight_layout()
    save(fig, "single_step_comparison")

    # Agreement by the three response scenarios.
    fig, ax = plt.subplots(figsize=(10, 6))
    width = .12; groups = np.arange(len(SCENARIOS))
    for j, method in enumerate(methods):
        vals = [r["scenario_summary"][method][s]["agreement"] for s in SCENARIOS]
        bars = ax.bar(groups + (j-(len(methods)-1)/2)*width, vals, width,
                      label=LABELS[method], color=COLORS[method])
        for bar, val in zip(bars, vals):
            ax.annotate(f"{100*val:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 5 + 10*j), textcoords="offset points", ha="center",
                        va="bottom", rotation=0, fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.8))
    ax.set_xticks(groups, [s.replace("_", " ").title() for s in SCENARIOS])
    ax.set_ylabel("Top-1 oracle agreement (%)"); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{100*y:.0f}"))
    ax.margins(y=.22)
    ax.set_title("Agreement by patient-response scenario"); ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8); fig.tight_layout(); save(fig, "agreement_by_scenario")

    # Oracle-margin curve.
    fig, ax = plt.subplots(figsize=(9, 6))
    for m in methods:
        curve = r["margin_curves"][m]
        ax.plot([v["mean_margin"] for v in curve], [v["agreement"] for v in curve],
                "o-", label=LABELS[m], color=COLORS[m])
    ax.set_xlabel("Oracle top-two burden margin"); ax.set_ylabel("Top-1 agreement")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y,_: f"{100*y:.0f}%"))
    ax.set_title("Agreement by oracle margin"); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, "margin_curve")

    # Paired top-1 cluster differences against pruned GBDT.
    alternatives = [m for m in methods if m != "digest_pruned"]
    fig, ax = plt.subplots(figsize=(11, 6))
    for row, method in enumerate(alternatives):
        item = r["paired_difference_vs_pruned"][method]["agreement"]
        mean = 100*item["mean"]; lo, hi = np.asarray(item["ci95"])*100
        ax.errorbar(mean, row, xerr=[[mean-lo], [hi-mean]], fmt="o", capsize=4,
                    color=COLORS[method])
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(np.arange(len(alternatives)), [LABELS[m] for m in alternatives])
    ax.set_xlabel("Saved baseline minus pruned GBDT (percentage points; negative favors pruned)")
    ax.set_title("Model comparison with paired seed intervals")
    ax.grid(axis="x", alpha=.25); fig.tight_layout(); save(fig, "paired_seed_differences")

    # Top-1, requested top-3 shortlist, and regret with cluster CIs.
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    for ax, metric, title, percent in (
        (axes[0], "agreement", "Primary: top-1 agreement", True),
        (axes[1], "top3_shortlist", "Top-3 shortlist inclusion", True),
        (axes[2], "top1_regret", "Top-1 oracle regret", False)):
        vals = np.array([r["absolute_seed_cluster_summary"][m][metric]["mean"] for m in methods])
        lo = np.array([r["absolute_seed_cluster_summary"][m][metric]["ci95"][0] for m in methods])
        hi = np.array([r["absolute_seed_cluster_summary"][m][metric]["ci95"][1] for m in methods])
        scale = 100 if percent else 1
        vals, lo, hi = vals*scale, lo*scale, hi*scale
        bars = ax.bar(x, vals, color=colors)
        ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="#222", capsize=3)
        for bar, val in zip(bars, vals):
            ax.annotate(f"{val:.1f}%" if percent else f"{val:.3f}",
                        (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
        ax.margins(y=.18)
        ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=9)
        ax.set_title(title); ax.grid(axis="y", alpha=.22)
    fig.suptitle("v5 development cohorts · 95% seed-cluster intervals")
    fig.tight_layout(); save(fig, "top1_top3_regret_intervals")

    # Scenario top-3 shortlist inclusion.
    fig, ax = plt.subplots(figsize=(10, 6))
    for j, method in enumerate(methods):
        vals = [r["scenario_summary"][method][s]["top3_shortlist"]*100 for s in SCENARIOS]
        bars = ax.bar(groups+(j-(len(methods)-1)/2)*width, vals, width,
                      label=LABELS[method], color=COLORS[method])
        for bar, val in zip(bars, vals):
            ax.annotate(f"{val:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 5 + 10*j), textcoords="offset points", ha="center",
                        va="bottom", rotation=0, fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.8))
    ax.set_xticks(groups, [s.replace("_", " ").title() for s in SCENARIOS])
    ax.set_ylabel("Oracle-best food in predicted top 3 (%)")
    ax.margins(y=.22)
    ax.set_title("Top-three shortlist inclusion by patient-response scenario")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); save(fig, "top3_by_scenario")

    # Aggregate top-3 shortlist inclusion with random reference.
    fig, ax = plt.subplots(figsize=(11, 5.8))
    vals = np.array([r["absolute_seed_cluster_summary"][m]["top3_shortlist"]["mean"]*100 for m in methods])
    lo = np.array([r["absolute_seed_cluster_summary"][m]["top3_shortlist"]["ci95"][0]*100 for m in methods])
    hi = np.array([r["absolute_seed_cluster_summary"][m]["top3_shortlist"]["ci95"][1]*100 for m in methods])
    bars = ax.bar(x, vals, color=colors)
    ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="#222", capsize=4)
    for bar, val in zip(bars, vals):
        ax.annotate(f"{val:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
    ax.margins(y=.17)
    ax.axhline(100*3/36, color="black", ls="--", label="Random shortlist: 8.3%")
    ax.set_xticks(x, labels, rotation=24, ha="right", fontsize=9)
    ax.set_ylabel("Oracle-best food in predicted top 3 (%)")
    ax.set_title("Top-three shortlist inclusion (seed-cluster 95% CI)")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    save(fig, "top3_inclusion_intervals")

    # Top-three set overlap.
    fig, ax = plt.subplots(figsize=(11, 5.8))
    vals = np.array([r["absolute_seed_cluster_summary"][m]["top3_overlap"]["mean"]*100 for m in methods])
    lo = np.array([r["absolute_seed_cluster_summary"][m]["top3_overlap"]["ci95"][0]*100 for m in methods])
    hi = np.array([r["absolute_seed_cluster_summary"][m]["top3_overlap"]["ci95"][1]*100 for m in methods])
    bars = ax.bar(x, vals, color=colors)
    ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="#222", capsize=4)
    for bar, val in zip(bars, vals):
        ax.annotate(f"{val:.1f}%", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
    ax.margins(y=.17)
    ax.axhline(100*3/36, color="black", ls="--", label="Random set overlap: 8.3%")
    ax.set_xticks(x, labels, rotation=24, ha="right", fontsize=9)
    ax.set_ylabel("Predicted/oracle top-three set overlap (%)")
    ax.set_title("Top-three set overlap (seed-cluster 95% CI)")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    save(fig, "top3_overlap_intervals")

    # Two-panel overview of top-3 and top-5 shortlist metrics plus set overlap.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, metric, title, chance in (
        (axes[0], "top3_shortlist", "Oracle-best food in predicted top 3", 3/36),
        (axes[1], "top5_shortlist", "Oracle-best food in predicted top 5", 5/36)):
        vals = np.array([r["absolute_seed_cluster_summary"][m][metric]["mean"]*100 for m in methods])
        bars = ax.bar(x, vals, color=colors)
        ax.axhline(chance*100, color="black", ls="--", label=f"Random: {chance:.1%}")
        for bar, val in zip(bars, vals):
            ax.annotate(f"{val:.1f}%", (bar.get_x()+bar.get_width()/2, val),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
        ax.margins(y=.17)
        ax.set_xticks(x, labels, rotation=24, ha="right", fontsize=9)
        ax.set_title(title); ax.set_ylabel("Shortlist inclusion (%)")
        ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, "top3_overall")

    # Top-three oracle regret.
    fig, ax = plt.subplots(figsize=(11, 5.8))
    vals = np.array([r["absolute_seed_cluster_summary"][m]["top3_regret"]["mean"] for m in methods])
    lo = np.array([r["absolute_seed_cluster_summary"][m]["top3_regret"]["ci95"][0] for m in methods])
    hi = np.array([r["absolute_seed_cluster_summary"][m]["top3_regret"]["ci95"][1] for m in methods])
    bars = ax.bar(x, vals, color=colors)
    ax.errorbar(x, vals, yerr=[vals-lo, hi-vals], fmt="none", ecolor="#222", capsize=4)
    for bar, val in zip(bars, vals):
        ax.annotate(f"{val:.4f}", (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=.85))
    ax.margins(y=.17)
    ax.set_xticks(x, labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("Burden regret"); ax.set_title("Oracle regret of predicted top-three shortlist")
    ax.grid(axis="y", alpha=.25); fig.tight_layout(); save(fig, "top3_regret")


def update_readme():
    p = OUT / "README.md"
    txt = p.read_text()
    marker = "\n## Chart set\n"
    if marker in txt:
        txt = txt.split(marker, 1)[0].rstrip()
    title = "# Ablation-informed Selected 2D v5 comparison"
    if title in txt:
        txt = txt[txt.index(title):]
    if marker in txt:
        txt = txt.split(marker, 1)[0].rstrip()
    txt = txt.replace('![Metrics with seed-cluster intervals](comparison_metrics.png)\n\n', '')
    txt = txt.replace('![Paired top-1 and regret differences](paired_differences.png)\n\n', '')
    txt = txt.replace('![Metrics with seed-cluster intervals](comparison_metrics.png)', '')
    txt = txt.replace('![Paired top-1 and regret differences](paired_differences.png)', '')
    txt += """

## Chart set

The following charts mirror the filenames and broad layouts in `single_step_results`, with the pruned GBDT and the non-GBDT baselines. The saved EKF Selected 2D baseline is omitted from these figures; all other methods were drawn from their saved prediction files:

![Single-step comparison](single_step_comparison.png)

![Agreement by scenario](agreement_by_scenario.png)

![Agreement by oracle margin](margin_curve.png)

![Paired seed differences](paired_seed_differences.png)

![Top-1, shortlist inclusion, and regret](top1_top3_regret_intervals.png)

![Top-three shortlist inclusion by scenario](top3_by_scenario.png)

![Top-three shortlist inclusion intervals](top3_inclusion_intervals.png)

![Top-three set overlap](top3_overlap_intervals.png)

![Top-three and top-five shortlist overview](top3_overall.png)

![Top-three regret](top3_regret.png)

Top-3/top-5 shortlist inclusion follows the benchmark definition: the oracle-best food is contained in the model's $k$ lowest predicted-burden candidates. The uncertainty bars on overall metrics are seed-cluster bootstrap intervals over the 15 seeds. The paired-difference chart compares each remaining baseline with the pruned GBDT. These are post-selection development plots because the architecture was chosen after inspecting oracle-scored ablations on these same cohorts.
"""
    p.write_text(txt)


if __name__ == "__main__":
    run()
