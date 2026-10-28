#!/usr/bin/env python3
"""Recompute patient/seed-cluster summaries from frozen nutrition v5 runs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "comparisons/food_recommendation_augmented"
DATA = HERE / "dataset_nutrition_fodmap_v5"
OUT = HERE / "results_nutrition_fodmap_v5/single_step_results"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
METHODS = ("selected2d", "doflow", "g_transformer", "g_net", "causal_transformer")
METRICS = ("agreement", "expected_regret", "factual_mse")
LABELS = {"selected2d": "Selected 2D", "doflow": "DoFlow",
          "g_transformer": "G-Transformer", "g_net": "G-Net",
          "causal_transformer": "Causal Transformer"}
COLORS = {"selected2d": "#4c78a8", "doflow": "#f58518",
          "g_transformer": "#54a24b", "g_net": "#e45756",
          "causal_transformer": "#b279a2"}


def patient_metrics(pred, oracle, raw, actions, ids):
    true = oracle.mean(axis=-1)
    chosen_action = pred.mean(axis=-1).argmin(axis=-1)
    chosen = np.take_along_axis(true, chosen_action[..., None], axis=-1)[..., 0]
    optimal = true.min(axis=-1)
    hits = chosen <= optimal + 1e-8
    regret = chosen - optimal
    logged = actions[ids, 1:pred.shape[1] + 1]
    factual = pred[np.arange(len(ids))[:, None],
                   np.arange(pred.shape[1])[None, :], logged]
    observed = raw[ids, 1:pred.shape[1] + 1, -2:]
    return np.c_[hits.mean(axis=1), regret.mean(axis=1),
                 ((factual - observed) ** 2).mean(axis=(1, 2))]


def bootstrap_seed(values, rng, n=20000):
    values = np.asarray(values, dtype=float)
    draws = rng.integers(0, len(values), size=(n, len(values)))
    return np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = json.loads((OUT / "report.json").read_text())
    protocol_path = OUT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["selected2d"]["patient_filter"] = (
        "Sequential Gaussian/Kalman update over 16 named response coefficients "
        "per GI/MH head; nine macronutrient/legacy nutrient features plus seven "
        "separate FODMAP components. This is a coefficient filter with observed "
        "current states, not an EKF over latent symptom states."
    )
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    original["protocol"] = protocol
    frozen_path = OUT / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    frozen["protocol_sha256"] = sha256(protocol_path)
    frozen.pop("score_report_sha256", None)
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n")
    score = {m: {} for m in METHODS}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            manifest = json.loads((folder / "manifest.json").read_text())
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"], z["actions"]
            ids = np.asarray(manifest["splits"]["test"], dtype=int)
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"][ids]
            with np.load(OUT / "predictions" / f"{cohort}.npz") as z:
                if not np.array_equal(z["patient_ids"], ids):
                    raise ValueError(f"Test patient order mismatch: {cohort}")
                for method in METHODS:
                    score[method][cohort] = patient_metrics(z[method], oracle, raw,
                                                            actions, ids)

    rng = np.random.default_rng(877211)
    summary = {"seed_cluster_ci95": {"aggregate": {}, "by_scenario": {},
                                      "paired_vs_selected2d": {"aggregate": {},
                                                                "by_scenario": {}}}}
    # Absolute-method uncertainty, preserving the cohort/seed as the cluster.
    for method in METHODS:
        summary["seed_cluster_ci95"]["aggregate"][method] = {}
        for j, metric in enumerate(METRICS):
            per_seed = [np.concatenate([score[method][f"{s}_{seed}"][:, j]
                                        for s in SCENARIOS]).mean()
                        for seed in SEEDS]
            summary["seed_cluster_ci95"]["aggregate"][method][metric] = {
                "mean": float(np.mean(per_seed)), "ci95": bootstrap_seed(per_seed, rng)}
        summary["seed_cluster_ci95"]["by_scenario"][method] = {}
        for scenario in SCENARIOS:
            summary["seed_cluster_ci95"]["by_scenario"][method][scenario] = {}
            for j, metric in enumerate(METRICS):
                per_seed = [score[method][f"{scenario}_{seed}"][:, j].mean()
                            for seed in SEEDS]
                summary["seed_cluster_ci95"]["by_scenario"][method][scenario][metric] = {
                    "mean": float(np.mean(per_seed)), "ci95": bootstrap_seed(per_seed, rng)}

    # Paired differences use identical seed clusters and patient order.
    for scope in ("aggregate", "by_scenario"):
        destinations = summary["seed_cluster_ci95"]["paired_vs_selected2d"][scope]
        for method in METHODS:
            if method == "selected2d":
                continue
            destinations[method] = {}
            scenarios = (None,) if scope == "aggregate" else SCENARIOS
            for scenario in scenarios:
                label = "all_scenarios" if scenario is None else scenario
                destinations[method][label] = {}
                for j, metric in enumerate(METRICS):
                    if scenario is None:
                        per_seed = [np.concatenate([
                            score[method][f"{s}_{seed}"][:, j] -
                            score["selected2d"][f"{s}_{seed}"][:, j]
                            for s in SCENARIOS]).mean() for seed in SEEDS]
                    else:
                        per_seed = [(
                            score[method][f"{scenario}_{seed}"][:, j] -
                            score["selected2d"][f"{scenario}_{seed}"][:, j]).mean()
                            for seed in SEEDS]
                    destinations[method][label][metric] = {
                        "mean_difference": float(np.mean(per_seed)),
                        "ci95": bootstrap_seed(per_seed, rng),
                        "per_seed_differences": [float(v) for v in per_seed]}

    original["seed_cluster_ci95"] = summary["seed_cluster_ci95"]
    original["uncertainty_method"] = (
        "Percentile bootstrap over 15 seed clusters. Each seed cluster preserves "
        "its three scenario cohorts and the paired test-patient predictions."
    )
    original["frozen_selection_sha256"] = sha256(frozen_path)
    (OUT / "report.json").write_text(json.dumps(original, indent=2) + "\n")

    # Compact seed-cluster forest plot for all three primary metrics.
    alternatives = [m for m in METHODS if m != "selected2d"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, metric, title in zip(axes, METRICS,
            ("Agreement difference (pp)", "Regret difference", "Factual MSE difference")):
        for row, method in enumerate(alternatives):
            item = summary["seed_cluster_ci95"]["paired_vs_selected2d"]\
                ["aggregate"][method]["all_scenarios"][metric]
            value = item["mean_difference"] * (100 if metric == "agreement" else 1)
            low, high = np.asarray(item["ci95"]) * (100 if metric == "agreement" else 1)
            ax.errorbar(value, row, xerr=[[value-low], [high-value]], fmt="o",
                        color=COLORS[method], capsize=4)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(range(len(alternatives)), [LABELS[m] for m in alternatives])
        ax.set_title(title); ax.grid(axis="x", alpha=0.25)
    axes[0].set_xlabel("pp; negative favors Selected 2D")
    axes[1].set_xlabel("positive favors Selected 2D")
    axes[2].set_xlabel("positive favors Selected 2D")
    fig.suptitle("Paired differences vs Selected 2D (seed-cluster 95% intervals)")
    fig.tight_layout()
    fig.savefig(OUT / "paired_seed_differences.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / "paired_seed_differences.svg", bbox_inches="tight")
    plt.close(fig)

    lines = ["# Nutrition/FODMAP v5 comparison results", "",
        "This folder contains the one-step comparison on 45 newly generated cohorts (15 seeds in each of No Predictive, Weak, and Moderate), with 70/15/15 patient-disjoint train/validation/test splits and a shared 36-food menu. There are 675 test patients and 19,575 decisions. Results are synthetic benchmark diagnostics, not clinical evidence.", "",
        "All models were selected by factual validation MSE only. Every test prediction archive was frozen and hashed before oracle outcomes were read. Cohorts are now examined and must not be reused for another confirmatory claim.", "",
        "## Aggregate results", "",
        "| Model | Top-1 agreement (seed-cluster 95% CI) | Expected regret | Factual MSE |", "|---|---:|---:|---:|"]
    for method in METHODS:
        row = original["aggregate"][method]
        ci = summary["seed_cluster_ci95"]["aggregate"][method]["agreement"]["ci95"]
        lines.append(f"| {LABELS[method]} | {row['agreement']:.2%} [{ci[0]:.2%}, {ci[1]:.2%}] | {row['expected_regret']:.6f} | {row['factual_mse']:.6f} |")
    lines += ["", "## Paired difference versus Selected 2D", "",
        "Intervals resample the 15 seed clusters, preserving paired predictions across the three scenarios.", "",
        "| Model | Agreement difference (pp), 95% CI | Regret difference, 95% CI | MSE difference, 95% CI |", "|---|---:|---:|---:|"]
    for method in alternatives:
        block = summary["seed_cluster_ci95"]["paired_vs_selected2d"]["aggregate"][method]["all_scenarios"]
        vals = []
        for metric in METRICS:
            scale = 100 if metric == "agreement" else 1
            item = block[metric]
            vals.append(f"{item['mean_difference']*scale:+.3f} [{item['ci95'][0]*scale:+.3f}, {item['ci95'][1]*scale:+.3f}]")
        lines.append(f"| {LABELS[method]} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines += ["", "## By scenario", "",
        "| Model | Scenario | Agreement | Expected regret | Factual MSE |", "|---|---|---:|---:|---:|"]
    for method in METHODS:
        for scenario in SCENARIOS:
            row = original["by_scenario"][method][scenario]
            lines.append(f"| {LABELS[method]} | {scenario.replace('_', ' ').title()} | {row['agreement']:.2%} | {row['expected_regret']:.6f} | {row['factual_mse']:.6f} |")
    lines += ["", "## Selected 2D response layer", "",
        "The patient filter has 16 named response directions per outcome (32 patient coefficients total): fat, protein, carbohydrate, fiber, sugars, vitamin C, cholesterol, niacin, riboflavin, excess fructose, fructan, GOS, lactose, sorbitol, mannitol, and unresolved combined polyols. The partial total FODMAP load is omitted from the patient basis because it is a sum of the component exposures. The population transition has 275 fitted coefficients per head (550 total), covering menu-centered nonlinear nutrient/FODMAP effects, current-state and context terms, pairwise food features, and decaying exposure summaries. Patient coefficients are updated sequentially with a Gaussian/Kalman filter using factual transitions only.", "",
        "This is the Selected 2D v5 extension for the 36-food feature catalog, not the unchanged v4 parameterization: it expands the patient layer from five to 16 response directions per outcome and expands the menu-centered population basis. The selected decay is the AR(1)-style exposure-memory coefficient; there is no separate innovation-correction layer in this comparison.", "",
        "## Charts", "",
        "![Single-step results](single_step_comparison.png)", "",
        "![Scenario results](agreement_by_scenario.png)", "",
        "![Margin curve](margin_curve.png)", "",
        "![Paired seed intervals](paired_seed_differences.png)", "",
        "## Model scope", "",
        "DoFlow, G-Transformer, G-Net, and Causal Transformer are benchmark adaptations. All were given the same 16 continuous food descriptors; the neural adaptations also use category embeddings. Food4healthKG and GENA are not assigned recommendation scores: the previous compatibility audit found no released patient-specific joint GI/MH predictor with a defensible output mapping for this endpoint.", "",
        "This is a one-step evaluation. The v5 dataset contains one-step oracle candidate means but no five-step randomized-continuation oracle, so no multi-step results are claimed. The exact protocol and cohort-level selection traces are in `protocol.json`, `frozen_selection.json`, and `cohort_metrics.csv`.", "",
        "Reproduce from the repository root with `python scripts/run_nutrition_fodmap_v5_comparison.py`; regenerate seed-cluster summaries with `python scripts/summarize_nutrition_fodmap_v5_results.py`.", ""]
    (OUT / "README.md").write_text("\n".join(lines))

    results_root = OUT.parent
    multi = results_root / "multi_step_results"
    multi.mkdir(exist_ok=True, parents=True)
    (multi / "README.md").write_text(
        "# Multi-step comparisons: not run for nutrition/FODMAP v5\n\n"
        "No five-step model comparison is reported for v5. Its saved oracle file provides one-step candidate-outcome means, but not the five-step candidate-now/randomized-continuation outcome labels used in the earlier comparison. The v5 data generator also does not expose a frozen multi-step evaluation oracle. This folder is reserved so the run structure stays clear; it contains no multi-step model scores.\n"
    )
    (results_root / "README.md").write_text(
        "# Nutrition/FODMAP v5 model experiments\n\n"
        "This run contains a same-cohort single-step comparison on the 36-food v5 synthetic benchmark. See [single-step results](single_step_results/README.md) for methods, metrics, charts, paired seed-cluster intervals, and the expanded 16-direction-per-outcome Selected 2D patient filter. [Multi-step results](multi_step_results/README.md) were not produced because v5 lacks the required five-step randomized-continuation oracle.\n"
    )
    print("Updated seed-cluster summaries and comparison READMEs")


if __name__ == "__main__":
    main()
