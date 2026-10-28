#!/usr/bin/env python3
"""Create prediction-only, no-oracle interpretability diagnostics for v5 ablations.

These are model-sensitivity summaries from saved candidate predictions. They are
not coefficient attributions, SHAP values, causal effects, or clinical
explanations.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5/gbdt_ablations"
DATA = ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5"
OUT = BASE / "prediction_sensitivity"
SCENARIOS = ("no_predictive", "weak", "moderate")
LABELS = {
    "no_ekf": "No patient filter",
    "online_ridge": "Online ridge",
    "no_food_state": "No food × state",
    "linear_food": "Linear food only",
    "no_exposure_memory": "No exposure memory",
    "no_fodmap": "No FODMAP features",
}
COLORS = {
    "no_ekf": "#f58518", "online_ridge": "#e45756",
    "no_food_state": "#72b7b2", "linear_food": "#54a24b",
    "no_exposure_memory": "#b279a2", "no_fodmap": "#9d755d",
}


def cluster_ci(values, draws=20000, seed=81731):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(values), size=(draws, len(values)))
    boot = values[sampled].mean(axis=1)
    return np.quantile(boot, [0.025, 0.975])


def read_food_names():
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    return [str(x["name"]) for x in catalog["foods"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=BASE / "predictions")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    food_names = read_food_names()
    paths = sorted(args.predictions.glob("*_*.npz"))
    if len(paths) != 45:
        raise SystemExit(f"Expected 45 saved cohort prediction files, found {len(paths)}")

    # Store equally weighted cohort summaries within each seed cluster.
    per_seed = {}
    per_scenario = {}
    decision_rows = []
    for path in paths:
        scenario, seed_text = path.stem.rsplit("_", 1)
        if scenario not in SCENARIOS:
            raise SystemExit(f"Unexpected scenario in {path.name}")
        seed = int(seed_text)
        with np.load(path, allow_pickle=False) as z:
            full = np.asarray(z["full_selected2d"], dtype=float)
            patient_ids = np.asarray(z["patient_ids"], dtype=int)
            variants = {key: np.asarray(z[key], dtype=float) for key in LABELS}
        if full.ndim != 4 or full.shape[2:] != (len(food_names), 2):
            raise SystemExit(f"Unexpected prediction shape in {path}: {full.shape}")

        seed_entry = per_seed.setdefault(seed, {k: [] for k in LABELS})
        scenario_entry = per_scenario.setdefault(scenario, {k: [] for k in LABELS})
        for key, pred in variants.items():
            if pred.shape != full.shape:
                raise SystemExit(f"Shape mismatch in {path.name}, {key}: {pred.shape}")
            delta = pred - full
            abs_head = np.abs(delta).mean(axis=(0, 1, 2)) * 100.0
            abs_joint = np.abs(delta.mean(axis=-1)).mean() * 100.0
            full_choice = np.argmin(full.mean(axis=-1), axis=-1)
            variant_choice = np.argmin(pred.mean(axis=-1), axis=-1)
            switch = (variant_choice != full_choice).mean() * 100.0
            entry = {
                "mean_abs_gi_probability_shift_pp": float(abs_head[0]),
                "mean_abs_mh_probability_shift_pp": float(abs_head[1]),
                "mean_abs_equal_weight_burden_shift_pp": float(abs_joint),
                "recommendation_switch_rate_pct": float(switch),
            }
            seed_entry[key].append(entry)
            scenario_entry[key].append(entry)

            for pi, patient_id in enumerate(patient_ids):
                for t in range(full.shape[1]):
                    fc = int(full_choice[pi, t])
                    vc = int(variant_choice[pi, t])
                    fburden = full[pi, t].mean(axis=-1)
                    vburden = pred[pi, t].mean(axis=-1)
                    decision_rows.append({
                        "scenario": scenario, "seed": seed,
                        "patient_id": int(patient_id), "decision_index": t,
                        "variant": key, "variant_label": LABELS[key],
                        "full_recommendation_index": fc,
                        "full_recommendation_food": food_names[fc],
                        "variant_recommendation_index": vc,
                        "variant_recommendation_food": food_names[vc],
                        "recommendation_changed": int(fc != vc),
                        "full_recommended_gi_probability": float(full[pi, t, fc, 0]),
                        "full_recommended_mh_probability": float(full[pi, t, fc, 1]),
                        "full_recommended_equal_weight_burden": float(fburden[fc]),
                        "variant_recommended_equal_weight_burden": float(vburden[vc]),
                        "mean_abs_candidate_gi_shift_pp": float(np.abs(delta[pi, t, :, 0]).mean() * 100),
                        "mean_abs_candidate_mh_shift_pp": float(np.abs(delta[pi, t, :, 1]).mean() * 100),
                        "mean_abs_candidate_burden_shift_pp": float(np.abs(delta[pi, t].mean(axis=-1)).mean() * 100),
                    })

    def aggregate(entries):
        # entries maps seed/scenario to a list of cohort-level metrics.
        out = []
        for key in LABELS:
            metric_names = tuple(next(iter(entries.values()))[key][0])
            for metric in metric_names:
                values = []
                for seed in sorted(entries):
                    # Three scenarios are kept paired within the seed cluster.
                    vals = [row[metric] for row in entries[seed][key]]
                    values.append(float(np.mean(vals)))
                lo, hi = cluster_ci(values)
                out.append({"variant": key, "label": LABELS[key], "metric": metric,
                            "estimate": float(np.mean(values)), "ci95_low": float(lo),
                            "ci95_high": float(hi), "n_seed_clusters": len(values)})
        return out

    # Bootstrap cluster summaries with scenarios preserved.
    summary_rows = aggregate(per_seed)
    scenario_rows = []
    for scenario, variants in per_scenario.items():
        for key, cohorts in variants.items():
            for metric in cohorts[0]:
                vals = np.asarray([r[metric] for r in cohorts], float)
                scenario_rows.append({"scenario": scenario, "variant": key,
                                      "label": LABELS[key], "metric": metric,
                                      "estimate": float(vals.mean()),
                                      "n_cohorts": len(vals)})

    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output / "aggregate_prediction_sensitivity.csv", summary_rows)
    write_csv(args.output / "scenario_prediction_sensitivity.csv", scenario_rows)
    write_csv(args.output / "decision_level_ablation_audit.csv", decision_rows)

    # Plot mean absolute shifts with paired seed-cluster intervals.
    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    metrics = [
        ("mean_abs_gi_probability_shift_pp", "GI probability"),
        ("mean_abs_mh_probability_shift_pp", "MH probability"),
        ("mean_abs_equal_weight_burden_shift_pp", "Equal-weight burden"),
    ]
    y = np.arange(len(LABELS))
    offsets = [-0.20, 0.0, 0.20]
    for off, (metric, label) in zip(offsets, metrics):
        rows = {r["variant"]: r for r in summary_rows if r["metric"] == metric}
        xs = np.asarray([rows[k]["estimate"] for k in LABELS])
        err = np.asarray([[rows[k]["estimate"] - rows[k]["ci95_low"] for k in LABELS],
                          [rows[k]["ci95_high"] - rows[k]["estimate"] for k in LABELS]])
        ax.errorbar(xs, y + off, xerr=err, fmt="o", capsize=3, label=label)
    ax.set_yticks(y, [LABELS[k] for k in LABELS])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute change across candidate predictions (percentage points)")
    ax.set_title("How refitted ablations change Selected 2D predictions")
    ax.grid(axis="x", alpha=.25)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.output / "prediction_shift_by_ablation.png", dpi=180)
    fig.savefig(args.output / "prediction_shift_by_ablation.svg")
    plt.close(fig)

    metric = "recommendation_switch_rate_pct"
    rows = {r["variant"]: r for r in summary_rows if r["metric"] == metric}
    fig, ax = plt.subplots(figsize=(9.6, 5.5))
    vals = [rows[k]["estimate"] for k in LABELS]
    errs = [[rows[k]["estimate"] - rows[k]["ci95_low"] for k in LABELS],
            [rows[k]["ci95_high"] - rows[k]["estimate"] for k in LABELS]]
    bars = ax.barh(np.arange(len(LABELS)), vals,
                   color=[COLORS[k] for k in LABELS], alpha=.9)
    ax.errorbar(vals, np.arange(len(LABELS)), xerr=errs, fmt="none", ecolor="#222",
                capsize=3, linewidth=1.2)
    ax.set_yticks(np.arange(len(LABELS)), [LABELS[k] for k in LABELS])
    ax.invert_yaxis()
    ax.set_xlabel("Decisions where the selected food differs from full Selected 2D (%)")
    ax.set_title("Recommendation sensitivity to refitted feature-block ablations")
    ax.grid(axis="x", alpha=.25)
    for bar, value in zip(bars, vals):
        ax.text(value + 0.35, bar.get_y() + bar.get_height()/2, f"{value:.1f}%",
                va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output / "recommendation_switch_rate.png", dpi=180)
    fig.savefig(args.output / "recommendation_switch_rate.svg")
    plt.close(fig)

    # Scenario switch-rate heatmap: a descriptive cohort-level view, not oracle score.
    matrix = np.asarray([[next(r["estimate"] for r in scenario_rows
                               if r["scenario"] == s and r["variant"] == k
                               and r["metric"] == metric) for k in LABELS]
                         for s in SCENARIOS])
    fig, ax = plt.subplots(figsize=(10.5, 3.7))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(LABELS)), [LABELS[k] for k in LABELS], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(SCENARIOS)), [s.replace("_", " ").title() for s in SCENARIOS])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i,j]:.1f}%", ha="center", va="center", color="#222")
    ax.set_title("Recommendation-switch rate by scenario")
    fig.colorbar(im, ax=ax, label="Decisions changed from full model (%)")
    fig.tight_layout()
    fig.savefig(args.output / "scenario_switch_rate.png", dpi=180)
    fig.savefig(args.output / "scenario_switch_rate.svg")
    plt.close(fig)

    readme = [
        "# Prediction sensitivity audit for Selected 2D v5",
        "",
        "These charts and tables use the saved ablation prediction arrays only. No oracle file, hidden simulator parameter, or counterfactual outcome is read by this analysis. The data are previously examined development cohorts (seeds 303101–303115; three scenarios).",
        "",
        "## What this shows",
        "",
        "For each refitted ablation, it measures (1) the mean absolute change in predicted candidate GI probability, MH probability, and equal-weight burden relative to full Selected 2D, and (2) the fraction of decisions where the recommended food changes. Intervals bootstrap the 15 seed clusters, retaining the three scenarios together.",
        "",
        "These are **ablation sensitivity diagnostics**, not per-feature attributions. Each ablation was refitted, so the differences include changes in fitted coefficients and can include compensatory effects. They do not establish that an individual nutrient caused a prediction, and they are not causal effects or validated patient-facing explanations.",
        "",
        "## Existing interpretability in the model",
        "",
        "Selected 2D has an exact additive decomposition on its logit scale into named shared features, food-feature basis terms, and the patient correction over 16 descriptors. The Kalman-style mode also carries coefficient covariance. Those fitted coefficients and covariance are not present in these prediction-only archives, so this report cannot calculate the exact decomposition. The saved arrays do support a decision audit: the full and ablated predicted outcomes and recommendations can be compared for every test decision.",
        "",
        "## Files",
        "",
        "- `prediction_shift_by_ablation.png`: mean absolute candidate-prediction changes with paired seed-cluster 95% intervals.",
        "- `recommendation_switch_rate.png`: percent of decisions whose chosen food changes under each refitted ablation.",
        "- `scenario_switch_rate.png`: switch rates by scenario.",
        "- `decision_level_ablation_audit.csv`: per-decision full and ablated recommendations, predicted burden, and candidate-average shifts.",
        "- `aggregate_prediction_sensitivity.csv` and `scenario_prediction_sensitivity.csv`: chart data.",
        "",
        "To provide a true coefficient-level explanation interface, the fitting pipeline must additionally export each fitted population coefficient vector, feature map/scaler, patient posterior mean, and covariance (for the Kalman-style version).",
    ]
    (args.output / "README.md").write_text("\n".join(readme) + "\n")
    print(f"Wrote prediction sensitivity diagnostics to {args.output}")


if __name__ == "__main__":
    main()
