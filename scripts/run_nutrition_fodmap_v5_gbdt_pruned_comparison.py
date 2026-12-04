#!/usr/bin/env python3
"""Run the pruned GBDT v5 development comparison using saved baselines.

Uses existing patient splits, factual train/validation selection, and frozen
baseline predictions. The output is a development comparison on examined
cohorts, not an independent confirmation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import pruned_digest_nutrition_fodmap_v5 as s2d

BASE = ROOT / "comparisons/food_recommendation_augmented"
DATA = BASE / "dataset_nutrition_fodmap_v5"
REFERENCE = BASE / "results_nutrition_fodmap_v5/single_step_results"
OUT = BASE / "results_nutrition_fodmap_v5/gbdt_pruned_components_comparison"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
POP_RIDGES = (10.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
METHOD_LABELS = {
    "digest_pruned": "Pruned GBDT (online ridge)",
    "selected2d": "Selected 2D (saved EKF)",
    "doflow": "DoFlow",
    "g_transformer": "G-Transformer",
    "g_net": "G-Net",
    "causal_transformer": "Causal Transformer",
}
METHOD_COLORS = {
    "digest_pruned": "#2a9d8f", "selected2d": "#4c78a8",
    "doflow": "#f58518", "g_transformer": "#54a24b",
    "g_net": "#e45756", "causal_transformer": "#b279a2",
}


def make_design(state, context, drivers, foods):
    """195-column design: no exposure memory or food-by-state terms."""
    state = np.asarray(state, dtype=float)
    state_logit = s2d.logit(state)
    common = np.r_[1.0, state_logit, np.tanh(state_logit),
                   state_logit[0] * state_logit[1], float(context), drivers]
    foods = np.asarray(foods, dtype=float)
    pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
    blocks = np.concatenate([
        foods,
        np.maximum(foods, 0.0),
        foods * foods,
        foods * float(context),
        foods[:, pair_i] * foods[:, pair_j],
    ], axis=1)
    blocks -= blocks.mean(axis=0, keepdims=True)
    design = np.c_[np.broadcast_to(common, (len(foods), len(common))), blocks]
    if design.shape[1] != 195:
        raise AssertionError(f"Expected 195 design columns, got {design.shape[1]}")
    return design


def fit_population(raw, contexts, actions, ids, foods, ridge):
    rows, targets = [], []
    for patient in ids:
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        for t in range(raw.shape[1] - 1):
            action = int(actions[patient, t + 1])
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods)
            rows.append(design[action])
            targets.append(s2d.logit(raw[patient, t + 1, -2:]))
    x, y = np.asarray(rows), np.asarray(targets)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    x_std = (x - center) / scale
    penalty = np.eye(x_std.shape[1]) * float(ridge)
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(x_std.T @ x_std + penalty, x_std.T @ y)
    residual = y - x_std @ weights
    noise = np.maximum(residual.var(axis=0), 0.03)
    return {"weights": weights, "center": center, "scale": scale,
            "noise": noise, "ridge": float(ridge)}


def predict(raw, contexts, actions, ids, foods, model, patient_lambda):
    n_steps, n_foods = raw.shape[1] - 1, len(foods)
    result = np.empty((len(ids), n_steps, n_foods, 2), dtype=np.float32)
    for row, patient in enumerate(ids):
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        history_x, history_y = [], []
        for t in range(n_steps):
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods)
            x_std = (design - model["center"]) / model["scale"]
            pop_logits = x_std @ model["weights"]
            if history_x:
                fx, fy = np.asarray(history_x), np.asarray(history_y)
                patient_coef = np.linalg.solve(
                    fx.T @ fx + patient_lambda * np.eye(foods.shape[1]), fx.T @ fy)
                patient_logits = foods @ patient_coef
            else:
                patient_logits = np.zeros((n_foods, 2), dtype=float)
            total_logits = pop_logits + patient_logits
            variance = model["noise"][None, :]
            result[row, t] = s2d.sigmoid(
                total_logits / np.sqrt(1.0 + np.pi * variance / 8.0))

            # Add this transition to the patient's fit only after prediction.
            action = int(actions[patient, t + 1])
            history_x.append(foods[action].copy())
            target = s2d.logit(raw[patient, t + 1, -2:])
            history_y.append(target - pop_logits[action])
    return result


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None],
                    np.arange(pred.shape[1])[None, :], actions[ids, 1:]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))


def score(pred, oracle, raw, actions, ids):
    truth = oracle[ids].mean(axis=-1)  # equal-weight GI/MH burden per food
    predicted = pred.mean(axis=-1)
    choice = predicted.argmin(axis=-1)
    chosen_truth = np.take_along_axis(truth, choice[..., None], axis=-1)[..., 0]
    optimum = truth.min(axis=-1)
    oracle_order = np.argsort(truth, axis=-1)
    oracle_best = oracle_order[..., 0]
    top3 = np.argsort(predicted, axis=-1)[..., :3]
    top5 = np.argsort(predicted, axis=-1)[..., :5]
    top3_hit = np.any(top3 == oracle_best[..., None], axis=-1)
    top5_hit = np.any(top5 == oracle_best[..., None], axis=-1)
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return {
        # Match the saved v5 scorer's tie convention for oracle burden.
        "top1": (chosen_truth <= optimum + 1e-8).astype(float),
        "top3": top3_hit.astype(float),
        "top5": top5_hit.astype(float),
        "regret": chosen_truth - optimum,
        "factual_mse": np.mean((factual - target) ** 2, axis=-1),
    }


def mean_metrics(metrics):
    return {name: float(np.mean(value)) for name, value in metrics.items()}


def bootstrap_summary(seed_values, n_boot=10000, seed=50127):
    rng = np.random.default_rng(seed)
    keys = list(seed_values)
    samples = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    summary = {}
    for method in METHOD_LABELS:
        method_summary = {}
        for metric in ("top1", "top3", "top5", "regret", "factual_mse"):
            vals = np.asarray([seed_values[k][method][metric] for k in keys])
            boots = vals[samples].mean(axis=1)
            method_summary[metric] = {
                "mean": float(vals.mean()),
                "ci95": [float(x) for x in np.quantile(boots, [0.025, 0.975])],
            }
        summary[method] = method_summary
    differences = {}
    ref = "digest_pruned"
    for method in METHOD_LABELS:
        if method == ref:
            continue
        differences[method] = {}
        for metric in ("top1", "top3", "top5", "regret", "factual_mse"):
            vals = np.asarray([seed_values[k][ref][metric] - seed_values[k][method][metric]
                               for k in keys])
            boots = vals[samples].mean(axis=1)
            differences[method][metric] = {
                "mean": float(vals.mean()),
                "ci95": [float(x) for x in np.quantile(boots, [0.025, 0.975])],
            }
    return summary, differences


def plot_absolute(summary):
    metrics = [("top1", "Top-1 agreement", True, ".1%"),
               ("top3", "Top-3 inclusion", True, ".1%"),
               ("regret", "Top-1 expected regret", False, ".4f"),
               ("factual_mse", "Factual probability MSE", False, ".4f")]
    methods = list(METHOD_LABELS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (metric, title, _, fmt) in zip(axes.flat, metrics):
        vals = np.asarray([summary[m][metric]["mean"] for m in methods])
        low = np.asarray([summary[m][metric]["ci95"][0] for m in methods])
        high = np.asarray([summary[m][metric]["ci95"][1] for m in methods])
        errors = np.vstack([vals-low, high-vals])
        bars = ax.bar(np.arange(len(methods)), vals, yerr=errors, capsize=3,
                      color=[METHOD_COLORS[m] for m in methods])
        ax.set_title(title); ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods], rotation=24, ha="right")
        ax.grid(axis="y", alpha=.25)
        for bar, val in zip(bars, vals):
            ax.annotate(format(val, fmt), (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle("Ablation-informed GBDT vs. saved v5 model predictions\n"
                 "same 45 cohorts and test splits; seed-cluster 95% intervals")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(OUT / "comparison_metrics.png", dpi=180)
    fig.savefig(OUT / "comparison_metrics.svg")
    plt.close(fig)


def plot_differences(differences):
    methods = list(differences)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ("top1", "regret"),
                                  ("Top-1 agreement difference (pp)",
                                   "Expected regret difference")):
        means, lows, highs = [], [], []
        for method in methods:
            item = differences[method][metric]
            multiplier = 100 if metric == "top1" else 1
            means.append(item["mean"] * multiplier)
            lows.append(item["ci95"][0] * multiplier)
            highs.append(item["ci95"][1] * multiplier)
        y = np.arange(len(methods))
        ax.errorbar(means, y, xerr=[np.asarray(means)-lows,
                                    np.asarray(highs)-means], fmt="o", capsize=4,
                      color="#264653")
        ax.axvline(0, color="black", linewidth=1, alpha=.6)
        ax.set_yticks(y); ax.set_yticklabels([METHOD_LABELS[m] for m in methods])
        ax.set_title(title); ax.grid(axis="x", alpha=.25)
    fig.suptitle("Pruned GBDT minus saved model (paired seed-cluster 95% CI)")
    fig.tight_layout()
    fig.savefig(OUT / "paired_differences.png", dpi=180)
    fig.savefig(OUT / "paired_differences.svg")
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    foods, feature_names = s2d.catalog_features(catalog)
    if foods.shape[1] != 16:
        raise ValueError(f"Expected 16 food descriptors, got {foods.shape[1]}")

    all_metrics = {m: [] for m in METHOD_LABELS}
    by_seed = {seed: {m: {k: [] for k in ("top1", "top3", "top5", "regret", "factual_mse")}
                      for m in METHOD_LABELS} for seed in SEEDS}
    selections, test_predictions = {}, {}

    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            manifest = json.loads((folder / "manifest.json").read_text())
            splits = manifest["splits"]
            train, val, test = (np.asarray(splits[k], dtype=int)
                                for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, contexts, actions = (z[k] for k in ("raw", "contexts", "actions"))
            candidates, cache = [], {}
            for ridge in POP_RIDGES:
                model = fit_population(raw, contexts, actions, train, foods, ridge)
                cache[ridge] = model
                for patient_lambda in PATIENT_LAMBDAS:
                    val_pred = predict(raw, contexts, actions, val, foods, model,
                                       patient_lambda)
                    candidates.append({
                        "population_ridge": ridge,
                        "patient_lambda": patient_lambda,
                        "validation_factual_mse": factual_mse(val_pred, raw, actions, val),
                    })
            chosen = min(candidates, key=lambda x: (x["validation_factual_mse"],
                                                    POP_RIDGES.index(x["population_ridge"]),
                                                    PATIENT_LAMBDAS.index(x["patient_lambda"])))
            model = cache[chosen["population_ridge"]]
            new_pred = predict(raw, contexts, actions, test, foods, model,
                               chosen["patient_lambda"])
            test_predictions[cohort] = new_pred
            selections[cohort] = {"selected": chosen, "grid": candidates,
                                  "test_patient_ids": test.tolist(),
                                  "feature_count": 195,
                                  "patient_method": "prefix online ridge; factual outcomes only"}

    # Freeze all new predictions before opening any oracle files.
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for cohort, pred in test_predictions.items():
        np.savez_compressed(pred_dir / f"{cohort}.npz", selected2d_pruned=pred,
                            patient_ids=np.asarray(selections[cohort]["test_patient_ids"]))
    (OUT / "frozen_selection.json").write_text(json.dumps({
        "dataset": str(DATA.relative_to(ROOT)),
        "reference_predictions": str(REFERENCE.relative_to(ROOT)),
        "selection": "Factual validation probability MSE only; no oracle data used.",
        "cohorts": selections,
        "model_changes": ["removed two exposure-memory features and food-by-memory interactions",
                          "removed food-by-state and FODMAP-by-state interactions",
                          "retained named food descriptors, nonlinear/pairwise terms, context interactions, baseline drivers, FODMAP features, and online-ridge patient adaptation"],
    }, indent=2) + "\n")

    # Read each oracle once; score the new model and archived predictions together.
    cohort_metrics = {}
    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"], z["actions"]
            test = np.asarray(selections[cohort]["test_patient_ids"], dtype=int)
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"]
            with np.load(REFERENCE / "predictions" / f"{cohort}.npz") as z:
                if not np.array_equal(z["patient_ids"], test):
                    raise ValueError(f"Saved baseline split mismatch for {cohort}")
                saved = {name: z[name] for name in
                         ("selected2d", "doflow", "g_transformer", "g_net", "causal_transformer")}
            predictions = {"digest_pruned": test_predictions[cohort], **saved}
            cohort_metrics[cohort] = {}
            for method, pred in predictions.items():
                scored = score(pred, oracle, raw, actions, test)
                means = mean_metrics(scored)
                cohort_metrics[cohort][method] = means
                for metric, value in means.items():
                    by_seed[seed][method][metric].append(value)
                    all_metrics[method].append(value)

    seed_values = {seed: {method: {metric: float(np.mean(by_seed[seed][method][metric]))
                                   for metric in by_seed[seed][method]}
                          for method in METHOD_LABELS} for seed in SEEDS}
    summary, differences = bootstrap_summary(seed_values)
    report = {
        "status": "Development comparison on previously examined cohorts; not independent confirmation.",
        "cohort_count": 45, "seed_clusters": list(SEEDS), "scenarios": list(SCENARIOS),
        "patients_per_cohort_test": 15, "test_decisions": 19575,
        "selection": "Per-cohort factual validation probability MSE only; population ridge and online-ridge penalty selected jointly.",
        "candidate_architecture": [
            "Removed exposure-memory summaries and food-by-memory interactions.",
            "Removed food-by-state and FODMAP-by-state interactions.",
            "Retained baseline drivers, 16 food descriptors including FODMAP, nonlinear and pairwise terms, food-by-context terms, and online-ridge personalization.",
        ],
        "absolute_metrics_seed_cluster_bootstrap": summary,
        "paired_differences_pruned_minus_saved_model_seed_cluster_bootstrap": differences,
        "per_cohort_metrics": cohort_metrics,
        "per_seed_cluster_metrics": seed_values,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_absolute(summary)
    plot_differences(differences)
    write_readme(summary, differences)
    print(f"Wrote comparison to {OUT}")


def write_readme(summary, differences):
    rows = []
    for method, label in METHOD_LABELS.items():
        vals = summary[method]
        def show(metric, percent=False):
            mean = vals[metric]["mean"] * (100 if percent else 1)
            ci = [x * (100 if percent else 1) for x in vals[metric]["ci95"]]
            return f"{mean:.2f}% [{ci[0]:.2f}, {ci[1]:.2f}]" if percent else f"{mean:.6f} [{ci[0]:.6f}, {ci[1]:.6f}]"
        rows.append(f"| {label} | {show('top1', True)} | {show('top3', True)} | {show('top5', True)} | {show('regret')} | {show('factual_mse')} |")
    paired = []
    for method, label in METHOD_LABELS.items():
        if method == "digest_pruned":
            continue
        t1 = differences[method]["top1"]
        reg = differences[method]["regret"]
        paired.append(f"| Pruned GBDT $-$ {label} | {100*t1['mean']:+.2f} pp [{100*t1['ci95'][0]:+.2f}, {100*t1['ci95'][1]:+.2f}] | {reg['mean']:+.6f} [{reg['ci95'][0]:+.6f}, {reg['ci95'][1]:+.6f}] |")
    content = """# Ablation-informed Selected 2D v5 comparison

This is a development comparison on the same 45 v5 cohorts and patient splits as `single_step_results`: seeds 303101–303115 in each of the No Predictive, Weak, and Moderate scenarios; 15 test patients per cohort. The cohorts have already been examined, so this is not independent confirmation.

The new GBDT candidate removes exposure memory and food-by-memory terms, and removes food-by-state and FODMAP-by-state interactions. It retains baseline drivers, the 16 food descriptors including FODMAP components, positive-part/squared/pairwise food terms, food-by-context terms, and online-ridge patient adaptation. Online ridge was used because its examined v5 ablation was competitive with and better than the EKF variant on several metrics. This is an ablation-informed candidate, not a claim that every retained block is independently beneficial.

For each cohort, the new population ridge penalty `{10, 100}` and online-ridge patient penalty `{1, 10, 100, 1000}` were selected by factual validation probability MSE only. All candidate predictions were saved before oracle files were read. Existing DoFlow, G-Transformer, G-Net, Causal Transformer, and original Selected 2D predictions were reused; those models were not rerun. Intervals use paired bootstrap resampling of the 15 seed clusters, with the three scenarios kept together.

## Results

| Model | Top-1 | Top-3 inclusion | Top-5 inclusion | Expected regret | Factual MSE |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + """

## Pruned GBDT paired differences

Positive agreement differences favor the pruned GBDT. Negative regret differences favor the pruned GBDT.

| Contrast | Top-1 difference (95% CI) | Regret difference (95% CI) |
|---|---:|---:|
""" + "\n".join(paired) + """

## Figures

![Metrics with seed-cluster intervals](comparison_metrics.png)

![Paired top-1 and regret differences](paired_differences.png)

Configuration grids, selected settings, per-cohort and per-seed metrics, and prediction files are in `frozen_selection.json`, `report.json`, and `predictions/`.
"""
    (OUT / "README.md").write_text(content)


if __name__ == "__main__":
    run()
