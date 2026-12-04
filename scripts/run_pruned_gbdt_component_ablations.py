#!/usr/bin/env python3
"""Refit component ablations of Pruned GBDT on the saved v5 development splits.

All model selection uses factual validation MSE. Test predictions are frozen
before any cohort oracle is read. Results are post-selection development
diagnostics because these seeds have already been examined.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import pruned_digest_nutrition_fodmap_v5 as model

BASE = ROOT / "comparisons/food_recommendation_augmented"
DATA = BASE / "dataset_nutrition_fodmap_v5"
PRUNED_REF = BASE / "results_nutrition_fodmap_v5/gbdt_pruned_components_comparison"
OUT = BASE / "results_nutrition_fodmap_v5/gbdt_ablations/pruned_gbdt_component_ablations"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
RIDGES = (10.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
VARIANTS = (
    "pruned_digest",
    "no_patient_personalization",
    "no_food_context",
    "linear_food_only",
    "no_positive_part",
    "no_squared_food_terms",
    "no_pairwise_food_terms",
    "no_fodmap_features",
    "no_baseline_drivers",
)
LABELS = {
    "pruned_digest": "Pruned GBDT (full)",
    "no_patient_personalization": "No patient personalization",
    "no_food_context": "No food × context",
    "linear_food_only": "Linear food terms only",
    "no_positive_part": "No positive-part terms",
    "no_squared_food_terms": "No squared food terms",
    "no_pairwise_food_terms": "No pairwise food terms",
    "no_fodmap_features": "No FODMAP features",
    "no_baseline_drivers": "No baseline drivers",
}
COLORS = {
    "pruned_digest": "#2a9d8f", "no_patient_personalization": "#f58518",
    "no_food_context": "#72b7b2", "linear_food_only": "#54a24b",
    "no_positive_part": "#e45756", "no_squared_food_terms": "#b279a2",
    "no_pairwise_food_terms": "#9d755d", "no_fodmap_features": "#ff9da6",
    "no_baseline_drivers": "#79706e",
}
METRICS = ("top1_agreement", "top3_inclusion", "top5_inclusion", "top1_regret", "factual_mse")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cohort(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = (z[k].copy() for k in ("raw", "contexts", "actions"))
    return folder, manifest, raw, contexts, actions


def make_design(state, context, drivers, foods, variant):
    """Build Pruned GBDT's 195-column basis with a named block ablated."""
    foods = np.asarray(foods, dtype=float)
    state_logit = model.logit(state)
    common = [1.0, *state_logit, *np.tanh(state_logit),
              state_logit[0] * state_logit[1], float(context)]
    if variant != "no_baseline_drivers":
        common.extend(np.asarray(drivers, dtype=float).tolist())

    blocks = [foods]
    if variant not in ("linear_food_only", "no_positive_part"):
        blocks.append(np.maximum(foods, 0.0))
    if variant not in ("linear_food_only", "no_squared_food_terms"):
        blocks.append(foods * foods)
    if variant not in ("linear_food_only", "no_food_context"):
        blocks.append(foods * float(context))
    if variant not in ("linear_food_only", "no_pairwise_food_terms"):
        ii, jj = np.triu_indices(foods.shape[1], 1)
        blocks.append(foods[:, ii] * foods[:, jj])
    food_block = np.concatenate(blocks, axis=1)
    food_block -= food_block.mean(axis=0, keepdims=True)
    return np.c_[np.broadcast_to(np.asarray(common), (len(foods), len(common))), food_block]


def patient_foods(foods, variant):
    return foods[:, :9] if variant == "no_fodmap_features" else foods


def build_rows(raw, contexts, actions, ids, foods, variant):
    rows, targets = [], []
    for patient in ids:
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        for t in range(raw.shape[1] - 1):
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods, variant)
            rows.append(design[int(actions[patient, t + 1])])
            targets.append(model.logit(raw[patient, t + 1, -2:]))
    return np.asarray(rows), np.asarray(targets)


def fit_population(raw, contexts, actions, train, foods, ridge, variant):
    x, y = build_rows(raw, contexts, actions, train, foods, variant)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    xs = (x - center) / scale
    penalty = np.eye(xs.shape[1]) * float(ridge)
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(xs.T @ xs + penalty, xs.T @ y)
    residual = y - xs @ weights
    noise = np.maximum(residual.var(axis=0), 0.03)
    return {"center": center, "scale": scale, "weights": weights,
            "noise": noise, "ridge": float(ridge), "feature_count": int(xs.shape[1])}


def predict(raw, contexts, actions, ids, foods, model_fit, variant, patient_lambda=10.0):
    nsteps = raw.shape[1] - 1
    response_foods = patient_foods(foods, variant)
    output = np.empty((len(ids), nsteps, len(foods), 2), dtype=np.float32)
    for row, patient in enumerate(ids):
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        history_x, history_y = [], []
        for t in range(nsteps):
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods, variant)
            standardized = (design - model_fit["center"]) / model_fit["scale"]
            pop_logits = standardized @ model_fit["weights"]
            if variant != "no_patient_personalization" and history_x:
                fx, fy = np.asarray(history_x), np.asarray(history_y)
                coef = np.linalg.solve(fx.T @ fx + patient_lambda * np.eye(response_foods.shape[1]),
                                       fx.T @ fy)
                correction = response_foods @ coef
            else:
                correction = np.zeros((len(foods), 2))
            output[row, t] = model.sigmoid(
                (pop_logits + correction) / np.sqrt(1.0 + np.pi * model_fit["noise"][None, :] / 8.0))
            action = int(actions[patient, t + 1])
            if variant != "no_patient_personalization":
                history_x.append(response_foods[action].copy())
                observed = model.logit(raw[patient, t + 1, -2:])
                history_y.append(observed - pop_logits[action])
    return output


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))


def score(pred, oracle, raw, actions, ids):
    truth = oracle.mean(axis=-1)
    burden = pred.mean(axis=-1)
    choice = burden.argmin(axis=-1)
    chosen = np.take_along_axis(truth, choice[..., None], axis=-1)[..., 0]
    best = truth.min(axis=-1)
    oracle_best = truth.argmin(axis=-1)
    order = np.argsort(burden, axis=-1)
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return {
        "top1_agreement": (chosen <= best + 1e-8).astype(float),
        "top3_inclusion": np.any(order[..., :3] == oracle_best[..., None], axis=-1).astype(float),
        "top5_inclusion": np.any(order[..., :5] == oracle_best[..., None], axis=-1).astype(float),
        "top1_regret": chosen - best,
        "factual_mse": np.mean((factual - target) ** 2, axis=-1),
    }


def cluster_boot(values, rng, draws=20000):
    v = np.asarray(values, dtype=float)
    sampled = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    return [float(x) for x in np.quantile(sampled, [0.025, 0.975])]


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(exist_ok=True)
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    foods, feature_names = model.catalog_features(catalog)
    cohorts = [f"{sc}_{seed}" for sc in SCENARIOS for seed in SEEDS]
    full_frozen = json.loads((PRUNED_REF / "frozen_selection.json").read_text())
    protocol = {
        "status": "Post-selection development ablations on previously examined v5 cohorts; not independent confirmation.",
        "base_architecture": "Pruned GBDT with online ridge; retained no exposure memory and no food-by-state interactions.",
        "cohorts": cohorts,
        "split_protocol": "Reuse the exact train/validation/test patient indices from each v5 cohort manifest; verify test IDs against the saved Pruned GBDT run.",
        "selection": "For each variant and cohort, select population ridge from {10, 100} and, when personalization is enabled, online-ridge lambda from {1, 10, 100, 1000}, using validation factual probability MSE averaged across GI and MH. No oracle values are used for fitting or selection.",
        "ablations": {k: LABELS[k] for k in VARIANTS if k != "pruned_digest"},
        "primary_features": feature_names,
        "oracle_protocol": "Freeze and hash every cohort's predictions before scoring; read each cohort oracle once after all predictions are frozen.",
        "outputs": "Cohort predictions, exact selection settings, per-cohort/per-seed metrics, aggregate intervals, and prediction shifts relative to Pruned GBDT are saved in this folder.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    per_cohort, selections, sensitivity_by_seed = [], {}, {}
    frozen = {"cohorts": {}, "score_opened": False}

    # Fit, tune, and freeze all candidate predictions before opening any oracle.
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions = load_cohort(key)
            splits = manifest["splits"]
            train, val, test = (np.asarray(splits[k], dtype=int) for k in ("train", "validation", "test"))
            saved = full_frozen["cohorts"][key]
            if not np.array_equal(test, np.asarray(saved["test_patient_ids"], dtype=int)):
                raise RuntimeError(f"Saved Pruned GBDT test IDs mismatch for {key}")
            full_path = PRUNED_REF / "predictions" / f"{key}.npz"
            with np.load(full_path, allow_pickle=False) as z:
                full_pred = z["selected2d_pruned"].copy()
                full_ids = z["patient_ids"].astype(int)
            if not np.array_equal(test, full_ids):
                raise RuntimeError(f"Pruned prediction file test IDs mismatch for {key}")
            preds = {"pruned_digest": full_pred}
            cohort_meta = {"test_patient_ids": test.tolist(),
                           "source_pruned_prediction_sha256": sha256(full_path),
                           "variants": {}}

            for variant in VARIANTS[1:]:
                vf = foods[:, :9] if variant == "no_fodmap_features" else foods
                use_patient = variant != "no_patient_personalization"
                grid = [(r, lam) for r in RIDGES for lam in PATIENT_LAMBDAS] if use_patient else [(r, None) for r in RIDGES]
                cache, records = {}, []
                for ridge, lam in grid:
                    if ridge not in cache:
                        cache[ridge] = fit_population(raw, contexts, actions, train, vf, ridge, variant)
                    vp = predict(raw, contexts, actions, val, vf, cache[ridge], variant,
                                 patient_lambda=lam if lam is not None else 10.0)
                    records.append({"population_ridge": ridge, "patient_lambda": lam,
                                    "validation_factual_mse": factual_mse(vp, raw, actions, val)})
                winner = min(range(len(records)), key=lambda idx: (records[idx]["validation_factual_mse"], idx))
                selected = records[winner]
                chosen_model = cache[selected["population_ridge"]]
                preds[variant] = predict(raw, contexts, actions, test, vf, chosen_model, variant,
                                         patient_lambda=selected["patient_lambda"] or 10.0)
                cohort_meta["variants"][variant] = {
                    "selected": selected, "validation_grid": records,
                    "population_feature_count": chosen_model["feature_count"],
                    "patient_descriptor_count": int(vf.shape[1]),
                }

            archive = pred_dir / f"{key}.npz"
            np.savez_compressed(archive, patient_ids=test, **preds)
            cohort_meta["prediction_path"] = str(archive.relative_to(ROOT))
            cohort_meta["prediction_sha256"] = sha256(archive)
            cohort_meta["observed_sha256"] = sha256(folder / "observed.npz")
            frozen["cohorts"][key] = cohort_meta
            selections[key] = {"scenario": scenario, "seed": seed,
                               "test_patients": int(len(test)),
                               "variants": cohort_meta["variants"]}
            print("FROZEN", key, flush=True)

    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    (OUT / "selected_settings.json").write_text(json.dumps(selections, indent=2) + "\n")

    # One oracle open per cohort after the prediction archives are complete.
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions = load_cohort(key)
            ids = np.asarray(frozen["cohorts"][key]["test_patient_ids"], dtype=int)
            with np.load(folder / "oracle.npz", allow_pickle=False) as z:
                oracle = z["means"][ids].copy()
            with np.load(pred_dir / f"{key}.npz", allow_pickle=False) as z:
                arrays = {name: z[name].copy() for name in VARIANTS}
            for variant, pred in arrays.items():
                scores = score(pred, oracle, raw, actions, ids)
                record = {"cohort": key, "scenario": scenario, "seed": seed, "variant": variant}
                record.update({m: float(np.mean(x)) for m, x in scores.items()})
                per_cohort.append(record)
                if variant == "pruned_digest":
                    continue
                delta = pred.astype(float) - arrays["pruned_digest"].astype(float)
                shift = np.abs(delta).mean(axis=(0, 1, 2)) * 100
                burden_shift = np.abs(delta.mean(axis=-1)).mean() * 100
                choice_ref = arrays["pruned_digest"].mean(axis=-1).argmin(axis=-1)
                choice_alt = pred.mean(axis=-1).argmin(axis=-1)
                entry = {"mean_abs_gi_probability_shift_pp": float(shift[0]),
                         "mean_abs_mh_probability_shift_pp": float(shift[1]),
                         "mean_abs_equal_weight_burden_shift_pp": float(burden_shift),
                         "recommendation_switch_rate_pct": float(np.mean(choice_ref != choice_alt) * 100)}
                sensitivity_by_seed.setdefault(seed, {}).setdefault(variant, []).append(entry)
            print("SCORED", key, flush=True)
    frozen["score_opened"] = True
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")

    write_csv(OUT / "per_cohort_metrics.csv", per_cohort)
    cluster_rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            rs = [r for r in per_cohort if r["variant"] == variant and r["seed"] == seed]
            rec = {"variant": variant, "seed": seed}
            rec.update({m: float(np.mean([r[m] for r in rs])) for m in METRICS})
            cluster_rows.append(rec)
    write_csv(OUT / "per_seed_cluster_metrics.csv", cluster_rows)
    rng = np.random.default_rng(20261029)
    aggregate = {}
    for variant in VARIANTS:
        rr = [r for r in cluster_rows if r["variant"] == variant]
        aggregate[variant] = {}
        for metric in METRICS:
            vals = [r[metric] for r in rr]
            aggregate[variant][metric] = {"mean": float(np.mean(vals)), "ci95": cluster_boot(vals, rng)}
    sensitivity = {}
    for variant in VARIANTS[1:]:
        sensitivity[variant] = {}
        for metric in next(iter(sensitivity_by_seed.values()))[variant][0]:
            vals = [float(np.mean([r[metric] for r in sensitivity_by_seed[s][variant]])) for s in SEEDS]
            sensitivity[variant][metric] = {"mean": float(np.mean(vals)), "ci95": cluster_boot(vals, rng)}
    summary = {"status": "Post-selection development analysis on the 45 examined v5 cohorts.",
               "n_seed_clusters": len(SEEDS), "n_cohorts": len(cohorts),
               "test_patients": 675, "test_decisions": 19575,
               "aggregate_seed_cluster": aggregate,
               "paired_sensitivity_vs_pruned_digest": sensitivity,
               "per_cohort": per_cohort}
    (OUT / "report.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Overall metric overview and compact prediction-sensitivity plot.
    plot_order = list(VARIANTS)
    fig, axes = plt.subplots(1, 5, figsize=(24, 6))
    metric_specs = (("top1_agreement", "Top-1 agreement (%)", 100),
                    ("top3_inclusion", "Top-3 inclusion (%)", 100),
                    ("top5_inclusion", "Top-5 inclusion (%)", 100),
                    ("top1_regret", "Top-1 regret", 1),
                    ("factual_mse", "Factual MSE", 1))
    for ax, (metric, title, scale) in zip(axes, metric_specs):
        vals = np.asarray([aggregate[k][metric]["mean"] * scale for k in plot_order])
        lows = np.asarray([(aggregate[k][metric]["mean"] - aggregate[k][metric]["ci95"][0]) * scale for k in plot_order])
        highs = np.asarray([(aggregate[k][metric]["ci95"][1] - aggregate[k][metric]["mean"]) * scale for k in plot_order])
        bars = ax.bar(range(len(plot_order)), vals, color=[COLORS[k] for k in plot_order],
                      yerr=[lows, highs], capsize=3)
        ax.set_title(title); ax.set_xticks(range(len(plot_order)))
        ax.set_xticklabels([LABELS[k] for k in plot_order], rotation=68, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=.25)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                    f"{val:.1f}" if scale == 100 else f"{val:.4f}", ha="center", va="bottom", fontsize=6)
    fig.suptitle("Pruned GBDT component ablations (examined v5 development cohorts)")
    fig.tight_layout(); fig.savefig(OUT / "ablation_metrics.png", dpi=180); fig.savefig(OUT / "ablation_metrics.svg"); plt.close(fig)

    shifts = ("mean_abs_gi_probability_shift_pp", "mean_abs_mh_probability_shift_pp",
              "mean_abs_equal_weight_burden_shift_pp")
    shift_labels = ("GI probability", "MH probability", "Equal-weight burden")
    variants = VARIANTS[1:]
    fig, ax = plt.subplots(figsize=(11, 6.3))
    yy = np.arange(len(variants)); offsets = (-.20, 0, .20)
    for offset, metric, label in zip(offsets, shifts, shift_labels):
        xs = np.asarray([sensitivity[k][metric]["mean"] for k in variants])
        err = np.asarray([[sensitivity[k][metric]["mean"] - sensitivity[k][metric]["ci95"][0] for k in variants],
                          [sensitivity[k][metric]["ci95"][1] - sensitivity[k][metric]["mean"] for k in variants]])
        ax.errorbar(xs, yy + offset, xerr=err, fmt="o", capsize=3, label=label)
    ax.set_yticks(yy, [LABELS[k] for k in variants]); ax.invert_yaxis()
    ax.set_xlabel("Mean absolute change across candidate predictions (percentage points)")
    ax.set_title("How refitted Pruned GBDT ablations change candidate predictions")
    ax.grid(axis="x", alpha=.25); ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "prediction_shift_by_ablation.png", dpi=180); fig.savefig(OUT / "prediction_shift_by_ablation.svg"); plt.close(fig)

    lines = ["# Pruned GBDT component ablations", "",
             "Refitted development ablations of Pruned GBDT (online ridge) on the same 45 v5 development cohorts and test patient splits. These seeds were previously examined; results are post-selection development evidence, not independent confirmation.", "",
             "Each variant reselects the population ridge penalty and, when applicable, online-ridge penalty using factual validation probability MSE only. Test predictions are frozen and hashed before the oracle is opened; each cohort oracle is read once for scoring. The full Pruned GBDT prediction is reused from the matching saved pruned comparison after verifying test patient IDs.", "",
             "## Variants", "",
             "- **No patient personalization:** same pruned population model, no patient residual correction.",
             "- **No food × context:** removes candidate food-by-context terms while retaining scalar context.",
             "- **Linear food terms only:** removes positive-part, squared, food-by-context, and pairwise food terms.",
             "- **No positive-part terms:** removes the elementwise positive-part food block.",
             "- **No squared food terms:** removes the elementwise squared food block.",
             "- **No pairwise food terms:** removes all pairwise products of distinct descriptors.",
             "- **No FODMAP features:** removes the seven FODMAP descriptors from both population and patient-response features.",
             "- **No baseline drivers:** removes the four static baseline predictors.", "",
             "The pruned architecture already excludes exposure memory and food-by-state interactions, so those are not ablated here.", "",
             "## Charts", "",
             "![Pruned GBDT component ablation metrics](ablation_metrics.png)", "",
             "![Prediction sensitivity relative to Pruned GBDT](prediction_shift_by_ablation.png)", "",
             "Top-3/top-5 inclusion means the oracle-best food is among the model's three/five lowest predicted-burden candidates. Error bars are 95% percentile bootstrap intervals over 15 seed clusters, keeping scenarios paired. Sensitivity values are mean absolute changes in candidate probability predictions relative to full Pruned GBDT; they are not feature attributions or causal effects.", "",
             "Per-cohort predictions are in `predictions/`; validation selections and hashes are in `frozen_selection.json`; metric summaries and sensitivity intervals are in `report.json`.", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    print(f"Completed Pruned GBDT component ablations in {OUT}", flush=True)


if __name__ == "__main__":
    main()
