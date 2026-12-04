#!/usr/bin/env python3
"""Development ablations of Selected 2D on the saved nutrition/FODMAP v5 seeds.

Fit and validation selection use factual observations only. The oracle is
opened once per cohort only after all ablation predictions have been saved.
These cohorts are already examined development data, not confirmation data.
"""
from __future__ import annotations

import argparse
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
from digest.synthetic import selected2d_nutrition_fodmap_v5 as s2d

HERE = ROOT / "comparisons/food_recommendation_augmented"
DEFAULT_DATA = HERE / "dataset_nutrition_fodmap_v5"
DEFAULT_REFERENCE = HERE / "results_nutrition_fodmap_v5/single_step_results"
DEFAULT_OUT = HERE / "results_nutrition_fodmap_v5/gbdt_ablations"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
DECAYS = (0.45, 0.70)
RIDGES = (10.0, 100.0)
PRIOR_VARS = (0.01, 0.05, 0.20, 0.50)
RIDGE_PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
ABLATIONS = (
    "no_ekf",
    "online_ridge",
    "no_food_state",
    "linear_food",
    "no_exposure_memory",
    "no_fodmap",
)
LABELS = {
    "full_selected2d": "Selected 2D (full)",
    "no_ekf": "No EKF / personalization",
    "online_ridge": "Online ridge instead of EKF",
    "no_food_state": "No food × state interactions",
    "linear_food": "Linear food-response features only",
    "no_exposure_memory": "No exposure memory",
    "no_fodmap": "No FODMAP features",
}
COLORS = {
    "full_selected2d": "#4c78a8", "no_ekf": "#f58518",
    "online_ridge": "#e45756", "no_food_state": "#72b7b2",
    "linear_food": "#54a24b", "no_exposure_memory": "#b279a2",
    "no_fodmap": "#9d755d",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def design_all(state, context, drivers, memory, foods, variant):
    """Selected 2D design with only the requested block switches."""
    state = np.asarray(state, dtype=float)
    foods = np.asarray(foods, dtype=float)
    memory = np.asarray(memory, dtype=float)
    state_logit = s2d.logit(state)
    common = [1.0, *state_logit, *np.tanh(state_logit),
              state_logit[0] * state_logit[1], float(context)]
    if variant != "no_exposure_memory":
        common.extend(memory.tolist())
    common.extend(np.asarray(drivers, dtype=float).tolist())
    common = np.asarray(common, dtype=float)

    blocks = [foods]
    if variant != "linear_food":
        blocks.extend([np.maximum(foods, 0.0), foods * foods])
        if variant != "no_food_state":
            centered_state = state - 0.5
            blocks.append((foods[:, :, None] * centered_state[None, None, :])
                          .reshape(len(foods), -1))
        blocks.append(foods * float(context))
        if variant != "no_exposure_memory":
            blocks.append((foods[:, :, None] * memory[None, None, :])
                          .reshape(len(foods), -1))
        pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
        if len(pair_i):
            blocks.append(foods[:, pair_i] * foods[:, pair_j])
        if variant != "no_food_state" and foods.shape[1] > 9:
            fodmap = foods[:, 9:]
            centered_state = state - 0.5
            blocks.append((fodmap[:, :, None] * centered_state[None, None, :])
                          .reshape(len(foods), -1))
    food_block = np.concatenate(blocks, axis=1)
    food_block -= food_block.mean(axis=0, keepdims=True)
    return np.c_[np.broadcast_to(common, (len(foods), len(common))), food_block]


def update_memory(memory, food, decay, variant):
    if variant == "no_exposure_memory":
        return memory
    summaries = [float(np.mean(food[:min(9, len(food))]))]
    if variant != "no_fodmap" and len(food) > 9:
        summaries.append(float(np.mean(food[9:])))
    summary = np.asarray(summaries)
    return decay * memory + (1.0 - decay) * summary


def rows(raw, contexts, actions, ids, foods, decay, variant):
    x_rows, targets = [], []
    mem_width = 0 if variant == "no_exposure_memory" else (
        1 if variant == "no_fodmap" else 2)
    for patient in ids:
        memory = np.zeros(mem_width)
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        for t in range(raw.shape[1] - 1):
            action = int(actions[patient, t + 1])
            design = design_all(raw[patient, t, -2:], contexts[patient, t, 0],
                                drivers, memory, foods, variant)
            x_rows.append(design[action])
            targets.append(s2d.logit(raw[patient, t + 1, -2:]))
            memory = update_memory(memory, foods[action], decay, variant)
    return np.asarray(x_rows), np.asarray(targets)


def fit_population(raw, contexts, actions, train, foods, decay, ridge, variant):
    x, y = rows(raw, contexts, actions, train, foods, decay, variant)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    z = (x - center) / scale
    penalty = np.eye(z.shape[1]) * ridge
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    residual = y - z @ weights
    noise = np.maximum(residual.var(axis=0), 0.03)
    return {"weights": weights, "center": center, "scale": scale,
            "noise": noise, "decay": float(decay), "ridge": float(ridge),
            "train_rows": int(len(y))}


def predict_patient(raw, contexts, actions, patient, foods, model, variant,
                    prior_var=0.0, method="ekf", patient_lambda=1.0):
    n_steps, n_foods, n_response = raw.shape[1] - 1, len(foods), foods.shape[1]
    pred = np.empty((n_steps, n_foods, 2), dtype=float)
    mem_width = 0 if variant == "no_exposure_memory" else (
        1 if variant == "no_fodmap" else 2)
    memory = np.zeros(mem_width)
    means = np.zeros((2, n_response), dtype=float)
    covs = [np.eye(n_response) * prior_var for _ in range(2)]
    ridge_x, ridge_y = [], []
    drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
    for t in range(n_steps):
        design = design_all(raw[patient, t, -2:], contexts[patient, t, 0],
                            drivers, memory, foods, variant)
        z = (design - model["center"]) / model["scale"]
        population_logits = z @ model["weights"]
        if method == "ridge" and ridge_x:
            bx = np.asarray(ridge_x)
            by = np.asarray(ridge_y)
            beta = np.linalg.solve(bx.T @ bx + patient_lambda * np.eye(n_response),
                                   bx.T @ by)
        else:
            beta = None
        for h in range(2):
            if method == "ekf":
                patient_logits = foods @ means[h]
                patient_var = np.einsum("fi,ij,fj->f", foods, covs[h], foods)
            elif method == "ridge" and beta is not None:
                patient_logits = foods @ beta[:, h]
                patient_var = 0.0
            else:
                patient_logits = 0.0
                patient_var = 0.0
            total_var = model["noise"][h] + np.maximum(patient_var, 0.0)
            pred[t, :, h] = s2d.sigmoid(
                (population_logits[:, h] + patient_logits) /
                np.sqrt(1.0 + np.pi * total_var / 8.0))

        # Update only after all candidate predictions for this decision exist.
        action = int(actions[patient, t + 1])
        target = s2d.logit(raw[patient, t + 1, -2:])
        b = foods[action]
        if method == "ekf":
            for h in range(2):
                obs_var = max(float(model["noise"][h]), 0.03)
                prior_cov = covs[h]
                innovation_var = obs_var + b @ prior_cov @ b
                gain = prior_cov @ b / max(innovation_var, 1e-9)
                means[h] += gain * (target[h] - population_logits[action, h]
                                    - b @ means[h])
                covs[h] = prior_cov - np.outer(gain, b @ prior_cov)
                covs[h] = 0.5 * (covs[h] + covs[h].T)
        elif method == "ridge":
            ridge_x.append(b.copy())
            ridge_y.append(target - population_logits[action])
        memory = update_memory(memory, b, model["decay"], variant)
    return pred


def predict(raw, contexts, actions, ids, foods, model, variant,
            prior_var=0.0, method="ekf", patient_lambda=1.0):
    return np.asarray([
        predict_patient(raw, contexts, actions, int(p), foods, model, variant,
                        prior_var, method, patient_lambda) for p in ids
    ])


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None],
                   np.arange(pred.shape[1])[None, :], actions[ids, 1:]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))


def score_one(pred, oracle, raw, actions, ids):
    truth = oracle.mean(axis=-1)
    predicted = pred.mean(axis=-1)
    chosen_food = predicted.argmin(axis=-1)
    chosen = np.take_along_axis(truth, chosen_food[..., None], axis=-1)[..., 0]
    optimum = truth.min(axis=-1)
    pred_top3 = np.argsort(predicted, axis=-1)[..., :3]
    pred_top5 = np.argsort(predicted, axis=-1)[..., :5]
    true_top3 = np.argsort(truth, axis=-1)[..., :3]
    top3_hit = np.any(pred_top3 == true_top3[..., :1], axis=-1)
    overlap = np.sum(np.any(pred_top3[..., :, None] == true_top3[..., None, :], axis=-1), axis=-1) / 3.0
    top5_hit = np.any(pred_top5 == true_top3[..., :1], axis=-1)
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return {
        "top1_agreement": (chosen <= optimum + 1e-8).astype(float),
        "top1_regret": chosen - optimum,
        "top3_inclusion": top3_hit.astype(float),
        "top3_overlap": overlap,
        "top5_inclusion": top5_hit.astype(float),
        "factual_mse": ((factual - target) ** 2).mean(axis=-1),
    }


def bootstrap_ci(values, rng, n_boot=10000):
    values = np.asarray(values, dtype=float)
    n = len(values)
    draw = rng.integers(0, n, size=(n_boot, n))
    means = values[draw].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def run(data_dir, reference_dir, output_dir):
    data_dir, reference_dir, output_dir = map(Path, (data_dir, reference_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    catalog = json.loads((data_dir / "food_catalog.json").read_text())
    foods, response_names = s2d.catalog_features(catalog)
    expected_cohorts = [f"{scenario}_{seed}" for scenario in SCENARIOS for seed in SEEDS]
    selections = {"cohorts": {}, "score_opened": False,
                  "reference_predictions": str(reference_dir)}
    protocol = {
        "status": "Development ablation on previously examined v5 seeds; not independent confirmation.",
        "dataset": str(data_dir.relative_to(ROOT)),
        "reference_run": str(reference_dir.relative_to(ROOT)),
        "cohorts": expected_cohorts,
        "splits": "Reuse each existing manifest's exact 70/15/15 patient-disjoint split; 15 test patients per cohort.",
        "selection": "Factual next-outcome probability MSE on validation patients only; no oracle or counterfactual outcomes used in fitting/selection.",
        "full_model_reference": "Saved Selected 2D predictions from the existing v5 single-step run.",
        "ablations": {
        "no_ekf": "Refit the population model on training patients and select decay/ridge by factual validation MSE with the patient filter disabled.",
            "online_ridge": "Replace EKF by prefix-only ridge regression on factual residuals; choose population decay/ridge and patient lambda from fixed grids using validation MSE.",
            "no_food_state": "Drop food-by-current-state and FODMAP-by-current-state feature blocks; retain all other population terms and the 16-direction patient filter.",
            "linear_food": "Retain only raw linear food descriptors in the food-dependent population block; retain food-invariant state/context/memory terms and the 16-direction patient filter.",
            "no_exposure_memory": "Drop both memory summaries and all food-by-memory terms; decay is fixed at 0.45 as inactive; select ridge and patient prior variance on validation.",
            "no_fodmap": "Drop all seven explicit FODMAP components from food/population/filter features and remove the FODMAP memory summary; retain nine non-FODMAP descriptors.",
        },
        "common_grid": {"decay": list(DECAYS), "population_ridge": list(RIDGES),
                         "patient_prior_variance": list(PRIOR_VARS)},
        "online_ridge_patient_lambda": list(RIDGE_PATIENT_LAMBDAS),
        "patient_ridge_selection": "For each decay/population-ridge/lambda candidate, online ridge predictions are made before each update; factual validation MSE selects the candidate.",
        "metric_direction": "Agreement/inclusion higher is better; regret/MSE lower is better.",
        "inference": "Paired percentile bootstrap over 15 seed clusters, keeping all three scenarios together within each seed.",
        "response_feature_names": response_names,
        "oracle_protocol": "Save all test prediction arrays and hashes first; then read each cohort oracle once to score all methods.",
    }
    protocol_path = output_dir / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    original_freeze = json.loads((reference_dir / "frozen_selection.json").read_text())
    if set(expected_cohorts) - set(original_freeze["cohorts"]):
        raise ValueError("Reference run does not contain every requested v5 cohort")

    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = data_dir / cohort
            manifest = json.loads((folder / "manifest.json").read_text())
            with np.load(folder / "observed.npz") as z:
                raw = z["raw"].copy()
                contexts = z["contexts"].copy()
                actions = z["actions"].copy()
            splits = manifest["splits"]
            train, val, test = (np.asarray(splits[k], dtype=int)
                                for k in ("train", "validation", "test"))
            # The original saved cohort predictions are the paired full-model reference.
            with np.load(reference_dir / "predictions" / f"{cohort}.npz") as z:
                full_pred = z["selected2d"].copy()
                patient_ids = z["patient_ids"].astype(int)
            if not np.array_equal(patient_ids, test):
                raise ValueError(f"Saved test IDs do not match manifest for {cohort}")

            reference_choice = original_freeze["cohorts"][cohort]["selected2d"]["setting"]
            # Select the no-personalization population model using factual
            # validation MSE under the ablated prediction rule itself.
            no_ekf_rows, no_ekf_cache = [], {}
            for decay in DECAYS:
                for ridge in RIDGES:
                    key = (decay, ridge)
                    no_ekf_cache[key] = fit_population(raw, contexts, actions, train,
                                                       foods, decay, ridge, "full")
                    val_pred = predict(raw, contexts, actions, val, foods,
                                       no_ekf_cache[key], "full", method="none")
                    no_ekf_rows.append({"decay": decay, "ridge": ridge,
                                        "validation_factual_mse": factual_mse(
                                            val_pred, raw, actions, val)})
            no_ekf_setting = min(no_ekf_rows,
                                  key=lambda row: (row["validation_factual_mse"],
                                                   DECAYS.index(row["decay"]),
                                                   RIDGES.index(row["ridge"])))
            no_ekf_model = no_ekf_cache[(no_ekf_setting["decay"],
                                         no_ekf_setting["ridge"])]
            no_ekf_pred = predict(raw, contexts, actions, test, foods,
                                  no_ekf_model, "full", method="none")
            predictions = {"full_selected2d": full_pred,
                           "no_ekf": no_ekf_pred}
            cohort_meta = {
                "test_patient_ids": test.tolist(),
                "full_reference_setting": reference_choice,
                "no_ekf": {"setting": no_ekf_setting, "grid": no_ekf_rows,
                           "validation_factual_mse": factual_mse(
                               predict(raw, contexts, actions, val, foods,
                                       no_ekf_model, "full", method="none"),
                               raw, actions, val)},
            }

            for variant in ("no_food_state", "linear_food", "no_exposure_memory", "no_fodmap"):
                variant_foods = foods[:, :9] if variant == "no_fodmap" else foods
                if variant == "no_exposure_memory":
                    grid = [(0.45, r, p) for r in RIDGES for p in PRIOR_VARS]
                else:
                    grid = [(d, r, p) for d in DECAYS for r in RIDGES for p in PRIOR_VARS]
                cache, grid_rows = {}, []
                for decay, ridge, prior in grid:
                    key = (decay, ridge)
                    if key not in cache:
                        cache[key] = fit_population(raw, contexts, actions, train,
                                                    variant_foods, decay, ridge, variant)
                    val_pred = predict(raw, contexts, actions, val, variant_foods,
                                       cache[key], variant, prior_var=prior, method="ekf")
                    grid_rows.append({"decay": decay, "ridge": ridge,
                                      "patient_prior_variance": prior,
                                      "validation_factual_mse": factual_mse(val_pred, raw, actions, val)})
                wi = min(range(len(grid_rows)), key=lambda i: (grid_rows[i]["validation_factual_mse"], i))
                setting = grid_rows[wi]
                model = cache[(setting["decay"], setting["ridge"])]
                predictions[variant] = predict(raw, contexts, actions, test,
                                               variant_foods, model, variant,
                                               prior_var=setting["patient_prior_variance"], method="ekf")
                cohort_meta[variant] = {"setting": setting, "grid": grid_rows,
                                        "validation_factual_mse": setting["validation_factual_mse"],
                                        "response_directions_per_head": int(variant_foods.shape[1])}

            # Online ridge gets its own fixed penalty grid, selected only by factual validation MSE.
            ridge_rows, ridge_cache = [], {}
            for decay in DECAYS:
                for ridge in RIDGES:
                    key = (decay, ridge)
                    if key not in ridge_cache:
                        ridge_cache[key] = fit_population(raw, contexts, actions, train,
                                                         foods, decay, ridge, "full")
                    model = ridge_cache[key]
                    for lam in RIDGE_PATIENT_LAMBDAS:
                        val_pred = predict(raw, contexts, actions, val, foods,
                                           model, "full", method="ridge", patient_lambda=lam)
                        ridge_rows.append({"decay": decay, "ridge": ridge,
                                           "patient_lambda": lam,
                                           "validation_factual_mse": factual_mse(val_pred, raw, actions, val)})
            wi = min(range(len(ridge_rows)), key=lambda i: (ridge_rows[i]["validation_factual_mse"], i))
            ridge_setting = ridge_rows[wi]
            ridge_model = ridge_cache[(ridge_setting["decay"], ridge_setting["ridge"])]
            predictions["online_ridge"] = predict(raw, contexts, actions, test, foods,
                                                   ridge_model, "full", method="ridge",
                                                   patient_lambda=ridge_setting["patient_lambda"])
            cohort_meta["online_ridge"] = {"setting": ridge_setting, "grid": ridge_rows,
                                             "validation_factual_mse": ridge_setting["validation_factual_mse"],
                                             "response_directions_per_head": int(foods.shape[1])}

            archive = pred_dir / f"{cohort}.npz"
            np.savez_compressed(archive, patient_ids=test,
                                **{name: predictions[name] for name in LABELS})
            cohort_meta["prediction_path"] = str(archive.relative_to(ROOT))
            cohort_meta["prediction_sha256"] = sha256(archive)
            cohort_meta["observed_sha256"] = sha256(folder / "observed.npz")
            selections["cohorts"][cohort] = cohort_meta
            print("FROZEN", cohort, {k: v["setting"] for k, v in cohort_meta.items()
                                     if isinstance(v, dict) and "setting" in v}, flush=True)

    if set(selections["cohorts"]) != set(expected_cohorts):
        raise RuntimeError("Not all cohort predictions were frozen")
    (output_dir / "frozen_selection.json").write_text(json.dumps(selections, indent=2) + "\n")

    # Open each oracle once after all predictions are frozen.
    per_cohort = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = data_dir / cohort
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"].copy()
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"].copy(), z["actions"].copy()
            ids = np.asarray(selections["cohorts"][cohort]["test_patient_ids"], dtype=int)
            with np.load(pred_dir / f"{cohort}.npz") as z:
                arrays = {name: z[name].copy() for name in LABELS}
            for name, pred in arrays.items():
                scores = score_one(pred, oracle[ids], raw, actions, ids)
                rec = {"cohort": cohort, "scenario": scenario, "seed": seed, "model": name}
                rec.update({metric: float(np.mean(value)) for metric, value in scores.items()})
                per_cohort.append(rec)
            print("SCORED", cohort, flush=True)
    selections["score_opened"] = True
    with (output_dir / "frozen_selection.json").open("w") as f:
        json.dump(selections, f, indent=2); f.write("\n")

    metrics = ("top1_agreement", "top3_inclusion", "top3_overlap",
               "top5_inclusion", "top1_regret", "factual_mse")
    cluster_rows = []
    for model in LABELS:
        for seed in SEEDS:
            rows_seed = [r for r in per_cohort if r["model"] == model and r["seed"] == seed]
            rec = {"model": model, "seed": seed}
            for metric in metrics:
                rec[metric] = float(np.mean([r[metric] for r in rows_seed]))
            cluster_rows.append(rec)
    rng = np.random.default_rng(20261021)
    aggregate, paired = {}, {}
    full = {r["seed"]: r for r in cluster_rows if r["model"] == "full_selected2d"}
    for model in LABELS:
        current = {r["seed"]: r for r in cluster_rows if r["model"] == model}
        aggregate[model] = {}
        for metric in metrics:
            values = np.asarray([current[s][metric] for s in SEEDS])
            aggregate[model][metric] = {"estimate": float(values.mean()),
                                        "ci95": bootstrap_ci(values, rng)}
        if model != "full_selected2d":
            paired[model] = {}
            for metric in metrics:
                delta = np.asarray([current[s][metric] - full[s][metric] for s in SEEDS])
                paired[model][metric] = {"estimate": float(delta.mean()),
                                         "ci95": bootstrap_ci(delta, rng),
                                         "per_seed_differences": delta.tolist()}
    summary = {"status": "Development ablations on previously examined seeds.",
               "n_seed_clusters": len(SEEDS), "n_scenarios": len(SCENARIOS),
               "test_patients": int(sum(1 for r in per_cohort if r["model"] == "full_selected2d") *
                                     len(json.loads((data_dir / expected_cohorts[0] / "manifest.json").read_text())["splits"]["test"])),
               "aggregate": aggregate, "paired_vs_full_selected2d": paired,
               "by_scenario": {}, "per_cohort": per_cohort,
               "per_seed_cluster": cluster_rows,
               "validation_mse": {m: {"mean": float(np.mean([x[m]["validation_factual_mse"]
                              for x in selections["cohorts"].values() if m in x and "validation_factual_mse" in x[m]])),
                              "n": sum(m in x and "validation_factual_mse" in x[m] for x in selections["cohorts"].values())}
                                  for m in ABLATIONS + ("no_ekf",)}}
    for model in LABELS:
        summary["by_scenario"][model] = {}
        for scenario in SCENARIOS:
            entries = [r for r in per_cohort if r["model"] == model and r["scenario"] == scenario]
            summary["by_scenario"][model][scenario] = {
                metric: float(np.mean([x[metric] for x in entries])) for metric in metrics}
    (output_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")

    with (output_dir / "per_cohort_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cohort", "scenario", "seed", "model", *metrics])
        writer.writeheader(); writer.writerows(per_cohort)
    with (output_dir / "paired_seed_differences.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "metric", "mean_difference", "ci95_low", "ci95_high", "per_seed_differences"])
        writer.writeheader()
        for model, vals in paired.items():
            for metric, item in vals.items():
                writer.writerow({"variant": model, "metric": metric,
                                 "mean_difference": item["estimate"],
                                 "ci95_low": item["ci95"][0], "ci95_high": item["ci95"][1],
                                 "per_seed_differences": json.dumps(item["per_seed_differences"])})

    plot_metrics = (("top1_agreement", "Top-1 agreement (%)", True),
                    ("top3_inclusion", "Top-3 inclusion (%)", True),
                    ("top5_inclusion", "Top-5 shortlist inclusion (%)", True),
                    ("top1_regret", "Top-1 regret", False),
                    ("factual_mse", "Factual MSE", False))
    fig, axs = plt.subplots(1, 5, figsize=(19, 5))
    for ax, (metric, title, percent) in zip(axs, plot_metrics):
        vals = [aggregate[m][metric]["estimate"] * (100 if percent else 1) for m in LABELS]
        lo = [(aggregate[m][metric]["estimate"] - aggregate[m][metric]["ci95"][0]) * (100 if percent else 1) for m in LABELS]
        hi = [(aggregate[m][metric]["ci95"][1] - aggregate[m][metric]["estimate"]) * (100 if percent else 1) for m in LABELS]
        bars = ax.bar(range(len(LABELS)), vals, color=[COLORS[m] for m in LABELS],
                      yerr=np.asarray([lo, hi]), capsize=3)
        ax.set_title(title); ax.set_xticks(range(len(LABELS)))
        ax.set_xticklabels([LABELS[m] for m in LABELS], rotation=65, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.25)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                    f"{v:.1f}" if percent else f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Selected 2D v5 GBDT ablations (development seeds)")
    fig.tight_layout(); fig.savefig(output_dir / "ablation_metrics.png", dpi=180); fig.savefig(output_dir / "ablation_metrics.svg"); plt.close(fig)

    fig, axs = plt.subplots(1, 5, figsize=(23, 5.5))
    for ax, (metric, title, percent) in zip(axs, plot_metrics):
        for yi, model in enumerate(list(LABELS)[1:]):
            x = paired[model][metric]
            scale = 100 if percent else 1
            point, lo, hi = x["estimate"]*scale, x["ci95"][0]*scale, x["ci95"][1]*scale
            ax.errorbar(point, yi, xerr=[[point-lo], [hi-point]], fmt="o",
                        color=COLORS[model], capsize=3)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_yticks(range(len(LABELS)-1)); ax.set_yticklabels([LABELS[m] for m in list(LABELS)[1:]], fontsize=8)
        ax.set_title(title+" Δ vs full", fontsize=10); ax.grid(axis="x", alpha=.25)
    fig.suptitle("Paired seed-cluster differences; 95% bootstrap intervals")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(output_dir / "paired_ablation_differences.png", dpi=180); fig.savefig(output_dir / "paired_ablation_differences.svg"); plt.close(fig)

    md = ["# Selected 2D v5 GBDT ablations", "",
          "Development diagnostics on the previously examined v5 cohorts: 15 seeds × 3 scenarios, reusing the exact patient splits. This is not fresh confirmation.", "",
          "All ablations use factual training transitions and validation-only factual MSE selection. The original saved Selected 2D test predictions are the paired full-model reference. Ablation predictions were frozen before this script scored the saved cohort oracles. These cohorts and oracle outcomes were already examined in the v5 comparison, so this is a development analysis, not independent confirmation.", "",
          "## Results", "",
          "Differences are variant minus full Selected 2D, paired by seed cluster; 95% percentile bootstrap intervals resample the 15 seeds and keep scenarios paired. Higher agreement/inclusion is better; lower regret/MSE is better.", "",
          "| Variant | Top-1 | Top-3 inclusion | Top-5 inclusion | Top-1 regret | Factual MSE |", "|---|---:|---:|---:|---:|---:|"]
    for model in LABELS:
        agg = aggregate[model]
        if model == "full_selected2d":
            md.append(f"| {LABELS[model]} | {agg['top1_agreement']['estimate']:.1%} | {agg['top3_inclusion']['estimate']:.1%} | {agg['top5_inclusion']['estimate']:.1%} | {agg['top1_regret']['estimate']:.5f} | {agg['factual_mse']['estimate']:.6f} |")
        else:
            d = paired[model]
            vals = []
            for met in ("top1_agreement", "top3_inclusion", "top5_inclusion",
                        "top1_regret", "factual_mse"):
                q = d[met]; scale = 100 if met in ("top1_agreement", "top3_inclusion", "top5_inclusion") else 1
                fmt = ".2f" if scale == 100 else (".5f" if met == "top1_regret" else ".6f")
                vals.append(f"{q['estimate']*scale:+{fmt}} [{q['ci95'][0]*scale:+{fmt}}, {q['ci95'][1]*scale:+{fmt}}]")
            md.append(f"| {LABELS[model]} Δ | " + " | ".join(vals) + " |")
    md += ["", "For the full model row, metrics are absolute levels. Ablation rows report paired differences versus full. See `paired_seed_differences.csv` for each seed and `per_cohort_metrics.csv` for cohort scores.", "",
           "## Variants", "",
          "- **No EKF/personalization:** refits the population transition on training patients, selects decay/ridge on factual validation MSE with no patient filter, then removes patient-specific response means/covariances and updates.",
           "- **Online ridge:** replaces the sequential EKF with regularized regression of each patient's factual logit residuals on the 16 menu-centered response descriptors. The coefficients are fit using only observations preceding each prediction. Lambda grid: 1, 10, 100, 1000.",
           "- **No food × state:** removes food-by-current-GI/MH-state and FODMAP-by-state terms; other food interactions, memory, and the patient filter remain.",
           "- **Linear food only:** retains raw linear food descriptors; drops positive-part, squared, food-state, food-context, food-memory, pairwise, and FODMAP-state population blocks. State/context/memory main effects and patient filter remain.",
           "- **No exposure memory:** removes the two decaying exposure summaries and food-by-memory features; other blocks and the patient filter remain.",
           "- **No FODMAP:** removes seven quantitative FODMAP component features from the population and patient-response basis and removes the FODMAP memory summary; nine other food descriptors remain.", "",
           "## Charts", "", "![Ablation metric levels](ablation_metrics.png)", "", "![Paired differences](paired_ablation_differences.png)", "",
           "## Interpretation limits", "",
           "These seeds have already been examined. Ablation hyperparameters were selected on the same cohorts' factual validation splits; oracle outcomes were used only for scoring. The results diagnose this v5 implementation and should not be presented as an independent confirmatory estimate.", ""]
    (output_dir / "README.md").write_text("\n".join(md))
    print(json.dumps({"output": str(output_dir), "aggregate": aggregate,
                      "paired_vs_full": {k: {m: {"estimate": v["estimate"], "ci95": v["ci95"]}
                                             for m, v in values.items()}
                                         for k, values in paired.items()}}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    run(args.data, args.reference, args.output)


if __name__ == "__main__":
    main()
