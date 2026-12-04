#!/usr/bin/env python3
"""Same-cohort comparison with split-wise scoring for the original 1,000-patient v5 seeds.

All fitting and selection use factual training/validation transitions only.
Test predictions for every model are frozen and hashed before any oracle file
is opened. Models in this run are benchmark-specific adaptations, not exact
reproductions of the original papers' software pipelines.
"""
from __future__ import annotations

import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
from . import digest_nutrition_fodmap_v5 as trimmed_s2d
from . import pruned_digest_nutrition_fodmap_v5 as paper_s2d
s2d = trimmed_s2d
from digest.synthetic.g_transformer import fit_predict as fit_gt
from digest.synthetic.g_net import fit_predict as fit_gnet
from digest.synthetic.causal_transformer import fit_predict as fit_ct
from .v5_doflow import DoFlow

HERE = ROOT / "comparisons/food_recommendation_augmented"
DATA = HERE / "dataset_nutrition_fodmap_v5"
OUT = HERE / "results_nutrition_fodmap_v5/single_step_pruned_online_ridge"
OUTPUTS_BY_PATIENT_METHOD = {
    "online_ridge": OUT,
    "none": HERE / "results_nutrition_fodmap_v5/single_step_pruned_population_only",
}
OUTPUTS_BY_VARIANT = {
    "trimmed_147": HERE / "results_nutrition_fodmap_v5/single_step_trimmed_147_online_ridge",
    "paper_195": HERE / "results_nutrition_fodmap_v5/single_step_paper_195_online_ridge",
}
UPSTREAM_DOFLOW = Path.home() / ".cache" / "digest" / "doflow"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
METHODS = ("selected2d", "population_only", "doflow", "g_transformer", "g_net",
           "causal_transformer", "missing_fodmap_zero")
LABELS = {"selected2d": "DIGEST (online ridge)",
          "population_only": "DIGEST (population only)",
          "doflow": "DoFlow adaptation",
          "g_transformer": "G-Transformer adaptation",
          "g_net": "G-Net adaptation",
          "causal_transformer": "Causal Transformer adaptation",
          "missing_fodmap_zero": "DIGEST (zero-imputed FODMAP sensitivity)"}
COLORS = {"selected2d": "#4c78a8", "population_only": "#72b7b2",
          "doflow": "#f58518", "g_transformer": "#54a24b",
          "g_net": "#e45756", "causal_transformer": "#b279a2",
          "missing_fodmap_zero": "#9d755d"}
ONLINE_RIDGE_GRID = [(ridge, patient_lambda)
                     for ridge in s2d.POPULATION_RIDGES
                     for patient_lambda in s2d.ONLINE_RIDGE_LAMBDAS]
POPULATION_GRID = list(s2d.POPULATION_RIDGES)
GT_GRID = ({"hidden_dim": 32, "layers": 1, "dropout": 0.1},
           {"hidden_dim": 64, "layers": 2, "dropout": 0.1})
GNET_GRID = ({"hidden_dim": 32, "layers": 1, "dropout": 0.1},
             {"hidden_dim": 64, "layers": 2, "dropout": 0.1})
CT_GRID = ({"hidden": 16, "bottleneck": 4, "fc_hidden": 16,
            "heads": 1, "layers": 1, "dropout": 0.2, "lr": 0.01},
           {"hidden": 32, "bottleneck": 8, "fc_hidden": 32,
            "heads": 2, "layers": 2, "dropout": 0.1, "lr": 0.001})
DOFLOW_GRID = ({"hidden": 15, "epochs": 50}, {"hidden": 15, "epochs": 150},
               {"hidden": 32, "epochs": 50}, {"hidden": 32, "epochs": 150})
MAX_EPOCHS, PATIENCE = 80, 10
OBSERVATIONS_PER_PATIENT = 30


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cohort(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = (z[k] for k in ("raw", "contexts", "actions"))
    return folder, manifest, raw, contexts, actions


def shared_contexts(contexts):
    """Keep scalar time context and the four baseline drivers used by DIGEST."""
    out = np.asarray(contexts, dtype=np.float32).copy()
    drivers = np.asarray([0, 1, 7, 9], dtype=int)
    baseline = out[..., -20:]
    keep = np.zeros(20, dtype=bool); keep[drivers] = True
    baseline[..., ~keep] = 0.0
    return out


def zero_impute_fodmap_features(catalog):
    """Sensitivity catalog: treat unmeasured FODMAP component doses as zero."""
    values = np.asarray(catalog["feature_values_per_serving"], dtype=float).copy()
    observed = np.asarray(catalog["feature_observed_mask"], dtype=bool)
    means = np.asarray(catalog["feature_standardization_mean"], dtype=float)
    scales = np.asarray(catalog["feature_standardization_sd"], dtype=float)
    values[:, 9:17][~observed[:, 9:17]] = 0.0
    alt = dict(catalog)
    alt["standardized_features"] = ((values - means) / np.maximum(scales, 1e-8)).tolist()
    return alt


def persistence_validation_mse(raw, ids):
    pred = raw[ids, :-1, -2:]
    target = raw[ids, 1:, -2:]
    return float(np.mean((pred - target) ** 2))


def score_one(pred, oracle, raw, actions, ids):
    truth = oracle.mean(axis=-1)
    predicted = pred.mean(axis=-1)
    decision = predicted.argmin(axis=-1)
    chosen = np.take_along_axis(truth, decision[..., None], axis=-1)[..., 0]
    optimum = truth.min(axis=-1)
    factual = pred[np.arange(len(ids))[:, None], np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    truth_top3 = np.argsort(truth, axis=-1)[..., :3]
    pred_top3 = np.argsort(predicted, axis=-1)[..., :3]
    pred_top5 = np.argsort(predicted, axis=-1)[..., :5]
    top1_in_top3 = np.any(pred_top3 == truth_top3[..., :1], axis=-1)
    overlap = np.sum(np.any(pred_top3[..., :, None] == truth_top3[..., None, :], axis=-1), axis=-1) / 3.0
    shortlist = np.any(pred_top5 == truth_top3[..., :1], axis=-1)
    top3_burden = np.take_along_axis(truth, pred_top3, axis=-1).mean(axis=-1)
    hit = chosen <= optimum + 1e-8
    return {
        "agreement": hit,
        "top1_regret": chosen - optimum,
        "top3_inclusion": top1_in_top3,
        "top3_overlap": overlap,
        "top3_regret": top3_burden - optimum,
        "shortlist_inclusion": shortlist,
        "factual_mse": (factual - target) ** 2,
    }


def fit_s2d(raw, contexts, actions, train, val, foods,
            patient_method=s2d.DEFAULT_PATIENT_METHOD):
    if patient_method not in s2d.PATIENT_METHODS:
        raise ValueError(f"Unknown patient method {patient_method!r}; choose from {s2d.PATIENT_METHODS}")
    settings, model_cache, predictions = [], {}, {}
    grid = ONLINE_RIDGE_GRID if patient_method == "online_ridge" else POPULATION_GRID
    for setting_value in grid:
        ridge, patient_lambda = (setting_value if patient_method == "online_ridge"
                                 else (setting_value, None))
        if ridge not in model_cache:
            model_cache[ridge] = s2d.fit_population(raw, contexts, actions, train,
                                                    foods, ridge)
        model = model_cache[ridge]
        pred = s2d.predict(raw, contexts, actions, val, foods, model,
                           patient_lambda=patient_lambda or 1.0,
                           method=patient_method)
        mse = s2d.factual_mse(pred, raw, actions, val)
        row = {"population_ridge": ridge,
               "patient_method": patient_method,
               "validation_factual_mse": mse}
        if patient_lambda is not None:
            row["patient_lambda"] = patient_lambda
        settings.append(row)
        predictions[(ridge, patient_lambda)] = (model, pred)
    winner = min(range(len(settings)), key=lambda i: (settings[i]["validation_factual_mse"], i))
    selected = settings[winner]
    chosen_model, _ = predictions[(selected["population_ridge"],
                                  selected.get("patient_lambda"))]
    return chosen_model, selected, settings


def doflow_arrays(raw, contexts, actions, catalog):
    """Adapt v5's 16 non-aggregate food features to DoFlow's streams."""
    full = np.asarray(catalog["standardized_features"], dtype=np.float32)[:, :-1]
    full = full - full.mean(axis=0, keepdims=True)
    dose, evidence = full[:, :4], full[:, 4:]
    if evidence.shape[1] != 12:
        raise ValueError(f"Expected 12 DoFlow evidence inputs; got {evidence.shape}")
    converted = np.empty((*raw.shape[:2], 6), dtype=np.float32)
    flow_context = np.empty((*contexts.shape[:2], 1 + evidence.shape[1] + 20), dtype=np.float32)
    for step in range(raw.shape[1]):
        food_id = actions[:, step].astype(int)
        converted[:, step, :4] = dose[food_id]
        converted[:, step, -2:] = raw[:, step, -2:]
        flow_context[:, step, 0] = contexts[:, step, 0]
        flow_context[:, step, 1:1 + evidence.shape[1]] = evidence[food_id]
        flow_context[:, step, 1 + evidence.shape[1]:] = contexts[:, step, -20:]
    adapted_catalog = {
        "foods": [{"normalized_doses": row.tolist()} for row in dose],
        "evidence_features": evidence.tolist(),
    }
    return converted, flow_context, adapted_catalog


def run(data_dir=None, output_dir=None, seeds=None,
        patient_method=None, digest_variant="trimmed_147"):
    global DATA, OUT, SEEDS, s2d
    if digest_variant not in OUTPUTS_BY_VARIANT:
        raise ValueError(f"Unknown DIGEST variant {digest_variant!r}; choose from {tuple(OUTPUTS_BY_VARIANT)}")
    s2d = paper_s2d if digest_variant == "paper_195" else trimmed_s2d
    if patient_method is None:
        patient_method = s2d.DEFAULT_PATIENT_METHOD
    if patient_method not in s2d.PATIENT_METHODS:
        raise ValueError(f"Unknown patient method {patient_method!r}; choose from {s2d.PATIENT_METHODS}")
    DATA = Path(data_dir).resolve() if data_dir is not None else DATA
    default_output = OUTPUTS_BY_VARIANT[digest_variant]
    if patient_method == "none":
        default_output = default_output.with_name(default_output.name.replace(
            "online_ridge", "population_only"))
    OUT = Path(output_dir).resolve() if output_dir is not None else default_output
    SEEDS = tuple(int(x) for x in seeds) if seeds is not None else SEEDS
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    OUT.mkdir(parents=True, exist_ok=True)
    PRED = OUT / "predictions"
    PRED.mkdir(exist_ok=True)
    SPLIT_PRED = OUT / "predictions_all_splits"
    SPLIT_PRED.mkdir(exist_ok=True)
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    sensitivity_catalog = zero_impute_fodmap_features(catalog)
    foods, response_names = s2d.catalog_features(catalog)
    sensitivity_foods, _ = s2d.catalog_features(sensitivity_catalog)
    n_foods = len(catalog["foods"])
    protocol = {
        "analysis_status": "Development comparison on previously examined v5 seeds; not independent confirmation.",
        "dataset": str(DATA.relative_to(ROOT)),
        "cohorts": [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS],
        "patient_splits": "Manifest-defined 700/150/150 patient-disjoint train/validation/test split in each cohort.",
        "evaluation": "Single-step candidate-now next GI/MH expected burden; 36-action menu.",
        "selection": "Factual logged-action probability MSE on validation patients only.",
        "test_protocol": "Freeze/hash predictions for every model and missingness sensitivity on train, validation, and test patients before opening any oracle. Hyperparameters remain selected using factual validation MSE only; split-wise oracle metrics are descriptive diagnostics.",
        "seeds_previously_examined": True,
        "inputs": {
            "food": "Same 16 non-aggregate standardized, menu-centered food descriptors for all models: fat, protein, carbohydrate, fiber, sugars, vitamin C, cholesterol, niacin, riboflavin, excess fructose, fructan, GOS, lactose, sorbitol, mannitol, and unresolved polyols.",
        "context": "All receive time-varying scalar context plus the same four baseline drivers (GI abdominal pain, GI bloating, MH depressed mood, MH stress); remaining 16 context columns are zeroed. Models may encode shared factual history differently, but no comparator receives extra baseline descriptors or food-category embeddings.",
            "food_identity": "No learned action/category embeddings are used by G-Transformer or G-Net; Causal Transformer treatment streams use descriptors rather than one-hot food identity. The factual action index is used only to select the logged outcome loss / train the treatment-prediction regularizer.",
        },
        "digest_variant": digest_variant,
        "digest_implementation": ("Paper-associated 195-feature DIGEST: 11 shared features and 184 food features (linear, positive-part, squared, food-by-context, and pairwise terms), with factual-prefix online ridge over 16 food descriptors."
                                  if digest_variant == "paper_195" else
                                  "Trimmed 147-feature DIGEST: 11 shared features and 136 food features (linear and pairwise terms), with factual-prefix online ridge over 16 food descriptors."),
        "primary_comparison": f"{digest_variant} DIGEST with {patient_method} patient adaptation versus the same fitted population model without patient correction.",
        "reported_primary_endpoints": ["top1_agreement", "top1_regret"],
        "inference_status": "Exploratory only on previously examined cohorts; paired intervals and adjusted p-values do not constitute independent confirmation.",
        "multiplicity": "For continuity, report seed-cluster paired intervals and Holm-adjusted tests for top-1 agreement and regret; interpret descriptively because these cohorts and oracle outcomes have been examined.",
        "secondary_endpoints": ["top3_inclusion", "top3_overlap", "shortlist_inclusion_at_5", "factual_mse"],
        "secondary_comparisons": "Paired seed-cluster differences versus each baseline; report all with 95% intervals and Holm-adjusted p-values across baseline x top1/regret contrasts.",
        "sample_size": {"seed_clusters": len(SEEDS), "test_patients_per_scenario_per_seed": 150,
                        "development_paired_sd": {"top1_vs_population_only": 0.1162313,
                                                   "regret_vs_population_only": 0.0128783},
                        "target_effects": {"top1_absolute_difference": 0.05, "regret_absolute_difference": 0.01},
                        "historical_design_note": "These 15 seeds per scenario were originally generated for the earlier EKF comparison; reusing them for online ridge is development-only, not a new powered confirmation."},
        "population_only_definition": "Uses the same cohort's train-fitted pruned population transition and validation-selected population ridge penalty, with no patient-specific food-response correction. No exposure-memory state is used.",
        "missing_fodmap": {"primary": "Catalog-observed values retained; unknown component values are menu-mean imputed (standardized value zero), with no separate missingness indicator; simulator assigns no effect to unmeasured components.",
                             "sensitivity": "Refit/reselect DIGEST with unknown FODMAP component doses set to zero grams before applying the primary catalog's fixed centering/scaling; score against the same generated oracle. This is a stress test, not the assumed truth."},
        "ceiling": "No v5 simulator-aware factual-prefix filter ceiling is available. The existing simulator-aware oracle audit is v4 only and is not plotted as a v5 reference.",
        "digest": {
            "population": ("Paper-associated 195-column menu-centered action-conditioned ridge transition: 11 shared state/context/baseline features and 184 food features comprising linear, positive-part, squared, food-by-context, and pairwise terms."
                           if digest_variant == "paper_195" else
                           "Trimmed 147-column menu-centered action-conditioned ridge transition: 11 shared state/context/baseline features, 16 linear named food features, and 120 pairwise food features. Positive-part, squared-food, and food-by-context blocks are omitted."),
            "patient_adaptation_method": patient_method,
            "patient_adaptation": {
                "online_ridge": "Default: refit a ridge correction to factual logit residuals against 16 centered food descriptors using only transitions observed before each candidate prediction.",
                "none": "No patient-specific food-response correction.",
            }[patient_method],
            "response_directions_per_head": 16,
            "patient_response_coefficients_per_patient": 0 if patient_method == "none" else int(2 * foods.shape[1]),
            "patient_filter_posterior_coefficients": 0,
            "posterior_uncertainty_used": False,
            "response_feature_names": response_names,
            "aggregate_fodmap_load_excluded_from_patient_basis": True,
            "reason": "The aggregate load is a partial sum of component channels and would duplicate their named response directions.",
            "grid": ([{"population_ridge": a, "patient_lambda": b}
                      for a, b in ONLINE_RIDGE_GRID] if patient_method == "online_ridge" else
                     [{"population_ridge": a} for a in POPULATION_GRID]),
            "selection": "Factual logged-action probability MSE on validation patients only.",
            "population_parameter_count_per_head": "Computed from saved standardized action design; see report.",
        },
        "g_transformer": {"grid": list(GT_GRID), "max_epochs": MAX_EPOCHS,
                          "patience": PATIENCE, "selection": "factual validation probability MSE"},
        "g_net": {"grid": list(GNET_GRID), "max_epochs": MAX_EPOCHS,
                   "patience": PATIENCE, "selection": "factual validation probability MSE"},
        "causal_transformer": {"grid": list(CT_GRID), "max_epochs": 50,
                               "patience": 8, "selection": "factual validation probability MSE"},
        "doflow": {"grid": list(DOFLOW_GRID),
                   "validation_selection": "factual logged-action probability MSE",
                   "food_inputs": "All 16 non-aggregate features, encoded as four dose channels plus twelve evidence channels, including each FODMAP component separately.",
                   "implementation": "Pinned released CNF/RNN model components with a v5-specific covariate/data adapter."},
        "scope": "Synthetic benchmark development comparison on previously examined cohorts. This run does not provide independent confirmation. Models are adaptations, not exact reproductions of upstream packages.",
    }
    protocol_path = OUT / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    frozen_path = OUT / "frozen_selection.json"
    if frozen_path.exists():
        previous = json.loads(frozen_path.read_text())
        if (previous.get("protocol_sha256") == digest(protocol_path)
                or len(previous.get("cohorts", {})) == len(SCENARIOS) * len(SEEDS)):
            selection = previous
            selection["test_oracle_scored"] = False
            selection.pop("oracle_scored", None)
            selection.pop("score_report_sha256", None)
        else:
            selection = {"protocol_sha256": digest(protocol_path), "test_oracle_scored": False,
                         "cohorts": {}}
    else:
        selection = {"protocol_sha256": digest(protocol_path), "test_oracle_scored": False,
                     "cohorts": {}}
    compute_rows = []
    for cohort, entry in selection["cohorts"].items():
        for method, meta in (("pruned_digest_online_ridge", entry.get("selected2d", {})),
                             ("pruned_digest_population_only", {**entry.get("selected2d", {}), "seconds": 0.0}),
                             ("pruned_digest_zero_imputed_sensitivity", entry.get("missing_fodmap_zero", {})),
                             ("doflow", entry.get("doflow", {})),
                             ("g_transformer", entry.get("g_transformer", {})),
                             ("g_net", entry.get("g_net", {})),
                             ("causal_transformer", entry.get("causal_transformer", {}))):
            compute_rows.append({"cohort": cohort,
                "scenario": cohort.rsplit("_", 1)[0],
                "seed": int(cohort.rsplit("_", 1)[1]), "model": method,
                "wall_seconds": float(meta.get("seconds", 0.0)),
                "parameter_count_or_state_entries": int(meta.get("parameter_count", meta.get("population_coefficients_total", 0))),
                "model_state_bytes": int(meta.get("model_state_bytes", 0)),
                "device": meta.get("device", "cpu"),
                "gpu_peak_memory_bytes": int(meta.get("gpu_peak_memory_bytes", 0)),
                "process_peak_rss_bytes_cumulative": 0})

    # Fit every model on train, select on validation, freeze test predictions.
    for si, scenario in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scenario}_{seed}"
            existing = selection["cohorts"].get(cohort)
            if existing:
                try:
                    split_path = ROOT / existing["split_prediction_path"]
                    test_path = ROOT / existing["prediction_path"]
                    if (split_path.exists() and test_path.exists()
                            and digest(split_path) == existing["split_prediction_sha256"]
                            and digest(test_path) == existing["prediction_sha256"]):
                        print("RESUME_SKIP", cohort, flush=True)
                        continue
                except (KeyError, OSError):
                    pass
            _, manifest, raw, contexts, actions = load_cohort(cohort)
            contexts = shared_contexts(contexts)
            splits = manifest["splits"]
            train, val, test = (np.asarray(splits[k], int)
                                for k in ("train", "validation", "test"))
            all_ids = np.concatenate((train, val, test))
            n_train, n_val = len(train), len(val)
            started = time.perf_counter()
            model, setting, grid_rows = fit_s2d(raw, contexts, actions, train, val,
                                                foods, patient_method)
            patient_lambda = setting.get("patient_lambda", 10.0)
            selected_all = s2d.predict(raw, contexts, actions, all_ids, foods, model,
                                       patient_lambda=patient_lambda, method=patient_method)
            selected_pred = selected_all[n_train + n_val:]
            selected_val = selected_all[n_train:n_train + n_val]
            population_all = s2d.predict_population_only(raw, contexts, actions, all_ids,
                                                          foods, model)
            population_pred = population_all[n_train + n_val:]
            population_val = population_all[n_train:n_train + n_val]
            persistence_mse = persistence_validation_mse(raw, val)
            val_full_mse = s2d.factual_mse(selected_val, raw, actions, val)
            val_pop_mse = s2d.factual_mse(population_val, raw, actions, val)
            s2d_meta = {"setting": setting, "grid": grid_rows,
                        "patient_adaptation_method": patient_method,
                        "population_coefficients_per_head": int(model["weights"].shape[0]),
                        "population_coefficients_total": int(model["weights"].size),
                        "patient_response_directions_per_head": int(foods.shape[1]),
                        "patient_response_coefficients_per_patient": 0 if patient_method == "none" else int(2 * foods.shape[1]),
                        "patient_posterior_coefficients": 0,
                        "patient_uncertainty_propagated": False,
                        "validation_factual_mse": val_full_mse,
                        "population_only_validation_factual_mse": val_pop_mse,
                        "persistence_validation_factual_mse": persistence_mse,
                        "validation_improvement_vs_population_only": val_pop_mse - val_full_mse,
                        "validation_improvement_vs_persistence": persistence_mse - val_full_mse,
                        "seconds": time.perf_counter() - started}

            # Fixed missingness sensitivity: same grid and factual validation rule.
            alt_model, alt_setting, alt_grid = fit_s2d(raw, contexts, actions, train,
                                                       val, sensitivity_foods, patient_method)
            alt_all = s2d.predict(raw, contexts, actions, all_ids, sensitivity_foods,
                                   alt_model, method=patient_method,
                                   patient_lambda=alt_setting.get("patient_lambda", 1.0))
            alt_pred = alt_all[n_train + n_val:]
            alt_meta = {"setting": alt_setting, "grid": alt_grid,
                        "validation_factual_mse": alt_setting["validation_factual_mse"],
                        "sensitivity": protocol["missing_fodmap"]["sensitivity"]}

            do_raw, do_contexts, do_catalog = doflow_arrays(raw, contexts, actions, catalog)
            do_actions = actions.astype(np.int64, copy=False)
            do_rows, do_models = [], []
            do_started = time.perf_counter()
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            for grid_index, do_setting in enumerate(DOFLOW_GRID):
                fit_seed = seed + si * 100000 + 17000 + grid_index
                torch.manual_seed(fit_seed); np.random.seed(fit_seed)
                do_model = DoFlow(do_catalog, dict(do_setting), UPSTREAM_DOFLOW)
                do_model.fit(do_raw, do_contexts, do_actions, train, fit_seed)
                val_pred = do_model.predict(do_raw, do_contexts, do_actions, val)
                factual = val_pred[np.arange(len(val))[:, None],
                    np.arange(val_pred.shape[1])[None, :], actions[val, 1:]]
                val_mse = float(np.mean((factual - do_raw[val, 1:, -2:]) ** 2))
                do_rows.append({"setting": dict(do_setting),
                    "validation_factual_mse": val_mse,
                    "parameter_count": int(sum(p.numel() for p in do_model.parameters()))})
                do_models.append(do_model)
                print("VALIDATION_DOFLOW", cohort, grid_index, val_mse, flush=True)
            do_winner = min(range(len(do_rows)),
                            key=lambda i: (do_rows[i]["validation_factual_mse"], i))
            do_model = do_models[do_winner]
            do_all = do_model.predict(do_raw, do_contexts, do_actions, all_ids)
            do_train, do_val_pred, do_pred = (do_all[:n_train], do_all[n_train:n_train+n_val],
                                             do_all[n_train+n_val:])
            do_val_mse = float(do_rows[do_winner]["validation_factual_mse"])
            do_meta = {"selected": do_rows[do_winner], "grid": do_rows,
                       "validation_factual_mse": do_val_mse,
                       "persistence_validation_factual_mse": persistence_mse,
                       "validation_improvement_vs_persistence": persistence_mse - do_val_mse,
                       "seconds": time.perf_counter() - do_started}
            if torch.cuda.is_available():
                torch.cuda.synchronize(); do_meta["gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
            else: do_meta["gpu_peak_memory_bytes"] = 0
            del do_models
            if torch.cuda.is_available(): torch.cuda.empty_cache()

            started = time.perf_counter()
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            gt_all, gt_meta = fit_gt(raw, contexts, actions, train, val, all_ids,
                GT_GRID, seed + si * 100000, max_epochs=MAX_EPOCHS,
                patience=PATIENCE, batch_size=32, n_foods=n_foods,
                food_features=foods,
                device="cuda" if torch.cuda.is_available() else "cpu")
            gt_train, gt_val, gt_pred = gt_all[:n_train], gt_all[n_train:n_train+n_val], gt_all[n_train+n_val:]
            gt_meta["persistence_validation_factual_mse"] = persistence_mse
            gt_meta["validation_improvement_vs_persistence"] = persistence_mse - gt_meta["validation_factual_probability_mse"]
            gt_meta["seconds"] = time.perf_counter() - started
            if torch.cuda.is_available():
                torch.cuda.synchronize(); gt_meta["gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
            else: gt_meta["gpu_peak_memory_bytes"] = 0

            started = time.perf_counter()
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            gn_all, gn_meta = fit_gnet(raw, contexts, actions, train, val, all_ids,
                GNET_GRID, seed + si * 100000 + 41000, max_epochs=MAX_EPOCHS,
                patience=PATIENCE, batch_size=32, n_foods=n_foods,
                food_features=foods,
                device="cuda" if torch.cuda.is_available() else "cpu")
            gn_train, gn_val, gn_pred = gn_all[:n_train], gn_all[n_train:n_train+n_val], gn_all[n_train+n_val:]
            gn_meta["persistence_validation_factual_mse"] = persistence_mse
            gn_meta["validation_improvement_vs_persistence"] = persistence_mse - gn_meta["validation_factual_probability_mse"]
            gn_meta["seconds"] = time.perf_counter() - started
            if torch.cuda.is_available():
                torch.cuda.synchronize(); gn_meta["gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
            else: gn_meta["gpu_peak_memory_bytes"] = 0

            started = time.perf_counter()
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            ct_all, ct_meta = fit_ct(raw, contexts, actions, train, val, all_ids,
                CT_GRID, seed + si * 100000 + 82000, max_epochs=50,
                patience=8, batch_size=32, n_foods=n_foods,
                food_features=foods,
                device="cuda" if torch.cuda.is_available() else "cpu")
            ct_train, ct_val, ct_pred = ct_all[:n_train], ct_all[n_train:n_train+n_val], ct_all[n_train+n_val:]
            ct_meta["persistence_validation_factual_mse"] = persistence_mse
            ct_meta["validation_improvement_vs_persistence"] = persistence_mse - ct_meta["validation_factual_mse"]
            ct_meta["seconds"] = time.perf_counter() - started
            if torch.cuda.is_available():
                torch.cuda.synchronize(); ct_meta["gpu_peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
            else: ct_meta["gpu_peak_memory_bytes"] = 0

            # The fitting helpers return in-memory checkpoints for callers
            # that need to refit/serialize the model. Predictions are already
            # frozen, so retain settings and selection traces only.
            for meta in (gt_meta, gn_meta, ct_meta):
                state = meta.get("state_dict", {})
                meta["parameter_count"] = int(sum(v.numel() for v in state.values()))
                meta["model_state_bytes"] = int(sum(v.numel() * v.element_size() for v in state.values()))
                meta["device"] = "cuda" if torch.cuda.is_available() else "cpu"
                meta.pop("state_dict", None)
                meta.pop("model", None)
            do_meta["model_state_bytes"] = int(do_meta["selected"].get("parameter_count", 0) * 4)
            do_meta["parameter_count"] = int(do_meta["selected"].get("parameter_count", 0))
            do_meta["device"] = "cuda"
            s2d_meta["model_state_bytes"] = int((model["weights"].size + model["center"].size + model["scale"].size + model["noise"].size) * model["weights"].dtype.itemsize)
            s2d_meta["device"] = "cpu"
            alt_meta["model_state_bytes"] = s2d_meta["model_state_bytes"]
            alt_meta["device"] = "cpu"

            split_predictions = {
                "train": {"selected2d": selected_all[:n_train],
                          "population_only": population_all[:n_train],
                          "missing_fodmap_zero": alt_all[:n_train], "doflow": do_train,
                          "g_transformer": gt_train, "g_net": gn_train, "causal_transformer": ct_train},
                "validation": {"selected2d": selected_val, "population_only": population_val,
                          "missing_fodmap_zero": alt_all[n_train:n_train+n_val], "doflow": do_val_pred,
                          "g_transformer": gt_val, "g_net": gn_val, "causal_transformer": ct_val},
                "test": {"selected2d": selected_pred, "population_only": population_pred,
                         "missing_fodmap_zero": alt_pred, "doflow": do_pred,
                         "g_transformer": gt_pred, "g_net": gn_pred, "causal_transformer": ct_pred}}
            predictions = split_predictions["test"]
            expected_shape = (len(test), raw.shape[1] - 1, n_foods, 2)
            for method, arr in predictions.items():
                if arr.shape != expected_shape:
                    raise ValueError(f"{cohort} {method}: {arr.shape}, expected {expected_shape}")
            path = PRED / f"{cohort}.npz"
            np.savez_compressed(path, patient_ids=test, **predictions)
            split_path = SPLIT_PRED / f"{cohort}.npz"
            split_arrays = {f"{name}_patient_ids": np.asarray(splits[name], dtype=int)
                            for name in ("train", "validation", "test")}
            split_arrays.update({f"{split}__{method}": arr
                                 for split, values in split_predictions.items()
                                 for method, arr in values.items()})
            np.savez_compressed(split_path, **split_arrays)
            selection["cohorts"][cohort] = {
                "observed_sha256": manifest["observed_sha256"],
                "test_patient_ids": test.tolist(),
                "prediction_path": str(path.relative_to(ROOT)),
                "prediction_sha256": digest(path),
                "split_prediction_path": str(split_path.relative_to(ROOT)),
                "split_prediction_sha256": digest(split_path),
                "selected2d": s2d_meta,
                "population_only": {"definition": protocol["population_only_definition"],
                                    "validation_factual_mse": val_pop_mse},
                "missing_fodmap_zero": alt_meta,
                "doflow": do_meta,
                "g_transformer": gt_meta,
                "g_net": gn_meta,
                "causal_transformer": ct_meta,
                "oracle_scored": False,
            }
            for method, meta in (("pruned_digest_online_ridge", s2d_meta),
                                 ("pruned_digest_population_only", {**s2d_meta, "seconds": 0.0}),
                                 ("pruned_digest_zero_imputed_sensitivity", alt_meta),
                                 ("doflow", do_meta), ("g_transformer", gt_meta),
                                 ("g_net", gn_meta), ("causal_transformer", ct_meta)):
                compute_rows.append({"cohort": cohort, "scenario": scenario, "seed": seed,
                    "model": method, "wall_seconds": float(meta.get("seconds", 0.0)),
                    "parameter_count_or_state_entries": int(meta.get("parameter_count", s2d_meta["population_coefficients_total"])),
                    "model_state_bytes": int(meta.get("model_state_bytes", 0)),
                    "device": meta.get("device", "cpu"),
                    "gpu_peak_memory_bytes": int(meta.get("gpu_peak_memory_bytes", 0)),
                    "process_peak_rss_bytes_cumulative": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)})
            print("FROZEN", cohort, "s2d", setting,
                  "GT", gt_meta["selected_setting"],
                  "GNet", gn_meta["selected_setting"],
                  "CT", ct_meta["selected_setting"], flush=True)
            (OUT / "frozen_selection.json").write_text(json.dumps(selection, indent=2) + "\n")

    expected_keys = [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS]
    if list(selection["cohorts"]) != expected_keys:
        raise RuntimeError("Not all cohort predictions have been frozen")

    # Oracle is opened only after all methods/cohorts have frozen predictions.
    per_patient = {m: {} for m in METHODS}
    records, margins = [], {m: [] for m in METHODS}
    split_records = []
    random_regrets, random_top3_regrets = [], []
    for cohort in expected_keys:
        folder, manifest, raw, contexts, actions = load_cohort(cohort)
        entry = selection["cohorts"][cohort]
        path = ROOT / entry["prediction_path"]
        if digest(path) != entry["prediction_sha256"]:
            raise ValueError(f"Prediction hash mismatch for {cohort}")
        with np.load(path) as z:
            if not np.array_equal(z["patient_ids"], np.asarray(entry["test_patient_ids"])):
                raise ValueError(f"Patient order mismatch in {cohort}")
            pred = {m: z[m] for m in METHODS}
        split_path = ROOT / entry["split_prediction_path"]
        if digest(split_path) != entry["split_prediction_sha256"]:
            raise ValueError(f"Split prediction hash mismatch for {cohort}")
        with np.load(split_path) as z:
            split_pred = {split: {m: z[f"{split}__{m}"] for m in METHODS}
                          for split in ("train", "validation", "test")}
        ids = np.asarray(manifest["splits"]["test"], int)
        # Read each oracle once; the same in-memory array serves every endpoint.
        with np.load(folder / "oracle.npz") as z:
            oracle = z["means"][ids].copy()
        true = oracle.mean(axis=-1)
        margin = np.partition(true, 1, axis=-1)[..., 1] - true.min(axis=-1)
        scenario, seed = cohort.rsplit("_", 1)
        for method, arr in pred.items():
            result = score_one(arr, oracle, raw, actions, ids)
            names = ("agreement", "top1_regret", "top3_inclusion", "top3_overlap",
                     "top3_regret", "shortlist_inclusion", "factual_mse")
            row = np.column_stack([
                result[name].mean(axis=1) if name != "factual_mse"
                else result[name].mean(axis=(1, 2)) for name in names])
            per_patient[method][cohort] = row
            margins[method].extend(zip(margin.ravel(), result["agreement"].ravel().astype(float)))
            records.append({"cohort": cohort, "scenario": scenario, "seed": int(seed),
                "method": method,
                **{name: float(result[name].mean()) for name in names[:-1]},
                "factual_mse": float(result["factual_mse"].mean()),
                "test_patients": len(ids), "test_decisions": int(result["agreement"].size)})
        with np.load(folder / "oracle.npz") as z:
            split_oracles = {split: z["means"][np.asarray(manifest["splits"][split], int)].copy()
                             for split in ("train", "validation", "test")}
        scenario, seed = cohort.rsplit("_", 1)
        for split in ("train", "validation", "test"):
            split_ids = np.asarray(manifest["splits"][split], int)
            for method, arr in split_pred[split].items():
                result = score_one(arr, split_oracles[split], raw, actions, split_ids)
                split_records.append({"cohort": cohort, "scenario": scenario,
                    "seed": int(seed), "split": split, "method": method,
                    "top1_accuracy": float(result["agreement"].mean()),
                    "top1_regret": float(result["top1_regret"].mean()),
                    "top3_accuracy": float(result["top3_inclusion"].mean()),
                    "top5_accuracy": float(result["shortlist_inclusion"].mean()),
                    "factual_mse": float(result["factual_mse"].mean()),
                    "patients": len(split_ids), "decisions": int(result["agreement"].size)})
        random_regrets.extend((true.mean(axis=-1) - true.min(axis=-1)).ravel())
        random_top3_regrets.extend((np.sort(true, axis=-1)[..., :3].mean(axis=-1) -
                                    true.min(axis=-1)).ravel())
        print("SCORED", cohort, flush=True)

    rng = np.random.default_rng(330315)
    report = {"protocol": protocol, "frozen_selection_sha256": digest(OUT / "frozen_selection.json"),
              "aggregate": {}, "by_scenario": {}, "per_cohort": records,
              "validation_adaptation_check": {}, "paired_seed_differences": {},
              "primary_tests": {}, "baseline_secondary_tests": {},
              "random_reference": {}, "margin_curves": {},
              "test_patients": len(SEEDS) * 3 * 150,
              "test_decisions": len(SEEDS) * 3 * 150 * (OBSERVATIONS_PER_PATIENT - 1)}
    metric_names = ("agreement", "top1_regret", "top3_inclusion", "top3_overlap",
                    "top3_regret", "shortlist_inclusion", "factual_mse")
    seed_means = {m: {} for m in METHODS}

    def cluster_ci(values):
        values = np.asarray(values, dtype=float)
        boot = np.asarray([rng.choice(values, len(values), replace=True).mean()
                           for _ in range(12000)])
        return np.quantile(boot, [0.025, 0.975]).tolist()

    for method in METHODS:
        for seed in SEEDS:
            seed_means[method][seed] = np.concatenate([
                per_patient[method][f"{scenario}_{seed}"] for scenario in SCENARIOS
            ]).mean(axis=0)
        mat = np.asarray([seed_means[method][seed] for seed in SEEDS])
        report["aggregate"][method] = {
            name: {"estimate": float(mat[:, j].mean()), "ci95": cluster_ci(mat[:, j])}
            for j, name in enumerate(metric_names)}
        report["by_scenario"][method] = {}
        for scenario in SCENARIOS:
            vals = np.asarray([per_patient[method][f"{scenario}_{seed}"].mean(axis=0)
                               for seed in SEEDS])
            report["by_scenario"][method][scenario] = {
                name: {"estimate": float(vals[:, j].mean()), "ci95": cluster_ci(vals[:, j])}
                for j, name in enumerate(metric_names)}
        vals = np.asarray(margins[method], float)
        report["margin_curves"][method] = []
        for ix in np.array_split(np.argsort(vals[:, 0]), 10):
            report["margin_curves"][method].append({
                "mean_oracle_margin": float(vals[ix, 0].mean()),
                "agreement": float(vals[ix, 1].mean()), "n": int(len(ix))})

    def paired_difference(reference, j, sign=1.0):
        diffs = np.asarray([sign * (seed_means["selected2d"][seed][j] -
                                    seed_means[reference][seed][j]) for seed in SEEDS])
        return {"estimate": float(diffs.mean()), "ci95": cluster_ci(diffs),
                "per_seed_differences": diffs.tolist()}

    for reference in ("population_only", "doflow", "g_transformer", "g_net",
                      "causal_transformer", "missing_fodmap_zero"):
        report["paired_seed_differences"][reference] = {
            metric: paired_difference(reference, j)
            for j, metric in enumerate(metric_names)}

    from scipy.stats import t as student_t
    def one_sided_p_greater(diffs):
        diffs = np.asarray(diffs, dtype=float)
        se = diffs.std(ddof=1) / np.sqrt(len(diffs))
        return float(student_t.sf(diffs.mean() / se, len(diffs) - 1)) if se else float(diffs.mean() <= 0)

    def holm_adjust(pvalues):
        order = np.argsort(pvalues); adjusted = np.empty(len(pvalues)); running = 0.0
        for rank, index in enumerate(order):
            running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
            adjusted[index] = running
        return adjusted

    top1_d = np.asarray([seed_means["selected2d"][s][0] - seed_means["population_only"][s][0]
                         for s in SEEDS])
    regret_d = np.asarray([seed_means["population_only"][s][1] - seed_means["selected2d"][s][1]
                           for s in SEEDS])
    pvals = [one_sided_p_greater(top1_d), one_sided_p_greater(regret_d)]
    padj = holm_adjust(pvals)
    report["primary_tests"] = {
        "direction": "Both positive values favor personalized DIGEST.",
        "top1_agreement": {**paired_difference("population_only", 0),
                           "raw_one_sided_p": pvals[0], "holm_adjusted_p": float(padj[0])},
        "regret_reduction": {"estimate": float(regret_d.mean()), "ci95": cluster_ci(regret_d),
                             "per_seed_differences": regret_d.tolist(),
                             "raw_one_sided_p": pvals[1], "holm_adjusted_p": float(padj[1])}}

    # Four architecture baselines are secondary; retain paired seed differences
    # and Holm adjustment over the eight directional endpoint tests.
    comparisons = []
    for ref in ("doflow", "g_transformer", "g_net", "causal_transformer"):
        for name, index, sign in (("top1_agreement", 0, 1.0),
                                  ("regret_reduction", 1, -1.0)):
            d = np.asarray([sign * (seed_means["selected2d"][s][index] -
                                    seed_means[ref][s][index]) for s in SEEDS])
            comparisons.append((ref, name, d, one_sided_p_greater(d)))
    secondary_adj = holm_adjust([item[3] for item in comparisons])
    report["baseline_secondary_tests"] = {}
    for i, (ref, name, d, pvalue) in enumerate(comparisons):
        report["baseline_secondary_tests"].setdefault(ref, {})[name] = {
            "estimate": float(d.mean()), "ci95": cluster_ci(d),
            "per_seed_differences": d.tolist(), "raw_one_sided_p": pvalue,
            "holm_adjusted_p": float(secondary_adj[i])}

    validation_records = []
    for cohort, entry in selection["cohorts"].items():
        persistence = entry["selected2d"]["persistence_validation_factual_mse"]
        population_val = entry["selected2d"]["population_only_validation_factual_mse"]
        for method in METHODS:
            meta = entry[method]
            if method == "selected2d":
                mse, ref, improvement = meta["validation_factual_mse"], population_val, population_val - meta["validation_factual_mse"]
            elif method == "population_only":
                mse, ref, improvement = population_val, persistence, persistence - population_val
            elif method == "missing_fodmap_zero":
                mse, ref, improvement = meta["validation_factual_mse"], persistence, persistence - meta["validation_factual_mse"]
            else:
                mse = meta.get("validation_factual_mse", meta.get("validation_factual_probability_mse"))
                ref, improvement = persistence, persistence - mse
            validation_records.append({"cohort": cohort, "method": method,
                                       "validation_mse": float(mse), "reference_mse": float(ref),
                                       "improvement": float(improvement), "improved": bool(improvement > 0)})
    report["validation_adaptation_check"] = {
        "reference": "Last-observation persistence for baselines and population-only; population-only DIGEST for personalized DIGEST.",
        "per_cohort": validation_records,
        "summary": {method: {
            "mean_validation_mse": float(np.mean([r["validation_mse"] for r in validation_records if r["method"] == method])),
            "improved_cohorts": int(sum(r["improved"] for r in validation_records if r["method"] == method)),
            "n_cohorts": int(sum(r["method"] == method for r in validation_records))}
            for method in METHODS}}
    report["random_reference"] = {
        "top1_agreement": 1 / n_foods, "top3_inclusion": 3 / n_foods,
        "shortlist_inclusion": 5 / n_foods,
        "top1_regret": float(np.mean(random_regrets)),
        "top3_regret": float(np.mean(random_top3_regrets))}
    write_report(report, records)
    with (OUT / "split_metrics_by_cohort.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(split_records[0])); w.writeheader(); w.writerows(split_records)
    with (OUT / "computational_costs_per_cohort.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compute_rows[0])); w.writeheader(); w.writerows(compute_rows)
    selection["oracle_scored"] = True
    selection["score_report_sha256"] = digest(OUT / "report.json")
    (OUT / "frozen_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(report["aggregate"], indent=2), flush=True)


def write_report(report, records):
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUT / "cohort_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    with (OUT / "summary_metrics.csv").open("w", newline="") as f:
        cols = ["method", "metric", "estimate", "ci95_low", "ci95_high"]
        writer = csv.DictWriter(f, fieldnames=cols); writer.writeheader()
        for method, metrics in report["aggregate"].items():
            for metric, item in metrics.items():
                writer.writerow({"method": method, "metric": metric,
                                 "estimate": item["estimate"],
                                 "ci95_low": item["ci95"][0], "ci95_high": item["ci95"][1]})
    with (OUT / "paired_seed_differences.csv").open("w", newline="") as f:
        cols = ["reference", "metric", "estimate_selected_minus_reference", "ci95_low", "ci95_high"]
        writer = csv.DictWriter(f, fieldnames=cols); writer.writeheader()
        for ref, metrics in report["paired_seed_differences"].items():
            for metric, item in metrics.items():
                writer.writerow({"reference": ref, "metric": metric,
                                 "estimate_selected_minus_reference": item["estimate"],
                                 "ci95_low": item["ci95"][0], "ci95_high": item["ci95"][1]})
    make_charts(report)
    write_readme(report, patient_method, digest_variant)


def make_charts(report):
    methods = list(METHODS)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    for ax, metric, title, percent in (
        (axs[0], "agreement", "Primary: top-1 agreement", True),
        (axs[1], "top1_regret", "Primary: expected top-1 regret", False),
        (axs[2], "factual_mse", "Factual next-outcome MSE", False)):
        values = np.asarray([report["aggregate"][m][metric]["estimate"] for m in methods])
        lows = np.asarray([report["aggregate"][m][metric]["ci95"][0] for m in methods])
        highs = np.asarray([report["aggregate"][m][metric]["ci95"][1] for m in methods])
        x = np.arange(len(methods)); bars = ax.bar(x, values, color=[COLORS[m] for m in methods])
        ax.errorbar(x, values, yerr=[values-lows, highs-values], fmt="none", ecolor="#222222", capsize=3)
        for bar, value in zip(bars, values):
            label = f"{value:.1%}" if percent else f"{value:.4f}"
            ax.annotate(label, (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
        ax.set_xticks(x, [LABELS[m] for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=.25); ax.margins(y=.2)
    axs[0].set_ylabel("Fraction"); axs[1].set_ylabel("Lower is better"); axs[2].set_ylabel("Probability scale")
    fig.tight_layout(); fig.savefig(OUT/"primary_comparison_intervals.png",dpi=180,bbox_inches="tight")
    fig.savefig(OUT/"primary_comparison_intervals.svg",bbox_inches="tight"); plt.close(fig)

    refs = ["population_only", "doflow", "g_transformer", "g_net", "causal_transformer"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    for ax, metric, title, mult in ((axs[0], "agreement", "Top-1 difference: DIGEST − reference", 100),
                                    (axs[1], "top1_regret", "Regret difference: DIGEST − reference", 1)):
        for i, ref in enumerate(refs):
            item = report["paired_seed_differences"][ref][metric]
            mid, lo, hi = (item["estimate"] * mult, item["ci95"][0] * mult,
                           item["ci95"][1] * mult)
            ax.errorbar(mid, i, xerr=[[mid-lo],[hi-mid]], fmt="o", capsize=4,
                        color=COLORS[ref], label=LABELS[ref])
        ax.axvline(0,color="black",lw=1); ax.set_yticks(np.arange(len(refs)),[LABELS[r] for r in refs])
        ax.set_title(title); ax.grid(axis="x",alpha=.25)
    axs[0].set_xlabel("Percentage points; positive favors DIGEST")
    axs[1].set_xlabel("Burden units; negative favors DIGEST")
    fig.tight_layout(); fig.savefig(OUT/"paired_primary_differences.png",dpi=180,bbox_inches="tight")
    fig.savefig(OUT/"paired_primary_differences.svg",bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, metric, title in ((axs[0], "top3_inclusion", "Top-3 inclusion (secondary)"),
                              (axs[1], "shortlist_inclusion", "Top-5 shortlist inclusion (secondary)")):
        vals=[report["aggregate"][m][metric]["estimate"] for m in methods]
        lo=[report["aggregate"][m][metric]["ci95"][0] for m in methods]
        hi=[report["aggregate"][m][metric]["ci95"][1] for m in methods]
        x=np.arange(len(methods)); ax.bar(x,vals,color=[COLORS[m] for m in methods])
        ax.errorbar(x,vals,yerr=[np.array(vals)-lo,np.array(hi)-vals],fmt="none",ecolor="#222",capsize=3)
        ax.axhline(3/36 if metric=="top3_inclusion" else 5/36,color="black",ls="--",label="Uniform random")
        ax.set_xticks(x,[LABELS[m] for m in methods],rotation=35,ha="right",fontsize=8)
        ax.set_title(title); ax.set_ylabel("Fraction"); ax.grid(axis="y",alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"secondary_shortlist_intervals.png",dpi=180,bbox_inches="tight")
    fig.savefig(OUT/"secondary_shortlist_intervals.svg",bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5,5.5))
    for method in methods:
        curve=report["margin_curves"][method]
        ax.plot([r["mean_oracle_margin"] for r in curve],[r["agreement"] for r in curve],
                marker="o",label=LABELS[method],color=COLORS[method])
    ax.set(xlabel="Oracle top-two burden margin",ylabel="Top-1 agreement",ylim=(0,1),
           title="Agreement by oracle margin (computed in the single oracle pass)")
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(OUT/"margin_curve.png",dpi=180,bbox_inches="tight")
    fig.savefig(OUT/"margin_curve.svg",bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1,2,figsize=(13,5))
    for ax, metric, title in ((axs[0],"agreement","Top-1 agreement by scenario"),
                              (axs[1],"top1_regret","Top-1 regret by scenario")):
        x=np.arange(len(SCENARIOS)); width=.11
        for j,m in enumerate(methods):
            vals=[report["by_scenario"][m][s][metric]["estimate"] for s in SCENARIOS]
            ax.bar(x+(j-(len(methods)-1)/2)*width,vals,width,label=LABELS[m],color=COLORS[m])
        ax.set_xticks(x,[s.replace("_"," ").title() for s in SCENARIOS]); ax.set_title(title)
        ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Fraction"); axs[1].set_ylabel("Lower is better")
    axs[1].legend(fontsize=7,ncol=2); fig.tight_layout()
    fig.savefig(OUT/"by_scenario.png",dpi=180,bbox_inches="tight"); fig.savefig(OUT/"by_scenario.svg",bbox_inches="tight"); plt.close(fig)


def write_readme(report, patient_method, digest_variant):
    lines = ["# v5 development comparison", "",
        f"DIGEST architecture: `{digest_variant}`. See `protocol.json` for the exact implementation and feature map.", "",
        f"Status: development analysis on previously examined v5 seeds; {len(SEEDS)} seed clusters, 3 scenarios, 150 held-out patients per scenario/cohort ({report['test_patients']} held-out patients; {report['test_decisions']} one-step decisions). These results are not independent confirmation. Outcomes are synthetic benchmark results, not clinical evidence.", "",
        f"This is an exploratory development comparison using previously examined seeds, with patient adaptation `{patient_method}`. Top-1 agreement and regret are reported with paired seed-cluster intervals and Holm-adjusted tests for continuity, but they do not support an independent confirmatory claim. DoFlow and neural adaptations remain secondary comparisons; Top-3 inclusion, overlap, Top-5 inclusion, and factual MSE are also reported. See `protocol.json` for the run manifest.", "",
        "## Aggregate results", "",
        "Intervals are 95% percentile bootstrap intervals over seed clusters, preserving all three scenarios within each cluster.", "",
        "| Model | Top-1 agreement | Top-1 regret | Top-3 inclusion | Top-5 shortlist | Factual MSE |", "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        row=report["aggregate"][m]
        lines.append(f"| {LABELS[m]} | {row['agreement']['estimate']:.1%} [{row['agreement']['ci95'][0]:.1%}, {row['agreement']['ci95'][1]:.1%}] | {row['top1_regret']['estimate']:.5f} [{row['top1_regret']['ci95'][0]:.5f}, {row['top1_regret']['ci95'][1]:.5f}] | {row['top3_inclusion']['estimate']:.1%} | {row['shortlist_inclusion']['estimate']:.1%} | {row['factual_mse']['estimate']:.5f} |")
    primary=report["primary_tests"]
    lines += ["", "## Co-primary paired results", "",
        f"Top-1 DIGEST minus population-only: {primary['top1_agreement']['estimate']*100:.2f} pp (95% CI {primary['top1_agreement']['ci95'][0]*100:.2f} to {primary['top1_agreement']['ci95'][1]*100:.2f}); Holm-adjusted one-sided p={primary['top1_agreement']['holm_adjusted_p']:.4g}.",
        f"Regret reduction (population-only minus DIGEST): {primary['regret_reduction']['estimate']:.5f} (95% CI {primary['regret_reduction']['ci95'][0]:.5f} to {primary['regret_reduction']['ci95'][1]:.5f}); Holm-adjusted one-sided p={primary['regret_reduction']['holm_adjusted_p']:.4g}.", "",
        "All individual seed-cluster differences are saved in `paired_seed_differences.csv` and the JSON report. Baseline contrasts include all per-seed differences and Holm-adjusted secondary tests.", "",
        "## Validation-only adaptation check", "",
        "DIGEST personalization is compared with its same-fit population-only version. Other models are compared with last-observation persistence on validation patients. These are factual-only validation diagnostics; the selected model's validation score is subject to selection optimism.", "",
        "| Model | Mean validation MSE | Cohorts improving over reference |", "|---|---:|---:|"]
    for m, v in report["validation_adaptation_check"]["summary"].items():
        lines.append(f"| {LABELS[m]} | {v['mean_validation_mse']:.6f} | {v['improved_cohorts']}/{v['n_cohorts']} |")
    lines += ["", "## Frozen input and missingness rules", "",
        "All models receive the same 16 menu-centered numerical food descriptors and the same time scalar plus four baseline drivers (GI abdominal pain, GI bloating, MH depressed mood, MH stress). The other 16 baseline columns are zeroed. G-Transformer/G-Net action identity embeddings are disabled; Causal Transformer uses food descriptors in its treatment streams, with action index used only for factual loss and its treatment-prediction regularizer.", "",
        "Primary catalog handling leaves unavailable numeric values at the menu mean (standardized zero); there is no separate missingness indicator, and the simulator gives no effect to unmeasured components. The sensitivity refits/reselects DIGEST after zero-gram imputation for missing quantitative FODMAP components, retaining the primary fixed standardization constants. Its oracle score is a robustness stress test against the original simulated outcomes.", "",
        f"The population-only reference uses the same train-fitted pruned population model and validation-selected hyperparameters as DIGEST ({patient_method}), but no patient-specific food-response correction. This architecture has no exposure-memory state.", "",
        f"Patient adaptation for this run: `{patient_method}`. `online_ridge` recomputes per-patient food-response residual coefficients from prior factual transitions; `none` disables this correction. The selected run settings and grids are recorded in `protocol.json` and `frozen_selection.json`.", "",
        "## Charts", "",
        "![Primary comparison with intervals](primary_comparison_intervals.png)", "",
        "![Paired primary differences](paired_primary_differences.png)", "",
        "![Top-3 and shortlist endpoints](secondary_shortlist_intervals.png)", "",
        "![Scenario results](by_scenario.png)", "",
        "![Margin curve](margin_curve.png)", "",
        "## Ceiling and interpretation", "",
        "No v5 simulator-aware filter was built for this confirmation. The available ground-truth/filter audit is for v4 and is not a v5 ceiling or reference line. Oracle outcomes were opened once per cohort after all prediction files were frozen; all endpoints and margin curves were computed from that single read.", "",
        "G-Transformer, G-Net, Causal Transformer, and DoFlow are benchmark adaptations rather than full reproductions of their upstream systems. Their grids and epoch budgets are fixed in the preregistered protocol.", ""]
    (OUT / "README.md").write_text("\n".join(lines))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output directory (default is separate per patient method).")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--patient-method", choices=s2d.PATIENT_METHODS,
                        default=s2d.DEFAULT_PATIENT_METHOD,
                        help="Patient response adaptation (default: online_ridge).")
    parser.add_argument("--digest-variant", choices=("trimmed_147", "paper_195"),
                        default="trimmed_147",
                        help="DIGEST architecture; paper_195 selects the paper-associated 195-feature model.")
    args = parser.parse_args(argv)
    run(args.data, args.output, args.seeds, args.patient_method, args.digest_variant)


if __name__ == "__main__":
    main()
