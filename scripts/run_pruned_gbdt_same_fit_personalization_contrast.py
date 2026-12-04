#!/usr/bin/env python3
"""Score Pruned GBDT with and without its correction on the same frozen fit.

Reconstructs each saved population fit using its already-selected ridge
penalty, verifies that online-ridge predictions match the archived test
predictions, then scores population-only predictions (theta=0) without
reselecting or refitting any hyperparameters. Runs on v5 development and
seed-605 cohorts. Both datasets have previously been oracle-scored, so this
is a post-selection paired analysis, not independent confirmation.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import pruned_digest_nutrition_fodmap_v5 as model

BASE = ROOT / "comparisons/food_recommendation_augmented"
CATALOG = json.loads((BASE / "dataset_nutrition_fodmap_v5/food_catalog.json").read_text())
FOODS, _ = model.catalog_features(CATALOG)
SCENARIOS = ("no_predictive", "weak", "moderate")
METRICS = ("top1_agreement", "top3_inclusion", "top5_inclusion",
           "top1_regret", "factual_mse")
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261030

RUNS = {
    "development_303": {
        "seeds": tuple(range(303101, 303116)),
        "data": BASE / "dataset_nutrition_fodmap_v5",
        "reference": BASE / "results_nutrition_fodmap_v5/gbdt_pruned_components_comparison",
        "prediction_key": "selected2d_pruned",
        "selection_key": "cohorts",
    },
    "evaluation_605": {
        "seeds": tuple(range(605101, 605146)),
        "data": BASE / "dataset_nutrition_fodmap_v5_confirmatory_seed605",
        "reference": BASE / "results_nutrition_fodmap_v5_confirmatory_seed605/single_step_results/pruned_gbdt_online_ridge",
        "prediction_key": "pruned_gbdt_online_ridge",
        "selection_key": "cohorts",
    },
}
OUT = BASE / "results_nutrition_fodmap_v5_confirmatory_seed605/same_fit_personalization_contrast"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def score(pred, truth, raw, actions, ids):
    """Per-patient/decision metrics; truth is oracle means [N,T,J,2]."""
    pred_burden = pred.mean(axis=-1)
    truth_burden = truth.mean(axis=-1)
    choice = pred_burden.argmin(axis=-1)
    oracle_choice = truth_burden.argmin(axis=-1)
    chosen_truth = np.take_along_axis(truth_burden, choice[..., None], axis=-1)[..., 0]
    best_truth = truth_burden.min(axis=-1)
    order = np.argsort(pred_burden, axis=-1)
    top3 = np.any(order[..., :3] == oracle_choice[..., None], axis=-1)
    top5 = np.any(order[..., :5] == oracle_choice[..., None], axis=-1)
    factual = pred[np.arange(len(ids))[:, None],
                   np.arange(pred.shape[1])[None, :],
                   actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    factual_mse = np.mean((factual - target) ** 2, axis=-1)
    return {
        "top1_agreement": (chosen_truth <= best_truth + 1e-8).astype(float),
        "top3_inclusion": top3.astype(float),
        "top5_inclusion": top5.astype(float),
        "top1_regret": chosen_truth - best_truth,
        "factual_mse": factual_mse,
    }


def predict_population_logits_vectorized(raw, contexts, ids, foods, fitted):
    """Return all-candidate population logits for a cohort in vectorized form."""
    ids = np.asarray(ids, dtype=int)
    foods = np.asarray(foods, dtype=float)
    n_steps, n_foods = raw.shape[1] - 1, len(foods)
    pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
    base = np.concatenate([
        foods,
        np.maximum(foods, 0.0),
        foods * foods,
        foods[:, pair_i] * foods[:, pair_j],
    ], axis=1)
    drivers = np.asarray(contexts[ids, 0, -20:])[:, [0, 1, 7, 9]]
    output = np.empty((len(ids), n_steps, n_foods, 2), dtype=np.float64)
    for t in range(n_steps):
        state = raw[ids, t, -2:]
        ell = model.logit(state)
        context = np.asarray(contexts[ids, t, 0], dtype=float)
        common = np.concatenate([
            np.ones((len(ids), 1)), ell, np.tanh(ell),
            (ell[:, :1] * ell[:, 1:2]), context[:, None], drivers,
        ], axis=1)
        context_food = context[:, None, None] * foods[None, :, :]
        # Match make_design's feature order: raw, positive, square,
        # food-by-context, then pairwise products.
        food_features = np.concatenate([
            np.broadcast_to(foods[None, :, :], (len(ids), n_foods, foods.shape[1])),
            np.broadcast_to(np.maximum(foods, 0.0)[None, :, :], (len(ids), n_foods, foods.shape[1])),
            np.broadcast_to((foods * foods)[None, :, :], (len(ids), n_foods, foods.shape[1])),
            context_food,
            np.broadcast_to((foods[:, pair_i] * foods[:, pair_j])[None, :, :],
                            (len(ids), n_foods, len(pair_i))),
        ], axis=2)
        food_features -= food_features.mean(axis=1, keepdims=True)
        design = np.concatenate([
            np.broadcast_to(common[:, None, :], (len(ids), n_foods, common.shape[1])),
            food_features,
        ], axis=2)
        standardized = (design - fitted["center"]) / fitted["scale"]
        logits = np.einsum("nfk,kq->nfq", standardized, fitted["weights"])
        output[:, t] = logits
    return output


def probabilities_from_logits(logits, fitted):
    return model.sigmoid(
        logits / np.sqrt(1.0 + np.pi * fitted["noise"][None, None, None, :] / 8.0)
    ).astype(np.float32)


def predict_online_ridge_vectorized(raw, actions, ids, foods, fitted, patient_lambda,
                                    population_logits):
    """Recreate prefix online-ridge predictions using batched patient solves."""
    ids = np.asarray(ids, dtype=int)
    n_patients, n_steps, n_foods, n_heads = population_logits.shape
    logged = actions[ids, 1:n_steps + 1].astype(int)
    targets = model.logit(raw[ids, 1:n_steps + 1, -2:])
    patient_index = np.arange(n_patients)[:, None]
    time_index = np.arange(n_steps)[None, :]
    factual_population = population_logits[patient_index, time_index, logged]
    residuals = targets - factual_population
    output = np.empty_like(population_logits, dtype=np.float32)
    penalty = float(patient_lambda) * np.eye(foods.shape[1])
    for t in range(n_steps):
        if t == 0:
            corrected = population_logits[:, t]
        else:
            history_x = foods[logged[:, :t]]
            history_y = residuals[:, :t]
            gram = np.einsum("nti,ntj->nij", history_x, history_x) + penalty[None, :, :]
            rhs = np.einsum("nti,ntq->niq", history_x, history_y)
            coefficients = np.linalg.solve(gram, rhs)
            patient_logits = np.einsum("fi,niq->nfq", foods, coefficients)
            corrected = population_logits[:, t] + patient_logits
        output[:, t] = probabilities_from_logits(corrected[:, None, :, :], fitted)[:, 0]
    return output


def cluster_metric_rows(cohort_rows, seeds):
    result = {}
    for seed in seeds:
        entries = [r for r in cohort_rows if r["seed"] == seed]
        if len(entries) != len(SCENARIOS):
            raise RuntimeError(f"Expected three scenario cohorts for seed {seed}")
        result[seed] = {
            mode: {metric: float(np.mean([r[mode][metric] for r in entries]))
                   for metric in METRICS}
            for mode in ("personalized", "population_only")
        }
    return result


def mean_ci(values, rng):
    values = np.asarray(values, dtype=float)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))
    boot = values[draws].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci95": [float(v) for v in np.quantile(boot, [0.025, 0.975])]}


def run_one(name, config):
    reference = config["reference"]
    frozen = json.loads((reference / "frozen_selection.json").read_text())
    pred_dir = OUT / name / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    cohorts_meta, score_rows = {}, []
    expected = [f"{s}_{seed}" for s in SCENARIOS for seed in config["seeds"]]

    # Reconstruct each population fit with the frozen selected penalty and
    # freeze theta=0 predictions for every cohort before oracle scoring.
    for cohort in expected:
        scenario, seed_text = cohort.rsplit("_", 1)
        seed = int(seed_text)
        folder = config["data"] / cohort
        observed = read_npz(folder / "observed.npz")
        manifest = json.loads((folder / "manifest.json").read_text())
        splits = manifest["splits"]
        train_ids = np.asarray(splits["train"], dtype=int)
        test_ids = np.asarray(splits["test"], dtype=int)
        selection = frozen[config["selection_key"]][cohort]
        selected = selection["selected"]
        if not np.array_equal(test_ids, np.asarray(selection["test_patient_ids"], dtype=int)):
            raise RuntimeError(f"Frozen test-ID mismatch in {cohort}")
        ridge = float(selected["population_ridge"])
        patient_lambda = float(selected["patient_lambda"])
        fitted = model.fit_population(observed["raw"], observed["contexts"],
                                      observed["actions"], train_ids, FOODS, ridge)

        reference_file = reference / "predictions" / f"{cohort}.npz"
        saved = read_npz(reference_file)
        if not np.array_equal(saved["patient_ids"], test_ids):
            raise RuntimeError(f"Archived prediction IDs mismatch in {cohort}")
        archived_full = saved[config["prediction_key"]]
        population_logits = predict_population_logits_vectorized(
            observed["raw"], observed["contexts"], test_ids, FOODS, fitted)
        reconstructed_full = predict_online_ridge_vectorized(
            observed["raw"], observed["actions"], test_ids, FOODS, fitted,
            patient_lambda, population_logits)
        verification_diff = float(np.max(np.abs(reconstructed_full - archived_full)))
        if not np.allclose(reconstructed_full, archived_full, rtol=0.0, atol=1e-6):
            raise RuntimeError(f"Reconstructed full predictions mismatch in {cohort}: {verification_diff}")
        pop_only = probabilities_from_logits(population_logits[:, :, :, :], fitted)
        pop_path = pred_dir / f"{cohort}.npz"
        np.savez_compressed(pop_path, patient_ids=test_ids,
                            population_only=pop_only, personalized=archived_full)
        cohorts_meta[cohort] = {
            "scenario": scenario, "seed": seed,
            "population_ridge_frozen": ridge,
            "patient_lambda_frozen": patient_lambda,
            "population_coefficients_reconstructed_from_factual_training_rows_with_frozen_ridge": True,
            "population_only_definition": "same fitted population coefficients and residual variance; patient correction set to zero",
            "personalized_prediction_verification_max_abs_difference": verification_diff,
            "archived_personalized_prediction_sha256": sha256(reference_file),
            "observed_sha256": sha256(folder / "observed.npz"),
            "population_only_prediction_sha256": sha256(pop_path),
            "test_patient_ids": test_ids.tolist(),
        }

    # Score only after all population-only prediction archives are frozen.
    for cohort in expected:
        scenario, seed_text = cohort.rsplit("_", 1)
        seed = int(seed_text)
        folder = config["data"] / cohort
        observed = read_npz(folder / "observed.npz")
        test_ids = np.asarray(cohorts_meta[cohort]["test_patient_ids"], dtype=int)
        with np.load(folder / "oracle.npz", allow_pickle=False) as z:
            truth = z["means"][test_ids].copy()
        predictions = read_npz(pred_dir / f"{cohort}.npz")
        cohort_record = {"cohort": cohort, "scenario": scenario, "seed": seed}
        for mode in ("personalized", "population_only"):
            scored = score(predictions[mode], truth, observed["raw"],
                           observed["actions"], test_ids)
            cohort_record[mode] = {metric: float(np.mean(values))
                                   for metric, values in scored.items()}
        score_rows.append(cohort_record)

    seed_rows = cluster_metric_rows(score_rows, config["seeds"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = {"n_seed_clusters": len(config["seeds"]), "n_cohorts": len(expected),
               "test_patients": sum(len(cohorts_meta[c]["test_patient_ids"]) for c in expected),
               "test_decisions": sum(len(cohorts_meta[c]["test_patient_ids"]) * 29 for c in expected),
               "absolute_seed_cluster_summary": {}, "paired_personalized_minus_population_only": {}}
    for mode in ("personalized", "population_only"):
        summary["absolute_seed_cluster_summary"][mode] = {
            metric: mean_ci([seed_rows[s][mode][metric] for s in config["seeds"]], rng)
            for metric in METRICS}
    for metric in METRICS:
        diffs = [seed_rows[s]["personalized"][metric] - seed_rows[s]["population_only"][metric]
                 for s in config["seeds"]]
        summary["paired_personalized_minus_population_only"][metric] = mean_ci(diffs, rng)
    return {"summary": summary, "cohorts": cohorts_meta,
            "cohort_scores": score_rows, "seed_cluster_scores": [
                {"seed": s, **{f"{mode}_{metric}": seed_rows[s][mode][metric]
                               for mode in ("personalized", "population_only")
                               for metric in METRICS}}
                for s in config["seeds"]]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "Same-fit paired re-scoring; descriptive post-selection analysis, not independent confirmation.",
        "contrast": "Use each cohort's saved selected population ridge penalty and online-ridge penalty. Reconstruct the identical population coefficients, verify the personalized output matches the archived prediction, and set only the patient correction to zero for the population-only prediction. No hyperparameter reselection.",
        "metrics": "Top-3/top-5 inclusion means the oracle-best food is among the model's k lowest-predicted-burden foods.",
        "bootstrap": f"Paired percentile bootstrap over seed clusters, preserving the three scenarios within each seed; {BOOTSTRAP_DRAWS} draws.",
        "oracle_history": "The 303 development oracles were used in architecture selection; seed-605 oracle outcomes were previously opened in an earlier analysis. Both results are post-selection.",
        "source_profile_overlap": "Source baseline/phenotype rows were sampled with replacement before splitting; synthetic patient IDs are disjoint but source profiles can overlap.",
        "runs": {},
    }
    for name, config in RUNS.items():
        result = run_one(name, config)
        (OUT / name).mkdir(parents=True, exist_ok=True)
        (OUT / name / "report.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
        (OUT / name / "frozen_fit_verification.json").write_text(
            json.dumps(result["cohorts"], indent=2) + "\n")
        for filename, rows in (("cohort_metrics.csv", result["cohort_scores"]),
                               ("seed_cluster_metrics.csv", result["seed_cluster_scores"])):
            with (OUT / name / filename).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
        report["runs"][name] = result["summary"]
        print(name, json.dumps(result["summary"]["paired_personalized_minus_population_only"], sort_keys=True))
    (OUT / "protocol.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "README.md").write_text(make_readme(report))


def make_readme(report):
    lines = [
        "# Same-fit Pruned GBDT personalization contrast", "",
        "This analysis compares archived Pruned GBDT predictions with predictions from the same frozen population fit and the patient correction set to zero. The saved population ridge setting is reused for each cohort; no hyperparameters are retuned. Reconstructed personalized predictions were checked against the archived arrays before scoring.", "",
        "Both datasets have previously been oracle-scored. The 303 results are from examined development cohorts used in architecture selection. The 605 oracle had also been opened in an earlier analysis. These results are post-selection descriptive analyses, not independent confirmation. Source baseline/phenotype profiles overlap across patient splits because source rows were sampled with replacement before splitting.", "",
        "Top-3/top-5 inclusion means the oracle-best food appears among the model's three/five lowest-predicted-burden foods. Paired differences are personalized minus population-only; positive agreement/inclusion and negative regret/MSE favor personalization. Intervals are 95% percentile bootstrap intervals over seed clusters, retaining all three scenarios within each cluster.", "",
    ]
    for name, label in (("development_303", "Development cohorts (303)"),
                        ("evaluation_605", "Seed-605 evaluation cohorts")):
        s = report["runs"][name]
        lines += [f"## {label}", "", f"{s['n_cohorts']} cohorts; {s['n_seed_clusters']} seed clusters; {s['test_patients']} test patients; {s['test_decisions']} test decisions.", "",
                  "| Metric | Personalized | Population-only (same fit) | Paired difference (95% CI) |", "|---|---:|---:|---:|"]
        for metric, display, scale, digits in (
            ("top1_agreement", "Top-1 agreement (%)", 100, 2),
            ("top3_inclusion", "Top-3 inclusion (%)", 100, 2),
            ("top5_inclusion", "Top-5 inclusion (%)", 100, 2),
            ("top1_regret", "Top-1 regret", 1, 5),
            ("factual_mse", "Factual MSE", 1, 5)):
            a = s["absolute_seed_cluster_summary"]["personalized"][metric]
            b = s["absolute_seed_cluster_summary"]["population_only"][metric]
            d = s["paired_personalized_minus_population_only"][metric]
            def fmt(v): return f"{v*scale:.{digits}f}"
            lines.append(f"| {display} | {fmt(a['mean'])} [{fmt(a['ci95'][0])}, {fmt(a['ci95'][1])}] | {fmt(b['mean'])} [{fmt(b['ci95'][0])}, {fmt(b['ci95'][1])}] | {fmt(d['mean'])} [{fmt(d['ci95'][0])}, {fmt(d['ci95'][1])}] |")
        lines.append("")
    lines += ["Per-cohort and per-seed results, selected frozen settings, prediction archives, and hashes are saved alongside this report.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
