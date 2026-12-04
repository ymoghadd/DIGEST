#!/usr/bin/env python3
"""Focused reproduction of paper-associated 195-feature DIGEST v5 results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import pruned_digest_nutrition_fodmap_v5 as digest195

DATA_DEFAULT = ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients"
OUT_DEFAULT = ROOT / "comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients_seed303_paper_195_digest_only"
SCENARIOS = ("no_predictive", "weak", "moderate")


def filtered_contexts(contexts):
    contexts = np.asarray(contexts, dtype=float).copy()
    baseline = contexts[..., -20:]
    keep = np.zeros(20, dtype=bool)
    keep[[0, 1, 7, 9]] = True
    baseline[..., ~keep] = 0.0
    return contexts


def read_cohort(data, cohort):
    folder = data / cohort
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = (z[k] for k in ("raw", "contexts", "actions"))
    return folder, manifest, raw, filtered_contexts(contexts), actions


def score(pred, oracle):
    truth = oracle.mean(axis=-1)
    decision = pred.mean(axis=-1).argmin(axis=-1)
    chosen = np.take_along_axis(truth, decision[..., None], axis=-1)[..., 0]
    optimum = truth.min(axis=-1)
    return (chosen <= optimum + 1e-8), chosen - optimum


def run(data, output, seeds):
    data, output = data.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, _ = digest195.catalog_features(catalog)
    rows, agreement_all, regret_all = [], [], []
    for scenario in SCENARIOS:
        for seed in seeds:
            cohort = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions = read_cohort(data, cohort)
            splits = manifest["splits"]
            train = np.asarray(splits["train"], dtype=int)
            val = np.asarray(splits["validation"], dtype=int)
            test = np.asarray(splits["test"], dtype=int)
            fits = {}
            candidates = []
            for population_ridge in digest195.POPULATION_RIDGES:
                fit = digest195.fit_population(raw, contexts, actions, train,
                                               foods, population_ridge)
                fits[population_ridge] = fit
                for patient_lambda in digest195.ONLINE_RIDGE_LAMBDAS:
                    val_pred = digest195.predict(
                        raw, contexts, actions, val, foods, fit,
                        patient_lambda=patient_lambda, method="online_ridge")
                    val_mse = digest195.factual_mse(val_pred, raw, actions, val)
                    candidates.append((val_mse, population_ridge,
                                       patient_lambda))
            val_mse, population_ridge, patient_lambda = min(candidates)
            model = fits[population_ridge]
            test_pred = digest195.predict(
                raw, contexts, actions, test, foods, model,
                patient_lambda=patient_lambda, method="online_ridge")
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"][test]
            agreement, regret = score(test_pred, oracle)
            agreement_all.extend(agreement.ravel().astype(float).tolist())
            regret_all.extend(regret.ravel().astype(float).tolist())
            rows.append({
                "cohort": cohort,
                "seed": seed,
                "scenario": scenario,
                "population_feature_count": int(model["feature_count"]),
                "population_ridge": float(population_ridge),
                "patient_lambda": float(patient_lambda),
                "validation_factual_mse": float(val_mse),
                "test_decisions": int(agreement.size),
                "top1_agreement": float(agreement.mean()),
                "top1_regret": float(regret.mean()),
            })
            print(f"DONE {cohort}: top1={agreement.mean():.4%} regret={regret.mean():.6f} "
                  f"ridge={population_ridge:g}/{patient_lambda:g}", flush=True)

    with (output / "cohort_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "model": "paper-associated 195-feature DIGEST with online ridge",
        "dataset": str(data),
        "cohorts": len(rows),
        "test_decisions": len(agreement_all),
        "top1_agreement": float(np.mean(agreement_all)),
        "top1_regret": float(np.mean(regret_all)),
        "cohort_top1_mean": float(np.mean([row["top1_agreement"] for row in rows])),
        "cohort_regret_mean": float(np.mean([row["top1_regret"] for row in rows])),
        "validation_selection": "Minimum factual logged-action probability MSE over the population-ridge x patient-ridge grid.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "protocol.json").write_text(json.dumps({
        "model_module": "digest.synthetic.pruned_digest_nutrition_fodmap_v5",
        "architecture": "195 population features (11 shared + 184 food nonlinear basis) and 16-feature factual-prefix online-ridge personalization",
        "population_ridges": list(digest195.POPULATION_RIDGES),
        "patient_ridges": list(digest195.ONLINE_RIDGE_LAMBDAS),
        "split_source": "cohort manifest; patient-disjoint train/validation/test",
        "evaluation": "Test oracle expected outcomes; 36 candidate actions; equal GI/MH burden.",
        "cohorts": [row["cohort"] for row in rows],
        "summary": summary,
    }, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(303101, 303116))
    args = parser.parse_args()
    run(args.data, args.output, args.seeds)


if __name__ == "__main__":
    main()
