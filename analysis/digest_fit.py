"""Fit DIGEST (195 features, online ridge) on every cohort of a dataset.

Usage: python -P -E digest_fit.py DATASET_DIR RESULTS_DIR REPO_ROOT [SCENARIO ...]

Selection follows the comparison runner: the population ridge penalty {10, 100}
and the patient penalty {1, 10, 100, 1000} are chosen jointly by factual
validation probability MSE (ties broken toward the first grid entry). Test
predictions are saved before anything else; oracle files are never opened.
Writes RESULTS_DIR/gbdt_pruned_components_comparison/predictions/{cohort}.npz
(key selected2d_pruned) and selection_{scenario}.json.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = tuple(range(303101, 303116))
POP_RIDGES = (10.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("digest_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    data, results, repo = map(Path, sys.argv[1:4])
    scenarios = sys.argv[4:] or ["no_predictive", "weak", "moderate"]
    m = load_model(repo)
    foods, _ = m.catalog_features(json.loads((data / "food_catalog.json").read_text()))
    out = results / "gbdt_pruned_components_comparison"
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for scen in scenarios:
        selections = {}
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(splits[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            t0 = time.perf_counter()
            cands, cache = [], {}
            for ridge in POP_RIDGES:
                model = m.fit_population(raw, ctx, act, train, foods, ridge)
                cache[ridge] = model
                for lam in PATIENT_LAMBDAS:
                    vp = m.predict(raw, ctx, act, val, foods, model, lam)
                    cands.append({"population_ridge": ridge, "patient_lambda": lam,
                                  "validation_factual_mse": m.factual_mse(vp, raw, act, val)})
            chosen = min(cands, key=lambda c: (c["validation_factual_mse"], POP_RIDGES.index(c["population_ridge"]),
                                               PATIENT_LAMBDAS.index(c["patient_lambda"])))
            fit_seconds = time.perf_counter() - t0
            model = cache[chosen["population_ridge"]]
            t1 = time.perf_counter()
            pred = m.predict(raw, ctx, act, test, foods, model, chosen["patient_lambda"])
            predict_seconds = time.perf_counter() - t1
            np.savez_compressed(out / "predictions" / f"{cohort}.npz", selected2d_pruned=pred, patient_ids=test)
            selections[cohort] = {"selected": chosen, "grid": cands, "fit_and_selection_seconds": fit_seconds,
                                  "test_prediction_seconds": predict_seconds,
                                  "test_decisions": int(pred.shape[0] * pred.shape[1]),
                                  "population_coefficients": int(model["weights"].size),
                                  "patient_coefficients_per_patient": int(2 * foods.shape[1])}
            print(cohort, chosen, f"{fit_seconds:.0f}s", flush=True)
        (out / f"selection_{scen}.json").write_text(json.dumps(selections, indent=1))


if __name__ == "__main__":
    main()
