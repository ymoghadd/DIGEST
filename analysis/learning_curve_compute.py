"""Learning curves for DIGEST over the number of training patients.

Usage: python -P -E learning_curve_compute.py DATASET_DIR REPO_ROOT OUT_CSV

For each cohort, training patients are subsampled into nested subsets (three
random orders per size; the full training set is used once). Population ridge and the
online-ridge penalty are reselected on the full validation split by factual MSE,
exactly as in the main run. Test patients and oracle scoring are unchanged.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
SIZES = (10, 25, 50, 100, 200, 350, 700)
REPLICATES = 3
POP_RIDGES = (10.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("pruned_digest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(pred, truth, raw, act, ids):
    predicted = pred.mean(-1)
    chosen = np.take_along_axis(truth, predicted.argmin(-1)[..., None], -1)[..., 0]
    optimum = truth.min(-1)
    n = pred.shape[1]
    idx = (np.arange(len(ids))[:, None], np.arange(n)[None, :], act[ids, 1:])
    return {"top1": float((chosen <= optimum + 1e-8).mean()),
            "regret": float((chosen - optimum).mean()),
            "factual_mse": float(((pred[idx] - raw[ids, 1:, -2:]) ** 2).mean())}


def main():
    data, repo, out = map(Path, sys.argv[1:4])
    m = load_model(repo)
    foods, _ = m.catalog_features(json.loads((data / "food_catalog.json").read_text()))
    rows = []
    for scen in SCENARIOS:
        for seed in SEEDS:
            folder = data / f"{scen}_{seed}"
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(splits[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                truth = z["means"][test].mean(-1)
            for rep in range(REPLICATES):
                order = np.random.default_rng(seed * 10 + rep).permutation(train)
                for size in SIZES:
                    if size == len(train) and rep > 0:
                        continue
                    sub = order[:size]
                    best = {"gbdt": None, "population_only": None}
                    for ridge in POP_RIDGES:
                        model = m.fit_population(raw, ctx, act, sub, foods, ridge)
                        pop = m.predict_population_only(raw, ctx, act, val, foods, model)
                        mse = m.factual_mse(pop, raw, act, val)
                        if best["population_only"] is None or mse < best["population_only"][0]:
                            best["population_only"] = (mse, model, None)
                        for lam in PATIENT_LAMBDAS:
                            vp = m.predict(raw, ctx, act, val, foods, model, lam)
                            mse = m.factual_mse(vp, raw, act, val)
                            if best["gbdt"] is None or mse < best["gbdt"][0]:
                                best["gbdt"] = (mse, model, lam)
                    for method, (_, model, lam) in best.items():
                        pred = (m.predict(raw, ctx, act, test, foods, model, lam) if lam
                                else m.predict_population_only(raw, ctx, act, test, foods, model))
                        rows.append({"scenario": scen, "seed": seed, "replicate": rep,
                                     "n_train": size, "method": method, "lambda": lam or "",
                                     **score(pred, truth, raw, act, test)})
            print(scen, seed, "done", flush=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
