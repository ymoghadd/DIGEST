"""Alternative personalization baselines on the 1,000-patient benchmark.

Usage: python -P -E alternatives_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ

Variants (all use only factual outcomes observed before each decision, and tune
their penalty by factual validation MSE, exactly as DIGEST does):

  per_food          DIGEST's fitted population model plus a per-patient, per-food
                    offset: b_ijq = sum of the patient's residuals on food j /
                    (n_ij + lambda). Foods the patient has not logged get no
                    correction, so nothing is shared across foods.
  {m}_plus_patient  Each neural baseline m with DIGEST's online-ridge patient layer
                    over the 16 food descriptors, fitted to the baseline's own
                    logit residuals and added on the logit scale.

Writes per-decision top1/top3/top5/regret/sqerr in the same row order as
main_results_compute.py (scenario, seed, test patient, decision), plus the
selected penalties.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
BASELINES = ("doflow", "g_transformer", "g_net", "causal_transformer")
PER_FOOD_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("digest_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def population_logits(m, raw, ctx, ids, foods, model):
    out = np.empty((len(ids), raw.shape[1] - 1, len(foods), 2))
    for r, p in enumerate(ids):
        drivers = m._drivers(ctx, int(p))
        for t in range(raw.shape[1] - 1):
            x = (m.make_design(raw[p, t, -2:], ctx[p, t, 0], drivers, foods) - model["center"]) / model["scale"]
            out[r, t] = x @ model["weights"]
    return out


def per_food(zpop, raw, act, ids, lam, squash, m):
    n, T, J, _ = zpop.shape
    prob = np.empty_like(zpop)
    for r, p in enumerate(ids):
        s, c = np.zeros((J, 2)), np.zeros(J)
        for t in range(T):
            prob[r, t] = m.sigmoid((zpop[r, t] + s / (c[:, None] + lam)) * squash)
            a = int(act[p, t + 1])
            s[a] += m.logit(raw[p, t + 1, -2:]) - zpop[r, t, a]
            c[a] += 1
    return prob


def plus_patient(base, raw, act, ids, foods, lam, m):
    L = m.logit(np.clip(base, 1e-5, 1 - 1e-5))
    n, T, J, _ = base.shape
    prob = np.empty_like(base, dtype=float)
    for r, p in enumerate(ids):
        F, R = [], []
        for t in range(T):
            theta = (np.linalg.solve(np.array(F).T @ np.array(F) + lam * np.eye(foods.shape[1]),
                                     np.array(F).T @ np.array(R)) if F else np.zeros((foods.shape[1], 2)))
            prob[r, t] = m.sigmoid(L[r, t] + foods @ theta)
            a = int(act[p, t + 1])
            F.append(foods[a]); R.append(m.logit(raw[p, t + 1, -2:]) - L[r, t, a])
    return prob


def factual_mse(prob, raw, act, ids):
    idx = (np.arange(len(ids))[:, None], np.arange(prob.shape[1])[None, :], act[ids, 1:])
    return float(((prob[idx] - raw[ids, 1:, -2:]) ** 2).mean())


def score(pred, truth, raw, act, ids):
    burden = pred.mean(-1)
    order = np.argsort(burden, -1)
    best, opt = truth.argmin(-1), truth.min(-1)
    chosen = np.take_along_axis(truth, order[..., :1], -1)[..., 0]
    idx = (np.arange(len(ids))[:, None], np.arange(truth.shape[1])[None, :], act[ids, 1:])
    return {"top1": (chosen <= opt + 1e-8).astype(float), "top3": (order[..., :3] == best[..., None]).any(-1).astype(float),
            "top5": (order[..., :5] == best[..., None]).any(-1).astype(float), "regret": chosen - opt,
            "sqerr": ((pred[idx] - raw[ids, 1:, -2:]) ** 2).mean(-1)}


def main():
    data, results, repo, out = map(Path, sys.argv[1:5])
    m = load_model(repo)
    foods, _ = m.catalog_features(json.loads((data / "food_catalog.json").read_text()))
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    methods = ["per_food"] + [b + "_plus_patient" for b in BASELINES]
    rec = {f"{v}_{k}": [] for v in methods for k in ("top1", "top3", "top5", "regret", "sqerr")}
    rec["seed"] = []
    chosen_lams = {}
    for scen in SCENARIOS:
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            sp = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(sp[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            model = m.fit_population(raw, ctx, act, train, foods, sel[cohort]["selected"]["population_ridge"])
            squash = 1.0 / np.sqrt(1.0 + np.pi * model["noise"] / 8.0)
            zv, zt = population_logits(m, raw, ctx, val, foods, model), population_logits(m, raw, ctx, test, foods, model)
            preds, lams = {}, {}
            mse = {lam: factual_mse(per_food(zv, raw, act, val, lam, squash, m), raw, act, val) for lam in PER_FOOD_LAMBDAS}
            lams["per_food"] = min(mse, key=mse.get)
            preds["per_food"] = per_food(zt, raw, act, test, lams["per_food"], squash, m)
            base = np.load(results / f"single_step_results/predictions/{cohort}.npz")
            assert np.array_equal(base["patient_ids"], test) and np.array_equal(base["validation_patient_ids"], val)
            for b in BASELINES:
                mse = {lam: factual_mse(plus_patient(base[b + "_validation"].astype(float), raw, act, val, foods, lam, m),
                                        raw, act, val) for lam in PATIENT_LAMBDAS}
                lams[b] = min(mse, key=mse.get)
                preds[b + "_plus_patient"] = plus_patient(base[b].astype(float), raw, act, test, foods, lams[b], m)
            with np.load(folder / "oracle.npz") as z:      # opened only after all test predictions exist
                truth = z["means"][test].mean(-1)
            for v, p in preds.items():
                for k, val_ in score(p, truth, raw, act, test).items():
                    rec[f"{v}_{k}"].append(val_.ravel())
            rec["seed"].append(np.full(truth.shape[0] * truth.shape[1], seed))
            chosen_lams[cohort] = lams
            print(cohort, lams, flush=True)
    np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rec.items()})
    Path(str(out).replace(".npz", "_selection.json")).write_text(json.dumps(chosen_lams, indent=1))


if __name__ == "__main__":
    main()
