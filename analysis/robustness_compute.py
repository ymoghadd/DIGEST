"""Per-decision records for the robustness figures (coverage, rarity, uncertainty).

Usage: python -P -E robustness_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ

DATASET_DIR  extracted dataset_nutrition_fodmap_v5
RESULTS_DIR  extracted results_nutrition_fodmap_v5
REPO_ROOT    DIGEST repository (for the canonical DIGEST module)

Saved test predictions are used for DIGEST and the four baselines. Pruned
DIGEST is refit with its frozen hyperparameters only to obtain (a) population-only
predictions, (b) validation predictions for split-conformal intervals and (c) the
online-ridge leverage of each candidate food. The refit reproduces the saved test
predictions exactly; this is asserted per cohort.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
BASELINES = ("doflow", "g_transformer", "g_net", "causal_transformer")
METHODS = ("gbdt", "population_only") + BASELINES
ALPHA = 0.10  # conformal miscoverage
K_NEIGHBORS = 5


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("pruned_digest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def leverage(actions, ids, foods, lam):
    """h_j = f_j' (F'F + lam I)^-1 f_j from each patient's factual prefix."""
    n_steps = actions.shape[1] - 1
    out = np.empty((len(ids), n_steps, len(foods)))
    for row, patient in enumerate(ids):
        gram = np.zeros((foods.shape[1], foods.shape[1]))
        for t in range(n_steps):
            inv = np.linalg.inv(gram + lam * np.eye(foods.shape[1]))
            out[row, t] = np.einsum("jk,kl,jl->j", foods, inv, foods)
            f = foods[int(actions[patient, t + 1])]
            gram += np.outer(f, f)
    return out


def rarity(profile, train, test):
    """Mean distance to the K nearest training patients in standardized profile space."""
    mu, sd = profile[train].mean(0), profile[train].std(0) + 1e-9
    z = (profile - mu) / sd
    d = np.linalg.norm(z[test][:, None, :] - z[train][None, :, :], axis=-1)
    return np.sort(d, axis=1)[:, :K_NEIGHBORS].mean(axis=1)


def decision_metrics(pred, truth):
    predicted = pred.mean(axis=-1)
    choice = predicted.argmin(axis=-1)
    chosen = np.take_along_axis(truth, choice[..., None], axis=-1)[..., 0]
    optimum = truth.min(axis=-1)
    srt = np.sort(predicted, axis=-1)
    return {
        "choice": choice,
        "top1": (chosen <= optimum + 1e-8).astype(float),
        "regret": chosen - optimum,
        "margin": srt[..., 1] - srt[..., 0],  # model's own decision confidence
    }


def main():
    data, results, repo, out = map(Path, sys.argv[1:5])
    m = load_model(repo)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, _ = m.catalog_features(catalog)
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json")
                     .read_text())["cohorts"]
    rec = {k: [] for k in ("scenario", "seed", "patient", "t", "gi", "mh", "rarity",
                           "oracle_best", "logged", "lev_logged", "lev_choice",
                           "y_gi", "y_mh", "p_gi", "p_mh", "q_gi", "q_mh", "qn_gi", "qn_mh")}
    for meth in METHODS:
        for k in ("choice", "top1", "regret", "margin"):
            rec[f"{meth}_{k}"] = []
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(splits[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"]
            chosen = sel[cohort]["selected"]
            lam = chosen["patient_lambda"]
            model = m.fit_population(raw, ctx, act, train, foods, chosen["population_ridge"])
            preds = {"gbdt": m.predict(raw, ctx, act, test, foods, model, lam),
                     "population_only": m.predict_population_only(raw, ctx, act, test, foods, model)}
            saved = np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")
            assert np.array_equal(saved["patient_ids"], test)
            assert np.abs(saved["selected2d_pruned"] - preds["gbdt"]).max() < 1e-6, cohort
            base = np.load(results / f"single_step_results/predictions/{cohort}.npz")
            assert np.array_equal(base["patient_ids"], test)
            for b in BASELINES:
                preds[b] = base[b]

            # Split-conformal half-widths per head from validation factual residuals.
            val_pred = m.predict(raw, ctx, act, val, foods, model, lam)
            n_steps = raw.shape[1] - 1
            idx = (np.arange(len(val))[:, None], np.arange(n_steps)[None, :], act[val, 1:])
            res = np.abs(val_pred[idx] - raw[val, 1:, -2:]).reshape(-1, 2)
            level = min(1.0, np.ceil((len(res) + 1) * (1 - ALPHA)) / len(res))
            q = np.quantile(res, level, axis=0, method="higher")
            # Leverage-normalized variant: ridge predictive sd is proportional to sqrt(1 + h).
            val_lev = leverage(act, val, foods, lam)[idx].reshape(-1, 1)
            qn = np.quantile(res / np.sqrt(1 + val_lev), level, axis=0, method="higher")

            lev = leverage(act, test, foods, lam)
            drivers = ctx[:, 0, -20:][:, [0, 1, 7, 9]]
            profile = np.c_[drivers, raw[:, 0, -2:]]
            rar = rarity(profile, train, test)
            truth = oracle[test].mean(axis=-1)
            metrics = {meth: decision_metrics(p, truth) for meth, p in preds.items()}
            logged = act[test, 1:]
            tidx = (np.arange(len(test))[:, None], np.arange(n_steps)[None, :], logged)
            shape = (len(test), n_steps)
            rec["scenario"].append(np.full(shape, s_idx))
            rec["seed"].append(np.full(shape, seed))
            rec["patient"].append(np.repeat(test[:, None], n_steps, 1))
            rec["t"].append(np.broadcast_to(np.arange(n_steps), shape))
            rec["gi"].append(raw[test, :-1, -2])
            rec["mh"].append(raw[test, :-1, -1])
            rec["rarity"].append(np.repeat(rar[:, None], n_steps, 1))
            rec["oracle_best"].append(truth.argmin(axis=-1))
            rec["logged"].append(logged)
            rec["lev_logged"].append(lev[tidx])
            rec["lev_choice"].append(np.take_along_axis(
                lev, metrics["gbdt"]["choice"][..., None], -1)[..., 0])
            rec["y_gi"].append(raw[test, 1:, -2]); rec["y_mh"].append(raw[test, 1:, -1])
            rec["p_gi"].append(preds["gbdt"][tidx][..., 0]); rec["p_mh"].append(preds["gbdt"][tidx][..., 1])
            rec["q_gi"].append(np.full(shape, q[0])); rec["q_mh"].append(np.full(shape, q[1]))
            rec["qn_gi"].append(np.full(shape, qn[0])); rec["qn_mh"].append(np.full(shape, qn[1]))
            for meth, mt in metrics.items():
                for k, v in mt.items():
                    rec[f"{meth}_{k}"].append(v)
            print(cohort, "ok", f"q={q.round(4)}", flush=True)
    np.savez_compressed(out, **{k: np.concatenate([np.ravel(a) for a in v]) for k, v in rec.items()},
                        food_names=np.array([f["name"] for f in catalog["foods"]]))


if __name__ == "__main__":
    main()
