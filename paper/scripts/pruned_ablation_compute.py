"""Refitted component ablations of Pruned GBDT on the v5 development cohorts.

Usage: python -P -E pruned_ablation_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ

Each variant removes one block from the 195-column Pruned GBDT design and is
refit with the same selection rule as the full model: population ridge {10, 100}
and online-ridge penalty {1, 10, 100, 1000} chosen jointly on factual validation
MSE. "No personalization" refits the population model, selects its ridge on
validation, and predicts without the patient layer. The full model's test
predictions are the saved frozen predictions. Oracle outcomes are read only for
scoring, after every variant's test predictions are computed for that cohort.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
POP_RIDGES = (10.0, 100.0)
PATIENT_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
VARIANTS = ("no_personalization", "no_food_context", "linear_food", "no_positive_part",
            "no_squared", "no_pairwise", "no_fodmap", "no_drivers")


def load_model(repo):
    path = Path(repo) / "src/gbdt/synthetic/pruned_gbdt_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("pruned_gbdt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def design_factory(m, variant):
    """Return a make_design replacement implementing one ablation."""
    def make_design(state, context, drivers, foods):
        state_logit = m.logit(np.asarray(state, float))
        common = [1.0, *state_logit, *np.tanh(state_logit), state_logit[0] * state_logit[1], float(context)]
        if variant != "no_drivers":
            common += list(drivers)
        foods = np.asarray(foods, float)
        blocks = [foods]
        if variant != "linear_food":
            if variant != "no_positive_part":
                blocks.append(np.maximum(foods, 0.0))
            if variant != "no_squared":
                blocks.append(foods * foods)
            if variant != "no_food_context":
                blocks.append(foods * float(context))
            if variant != "no_pairwise":
                i, j = np.triu_indices(foods.shape[1], 1)
                blocks.append(foods[:, i] * foods[:, j])
        food = np.concatenate(blocks, axis=1)
        food -= food.mean(axis=0, keepdims=True)
        return np.c_[np.broadcast_to(np.asarray(common), (len(foods), len(common))), food]
    return make_design


def main():
    data, results, repo, out = map(Path, sys.argv[1:5])
    m = load_model(repo)
    original = m.make_design
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods_all, _ = m.catalog_features(catalog)
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    names = ("full",) + VARIANTS
    rec = {k: [] for k in ("scenario", "seed")}
    for v in names:
        for k in ("top1", "top3", "top5", "regret", "sqerr"):
            rec[f"{v}_{k}"] = []
    for v in VARIANTS:
        for k in ("shift_gi", "shift_mh", "shift_burden", "changed"):
            rec[f"{v}_{k}"] = []
    selections = {}
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(splits[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            preds = {"full": np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")[
                "selected2d_pruned"].astype(float)}
            cohort_sel = {}
            for v in VARIANTS:
                foods = foods_all[:, :9] if v == "no_fodmap" else foods_all
                m.make_design = original if v == "no_personalization" else design_factory(m, v)
                best = None
                for ridge in POP_RIDGES:
                    model = m.fit_population(raw, ctx, act, train, foods, ridge)
                    lambdas = (None,) if v == "no_personalization" else PATIENT_LAMBDAS
                    for lam in lambdas:
                        vp = (m.predict_population_only(raw, ctx, act, val, foods, model) if lam is None
                              else m.predict(raw, ctx, act, val, foods, model, lam))
                        mse = m.factual_mse(vp, raw, act, val)
                        if best is None or mse < best[0]:
                            best = (mse, ridge, lam, model)
                mse, ridge, lam, model = best
                cohort_sel[v] = {"population_ridge": ridge, "patient_lambda": lam, "validation_mse": mse}
                preds[v] = (m.predict_population_only(raw, ctx, act, test, foods, model) if lam is None
                            else m.predict(raw, ctx, act, test, foods, model, lam)).astype(float)
            m.make_design = original
            # Score only after all test predictions for this cohort exist.
            with np.load(folder / "oracle.npz") as z:
                truth = z["means"][test].mean(-1)
            opt = truth.min(-1)
            best_food = truth.argmin(-1)
            idx = (np.arange(len(test))[:, None], np.arange(truth.shape[1])[None, :], act[test, 1:])
            full_burden = preds["full"].mean(-1)
            for v, p in preds.items():
                burden = p.mean(-1)
                order = np.argsort(burden, -1)
                chosen = np.take_along_axis(truth, order[..., :1], -1)[..., 0]
                rec[f"{v}_top1"].append((chosen <= opt + 1e-8).ravel().astype(float))
                rec[f"{v}_top3"].append((order[..., :3] == best_food[..., None]).any(-1).ravel().astype(float))
                rec[f"{v}_top5"].append((order[..., :5] == best_food[..., None]).any(-1).ravel().astype(float))
                rec[f"{v}_regret"].append((chosen - opt).ravel())
                rec[f"{v}_sqerr"].append(((p[idx] - raw[test, 1:, -2:]) ** 2).mean(-1).ravel())
                if v != "full":
                    rec[f"{v}_shift_gi"].append(np.abs(p[..., 0] - preds["full"][..., 0]).mean(-1).ravel())
                    rec[f"{v}_shift_mh"].append(np.abs(p[..., 1] - preds["full"][..., 1]).mean(-1).ravel())
                    rec[f"{v}_shift_burden"].append(np.abs(burden - full_burden).mean(-1).ravel())
                    rec[f"{v}_changed"].append((burden.argmin(-1) != full_burden.argmin(-1)).ravel().astype(float))
            n = truth.shape[0] * truth.shape[1]
            rec["scenario"].append(np.full(n, s_idx)); rec["seed"].append(np.full(n, seed))
            selections[cohort] = cohort_sel
            print(cohort, "done", flush=True)
    np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rec.items()})
    Path(str(out).replace(".npz", "_selection.json")).write_text(json.dumps(selections, indent=1))


if __name__ == "__main__":
    main()
