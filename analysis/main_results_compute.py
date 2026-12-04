"""Per-decision scores behind every main-text result on the development cohorts.

Usage: python -P -E main_results_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ

Methods scored on the 45 development cohorts (seeds 303101-303115 x 3 scenarios):
  digest            saved DIGEST test predictions (checked against a refit to 1e-6)
  population_only   the same fitted population model with the patient layer set to
                    zero (the same-fit personalization contrast; no retuning)
  doflow, g_transformer, g_net, causal_transformer   saved adapted-baseline predictions
For each method and test decision the file stores top-1 agreement, top-3 and top-5
inclusion of the oracle-best food, top-1 expected regret, the factual squared error
of the logged food (mean over the GI and MH heads) and the chosen food. The oracle
is read only after all test predictions of a cohort exist.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
BASELINES = ("doflow", "g_transformer", "g_net", "causal_transformer")
METHODS = ("digest", "population_only") + BASELINES


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("digest_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score(pred, truth, raw, act, ids):
    burden = pred.mean(-1)
    order = np.argsort(burden, -1)
    best = truth.argmin(-1)
    opt = truth.min(-1)
    chosen = np.take_along_axis(truth, order[..., :1], -1)[..., 0]
    idx = (np.arange(len(ids))[:, None], np.arange(truth.shape[1])[None, :], act[ids, 1:])
    return {
        "top1": (chosen <= opt + 1e-8).astype(float),
        "top3": (order[..., :3] == best[..., None]).any(-1).astype(float),
        "top5": (order[..., :5] == best[..., None]).any(-1).astype(float),
        "regret": chosen - opt,
        "sqerr": ((pred[idx] - raw[ids, 1:, -2:]) ** 2).mean(-1),
        "choice": order[..., 0].astype(float),
    }


def main():
    data, results, repo, out = map(Path, sys.argv[1:5])
    m = load_model(repo)
    foods, _ = m.catalog_features(json.loads((data / "food_catalog.json").read_text()))
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    rec = {"scenario": [], "seed": [], "t": [], "oracle_margin": []}
    for meth in METHODS:
        for k in ("top1", "top3", "top5", "regret", "sqerr", "choice"):
            rec[f"{meth}_{k}"] = []
    max_diff = 0.0
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            test = np.asarray(json.loads((folder / "manifest.json").read_text())["splits"]["test"], int)
            train = np.asarray(json.loads((folder / "manifest.json").read_text())["splits"]["train"], int)
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            chosen = sel[cohort]["selected"]
            model = m.fit_population(raw, ctx, act, train, foods, chosen["population_ridge"])
            saved = np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")
            assert np.array_equal(saved["patient_ids"], test)
            preds = {"digest": saved["selected2d_pruned"].astype(float)}
            refit = m.predict(raw, ctx, act, test, foods, model, chosen["patient_lambda"])
            max_diff = max(max_diff, float(np.abs(refit - preds["digest"]).max()))
            preds["population_only"] = m.predict_population_only(raw, ctx, act, test, foods, model).astype(float)
            base = np.load(results / f"single_step_results/predictions/{cohort}.npz")
            assert np.array_equal(base["patient_ids"], test)
            for b in BASELINES:
                preds[b] = base[b].astype(float)
            with np.load(folder / "oracle.npz") as z:
                truth = z["means"][test].mean(-1)
            srt = np.sort(truth, -1)
            shape = truth.shape[:2]
            rec["scenario"].append(np.full(shape, s_idx)); rec["seed"].append(np.full(shape, seed))
            rec["t"].append(np.broadcast_to(np.arange(shape[1]), shape))
            rec["oracle_margin"].append(srt[..., 1] - srt[..., 0])
            for meth, p in preds.items():
                for k, v in score(p, truth, raw, act, test).items():
                    rec[f"{meth}_{k}"].append(v)
            print(cohort, "done", flush=True)
    assert max_diff < 1e-6, max_diff
    np.savez_compressed(out, **{k: np.concatenate([np.ravel(a) for a in v]) for k, v in rec.items()})
    print("saved; max |refit - saved DIGEST prediction| =", max_diff)


if __name__ == "__main__":
    main()
