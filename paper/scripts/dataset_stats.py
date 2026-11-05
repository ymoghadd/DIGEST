"""Empirical statistics for the v5 dataset tables.

Usage: python dataset_stats.py DATASET_DIR [OUT_JSON]
DATASET_DIR is the extracted dataset_nutrition_fodmap_v5 folder
(food_catalog.json plus {scenario}_{seed}/observed.npz, oracle.npz).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SCENARIOS = ("no_predictive", "weak", "moderate")


def catalog_stats(catalog):
    names = catalog["feature_names"]
    values = np.array(catalog["feature_values_per_serving"], dtype=float)
    mask = np.array(catalog["feature_observed_mask"], dtype=bool)
    foods = [f["serving_label"] + " | " + f["name"] for f in catalog["foods"]]
    out = {}
    for k, name in enumerate(names):
        v, m = values[:, k], mask[:, k]
        obs = v[m]
        imin, imax = np.flatnonzero(m)[np.argmin(obs)], np.flatnonzero(m)[np.argmax(obs)]
        out[name] = {
            "unit": catalog["feature_units"][name],
            "measured": int(m.sum()),
            "zeros_among_measured": int((obs == 0).sum()),
            "min": float(obs.min()), "max": float(obs.max()),
            "median": float(np.median(obs)), "mean": float(obs.mean()),
            "argmin_food": foods[imin], "argmax_food": foods[imax],
        }
    servings = np.array([f["serving_size_g"] for f in catalog["foods"]], dtype=float)
    # Count measured FODMAP components per food directly; the catalog's
    # "partial load" flag is also False for foods with no FODMAP values at all.
    fodmap_mask = np.array([[v is not None for v in f["fodmap_per_serving_g"].values()]
                            for f in catalog["foods"]])
    per_food = fodmap_mask.sum(axis=1)
    complete = int((per_food == fodmap_mask.shape[1]).sum())
    any_fodmap = int((per_food > 0).sum())
    return {
        "features": out,
        "serving_g": {"min": servings.min(), "max": servings.max(), "median": float(np.median(servings))},
        "foods_with_all_fodmap": complete,
        "foods_with_any_fodmap": any_fodmap,
        "foods_by_fodmap_components_measured": {int(k): int(v) for k, v in
                                                zip(*np.unique(per_food, return_counts=True))},
        "menu": [{"id": i, "name": f["name"], "serving_label": f["serving_label"],
                  "serving_g": f["serving_size_g"], "fodmap_mask": fodmap_mask[i].astype(int).tolist(),
                  "fodmap_load_g": f["quantified_fodmap_load_per_serving_g"],
                  "structural_zero": "structural" in f.get("fodmap_evidence", "")}
                 for i, f in enumerate(catalog["foods"])],
        "sources": [s["citation"] for s in catalog["sources"]],
    }


def summarize(x):
    x = np.asarray(x, dtype=float).ravel()
    return {"mean": x.mean(), "sd": x.std(), "min": x.min(), "p05": np.percentile(x, 5),
            "median": np.median(x), "p95": np.percentile(x, 95), "max": x.max()}


def cohort_stats(root, catalog):
    food_names = [f["name"] for f in catalog["foods"]]
    res = {}
    for scen in SCENARIOS + ("all",):
        dirs = sorted(root.glob(f"{scen}_*")) if scen != "all" else sorted(
            d for s in SCENARIOS for d in root.glob(f"{s}_*"))
        gi, mh, gi0, mh0, ctx, actions = [], [], [], [], [], []
        b_all, margin, spread, best, corr, b_best = [], [], [], [], [], []
        switches = []
        for d in dirs:
            obs, ora = np.load(d / "observed.npz"), np.load(d / "oracle.npz")
            raw, contexts, act = obs["raw"], obs["contexts"], obs["actions"]
            gi.append(raw[:, :, 17]); mh.append(raw[:, :, 18])
            gi0.append(raw[:, 0, 17]); mh0.append(raw[:, 0, 18])
            ctx.append(contexts[:, :, 0]); actions.append(act[:, 1:])
            burden = ora["means"].mean(axis=3)  # (patients, decisions, foods)
            srt = np.sort(burden, axis=2)
            b_all.append(burden); margin.append(srt[:, :, 1] - srt[:, :, 0])
            spread.append(srt[:, :, -1] - srt[:, :, 0]); b_best.append(srt[:, :, 0])
            arg = burden.argmin(axis=2)
            best.append(arg)
            switches.append((np.diff(arg, axis=1) != 0).mean(axis=1))
            corr.append(np.corrcoef(raw[:, 1:, 17].ravel(), raw[:, 1:, 18].ravel())[0, 1])
        best = np.concatenate([b.ravel() for b in best])
        counts = Counter(best.tolist())
        top = counts.most_common(3)
        actions = np.concatenate([a.ravel() for a in actions])
        acount = np.bincount(actions, minlength=36)
        res[scen] = {
            "cohorts": len(dirs),
            "gi_state": summarize(np.concatenate([g.ravel() for g in gi])),
            "mh_state": summarize(np.concatenate([m.ravel() for m in mh])),
            "gi_baseline": summarize(np.concatenate(gi0)),
            "mh_baseline": summarize(np.concatenate(mh0)),
            "gi_mh_corr_mean_over_cohorts": float(np.mean(corr)),
            "context": summarize(np.concatenate([c.ravel() for c in ctx])),
            "oracle_burden": summarize(np.concatenate([b.ravel() for b in b_all])),
            "oracle_best_burden": summarize(np.concatenate([b.ravel() for b in b_best])),
            "oracle_top2_margin": summarize(np.concatenate([m.ravel() for m in margin])),
            "oracle_menu_spread": summarize(np.concatenate([s.ravel() for s in spread])),
            "distinct_oracle_best_foods": len(counts),
            "most_common_oracle_best": [(food_names[k], v / best.size) for k, v in top],
            "oracle_best_switch_rate": float(np.concatenate(switches).mean()),
            "logged_food_share_min_max": [acount.min() / actions.size, acount.max() / actions.size],
        }
    return res


def to_builtin(x):
    if isinstance(x, dict):
        return {k: to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    root = Path(sys.argv[1])
    catalog = json.loads((root / "food_catalog.json").read_text())
    stats = to_builtin({"catalog": catalog_stats(catalog), "cohorts": cohort_stats(root, catalog)})
    text = json.dumps(stats, indent=1)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
