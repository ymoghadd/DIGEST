"""Exact Shapley explanations for DIGEST, with LIME and SHAP-library comparisons.

Usage: python -P -E explain_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ OUT_JSON

DIGEST's head logits are low-order polynomials of the 16 menu-centered food
descriptors (main, positive-part, squared and food-by-context terms, plus pairwise
products), with the state, context and drivers fixed at a decision. Using the
36-food menu as the background, interventional Shapley values over the 16
descriptors have a closed form: single-descriptor columns are attributed to their
descriptor, and each pairwise product is split equally between its two descriptors.
The patient layer f_j' theta is linear, so its attribution is f_jk theta_k. The
attributions sum exactly to the candidate's logit minus the menu-average logit.

The closed form is verified against (a) brute-force Shapley values over all 2^16
descriptor coalitions and (b) the shap library's exact explainer. LIME (lime
package) is run on a sample of decisions for comparison of agreement and stability.
"""

import importlib.util
import json
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np

import os

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
if os.environ.get("GBDT_QUICK"):
    SCENARIOS, SEEDS = ("moderate",), (303101, 303102)
N_DESC = 16
PAIR_I, PAIR_J = np.triu_indices(N_DESC, 1)
CASE = ("moderate_303110", 432)  # the median-gain patient from the gallery case study


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("pruned_digest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_food_columns(foods, context):
    """The 184 food-dependent columns before menu centering (same order as make_design)."""
    return np.concatenate([foods, np.maximum(foods, 0.0), foods * foods, foods * float(context),
                           foods[:, PAIR_I] * foods[:, PAIR_J]], axis=1)


def column_owner_weights():
    """(184, 16) matrix: share of each food column attributed to each descriptor."""
    W = np.zeros((184, N_DESC))
    for block in range(4):
        W[block * N_DESC + np.arange(N_DESC), np.arange(N_DESC)] = 1.0
    for p, (i, j) in enumerate(zip(PAIR_I, PAIR_J)):
        W[64 + p, i] = W[64 + p, j] = 0.5
    return W


OWNER = column_owner_weights()


def exact_shap(model, foods, context, theta):
    """Closed-form Shapley values, shape (36 foods, 16 descriptors, 2 heads) each."""
    cols = raw_food_columns(foods, context)
    cols = cols - cols.mean(axis=0, keepdims=True)                 # menu centering, as in make_design
    w = model["weights"][11:] / model["scale"][11:, None]          # (184, 2) per-column logit slope
    pop = np.einsum("jc,ch,ck->jkh", cols, w, OWNER)
    pat = foods[:, :, None] * theta[None, :, :]
    return pop, pat


def logit_fn(model, menu, context, theta, common_logit):
    """Vectorized head logits for arbitrary descriptor rows, with menu centering fixed."""
    M = raw_food_columns(menu, context).mean(axis=0)
    w = model["weights"][11:] / model["scale"][11:, None]
    offset = -(model["center"][11:] / model["scale"][11:]) @ model["weights"][11:]

    def f(X, head=None):
        X = np.atleast_2d(X)
        z = (raw_food_columns(X, context) - M) @ w + offset + common_logit + X @ theta
        return z if head is None else z[:, head]
    return f


def brute_force_shap(f, x, background, head):
    """Exact interventional Shapley values by enumerating all 2^16 coalitions."""
    n = len(x)
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(bool)
    v = np.empty(len(masks))
    for start in range(0, len(masks), 2048):
        m = masks[start:start + 2048]
        hybrid = np.where(m[:, None, :], x[None, None, :], background[None, :, :])
        v[start:start + 2048] = f(hybrid.reshape(-1, n), head).reshape(len(m), len(background)).mean(axis=1)
    size = masks.sum(axis=1)
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.zeros(n)
    idx = np.arange(len(masks))
    for i in range(n):
        without = idx[~masks[:, i]]
        phi[i] = (weight[size[without]] * (v[without | (1 << i)] - v[without])).sum()
    return phi


def main():
    data, results, repo, out_npz, out_json = map(Path, sys.argv[1:6])
    m = load_model(repo)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, desc_names = m.catalog_features(catalog)
    food_names = [f["name"] for f in catalog["foods"]]
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]

    rec = {k: [] for k in ("seed", "scenario", "t", "choice", "runner", "pop_choice", "pat_choice",
                           "pop_runner", "pat_runner", "dlogit", "dburden", "abs_pop_all", "abs_pat_all")}
    case = {}
    lime_cases = []
    max_efficiency_error = 0.0
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, test = (np.asarray(splits[k], int) for k in ("train", "test"))
            with np.load(folder / "observed.npz") as z:
                raw, ctx, act = z["raw"], z["contexts"], z["actions"]
            chosen = sel[cohort]["selected"]
            lam = chosen["patient_lambda"]
            model = m.fit_population(raw, ctx, act, train, foods, chosen["population_ridge"])
            squash = 1.0 / np.sqrt(1.0 + np.pi * model["noise"] / 8.0)
            saved = np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")["selected2d_pruned"]
            for row, p in enumerate(test):
                drivers = m._drivers(ctx, int(p))
                hx, hy = [], []
                for t in range(raw.shape[1] - 1):
                    design = m.make_design(raw[p, t, -2:], ctx[p, t, 0], drivers, foods)
                    zpop = ((design - model["center"]) / model["scale"]) @ model["weights"]
                    theta = (np.linalg.solve(np.array(hx).T @ np.array(hx) + lam * np.eye(N_DESC),
                                             np.array(hx).T @ np.array(hy)) if hx else np.zeros((N_DESC, 2)))
                    z = zpop + foods @ theta
                    prob = 1 / (1 + np.exp(-z * squash))
                    assert np.abs(prob - saved[row, t]).max() < 1e-5
                    pop, pat = exact_shap(model, foods, ctx[p, t, 0], theta)
                    err = np.abs(pop.sum(1) + pat.sum(1) - (z - z.mean(0))).max()
                    max_efficiency_error = max(max_efficiency_error, err)
                    burden = prob.mean(-1)
                    order = np.argsort(burden)
                    a, b = order[0], order[1]
                    # Contrastive A-vs-B: exact logit differences per head; burden-scale
                    # attribution by the rescale rule (each head's probability difference is
                    # split in proportion to the descriptors' logit differences, so it sums exactly).
                    dz = (pop[a] + pat[a]) - (pop[b] + pat[b])                       # (16, 2)
                    dp = prob[a] - prob[b]                                          # (2,)
                    tot = dz.sum(0)
                    share = np.divide(dz, tot, out=np.zeros_like(dz), where=np.abs(tot) > 1e-12)
                    dB = 0.5 * (share * dp).sum(1)                                  # (16,)
                    rec["seed"].append(seed); rec["scenario"].append(s_idx); rec["t"].append(t)
                    rec["choice"].append(a); rec["runner"].append(b)
                    rec["pop_choice"].append(pop[a]); rec["pat_choice"].append(pat[a])
                    rec["pop_runner"].append(pop[b]); rec["pat_runner"].append(pat[b])
                    rec["dlogit"].append(dz); rec["dburden"].append(dB)
                    rec["abs_pop_all"].append(np.abs(pop).mean(0)); rec["abs_pat_all"].append(np.abs(pat).mean(0))
                    if (cohort, int(p)) == CASE:
                        case[t] = {"choice": int(a), "runner": int(b), "dburden": dB.tolist(),
                                   "burden": burden[[a, b]].tolist(), "dlogit": dz.tolist(),
                                   "pop_choice": pop[a].tolist(), "pat_choice": pat[a].tolist()}
                    if scen == "moderate" and seed in (303101, 303102) and t in (5, 15, 25) and row < 10:
                        common = zpop[a] - (((raw_food_columns(foods[[a]], ctx[p, t, 0]) -
                                             raw_food_columns(foods, ctx[p, t, 0]).mean(0)) @
                                            (model["weights"][11:] / model["scale"][11:, None]))[0]
                                           - (model["center"][11:] / model["scale"][11:]) @ model["weights"][11:])
                        lime_cases.append({"model": model, "context": float(ctx[p, t, 0]), "theta": theta,
                                           "common": common, "food": int(a), "pop": pop[a], "pat": pat[a]})
                    a_logged = int(act[p, t + 1])
                    hx.append(foods[a_logged])
                    hy.append(m.logit(raw[p, t + 1, -2:]) - zpop[a_logged])
            print(cohort, "done", flush=True)

    np.savez_compressed(out_npz, **{k: np.asarray(v) for k, v in rec.items()},
                        descriptor_names=np.array(desc_names), food_names=np.array(food_names))
    print("saved attributions; max efficiency error", max_efficiency_error, flush=True)

    # Verification: brute force over 2^16 coalitions and the shap library's exact explainer.
    import shap
    checks = []
    for c in lime_cases[:3]:
        f = logit_fn(c["model"], foods, c["context"], c["theta"], c["common"])
        x = foods[c["food"]]
        assert np.allclose(f(x), c["pop"].sum(0) + c["pat"].sum(0) + f(foods).mean(0), atol=1e-8)
        for head in (0, 1):
            closed = c["pop"][:, head] + c["pat"][:, head]
            t0 = time.time(); brute = brute_force_shap(f, x, foods, head); t_brute = time.time() - t0
            explainer = shap.explainers.Exact(lambda X: f(X, head), shap.maskers.Independent(foods, max_samples=36))
            t0 = time.time(); lib = explainer(x[None, :]).values[0]; t_lib = time.time() - t0
            checks.append({"food": food_names[c["food"]], "head": "GI" if head == 0 else "MH",
                           "max_abs_diff_bruteforce": float(np.abs(closed - brute).max()),
                           "max_abs_diff_shap_library": float(np.abs(closed - lib).max()),
                           "seconds_bruteforce": t_brute, "seconds_shap_library": t_lib})
            print(checks[-1], flush=True)

    # LIME comparison: agreement with exact Shapley values and stability across seeds.
    from lime.lime_tabular import LimeTabularExplainer
    lime_rows = []
    for k, c in enumerate(lime_cases):
        f = logit_fn(c["model"], foods, c["context"], c["theta"], c["common"])
        x = foods[c["food"]]
        exact = c["pop"][:, 0] + c["pat"][:, 0]
        # LIME settings: library default (quartile discretization), continuous features
        # sampled around the training mean, and continuous features sampled around the instance.
        for variant, discretize, around in (("default", True, False), ("continuous", False, False),
                                            ("continuous_local", False, True)):
            runs = []
            t0 = time.time()
            for rs in range(10):
                ex = LimeTabularExplainer(foods, mode="regression", feature_names=list(desc_names),
                                          discretize_continuous=discretize, sample_around_instance=around,
                                          random_state=rs)
                e = ex.explain_instance(x, lambda X: f(X, 0), num_features=N_DESC, num_samples=5000)
                wts = np.zeros(N_DESC)
                # Regression mode stores the weights under key 1 (key 0 holds the negated copy).
                for j, v in e.as_map()[1]:
                    wts[j] = v
                if not discretize:
                    wts = wts * (x - foods.mean(0)) / foods.std(0)   # slope x standardized displacement
                runs.append(wts)
            runs = np.array(runs)
            lime_rows.append({"case": k, "variant": variant, "exact": exact.tolist(),
                              "runs": runs.tolist(), "seconds_per_run": (time.time() - t0) / 10})
        print("lime case", k, flush=True)

    Path(out_json).write_text(json.dumps({"max_efficiency_error": max_efficiency_error, "verification": checks,
                                          "lime": lime_rows, "case_patient": {"cohort": CASE[0], "patient": CASE[1],
                                                                              "decisions": case}}, indent=1))
    print("max efficiency error", max_efficiency_error)


if __name__ == "__main__":
    main()
