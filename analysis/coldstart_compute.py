"""Similar-patient cold-start and meta-learned priors for the DIGEST patient layer.

Usage: python -P -E coldstart_compute.py DATASET_DIR RESULTS_DIR REPO_ROOT OUT_NPZ OUT_JSON

The online-ridge patient layer is a Bayesian linear update with prior
theta ~ N(0, sigma^2/lambda I). Here the prior is learned from training patients:

  zero          current DIGEST (prior mean 0; reproduces saved predictions)
  meta_global   empirical-Bayes prior: mean and covariance of training coefficients
  meta_pheno    prior mean regressed on the patient's pre-decision profile
  knn_point     similar-patient mean, current isotropic shrinkage, no uncertainty
  knn_bayes     similar-patient mean and covariance, inflated by 1/ESS; the
                posterior covariance enters the prediction variance

Leakage controls: profiles use only pre-decision information (four drivers and
the baseline state); neighbors are training patients only; training coefficients
come from 5-fold cross-fitted population residuals; hyperparameters are chosen on
validation factual MSE; oracle outcomes are read only for scoring.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import os

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
if os.environ.get("GBDT_QUICK"):
    SCENARIOS, SEEDS = ("moderate",), (303101,)
VARIANTS = ("zero", "meta_global", "meta_pheno", "knn_point", "knn_bayes")
K_GRID = (10, 25, 50, 100, 200, 350)   # up to half of the 700 training patients
TAU_GRID = (0.1, 0.25, 0.5, 1.0, 2.0)
RHO_GRID = (0.0, 0.5, 1.0)  # covariance shrinkage toward isotropic (Ledoit-Wolf style)
LAMBDA0 = 1.0   # light ridge for training-patient coefficient estimates
FOLDS = 5
Z90 = 1.6448536


def load_model(repo):
    path = Path(repo) / "src/digest/synthetic/pruned_digest_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("pruned_digest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pop_logits(m, raw, ctx, act, ids, foods, model):
    """Population logits for every candidate, plus factual residual targets."""
    n_steps = raw.shape[1] - 1
    z = np.empty((len(ids), n_steps, len(foods), 2))
    for row, p in enumerate(ids):
        drivers = m._drivers(ctx, int(p))
        for t in range(n_steps):
            x = (m.make_design(raw[p, t, -2:], ctx[p, t, 0], drivers, foods) - model["center"]) / model["scale"]
            z[row, t] = x @ model["weights"]
    logged = act[ids, 1:]
    zl = np.take_along_axis(z, logged[..., None, None].repeat(2, -1), axis=2)[:, :, 0]
    resid = m.logit(raw[ids, 1:, -2:]) - zl
    return z, resid, logged


def crossfit_coefficients(m, raw, ctx, act, train, foods, ridge):
    """theta_hat for each training patient from residuals of a model fit without them.

    Also returns the within-patient noise variance (residual after each patient's
    own coefficients, degrees-of-freedom corrected) and each estimate's sampling
    covariance sigma_w^2 A^-1 F'F A^-1. The pooled population residual variance
    cannot be used here: it also contains the between-patient differences.
    """
    rng = np.random.default_rng(int(train.sum()))
    folds = np.array_split(rng.permutation(train), FOLDS)
    theta, base, rss, dof = {}, {}, np.zeros(2), 0.0
    for fold in folds:
        rest = np.setdiff1d(train, fold)
        model = m.fit_population(raw, ctx, act, rest, foods, ridge)
        _, resid, logged = pop_logits(m, raw, ctx, act, fold, foods, model)
        for row, p in enumerate(fold):
            F = foods[logged[row]]
            A = F.T @ F + LAMBDA0 * np.eye(F.shape[1])
            theta[int(p)] = np.linalg.solve(A, F.T @ resid[row])  # (16, 2)
            Ai = np.linalg.inv(A)
            base[int(p)] = Ai @ F.T @ F @ Ai
            fit = resid[row] - F @ theta[int(p)]
            rss += (fit ** 2).sum(0)
            dof += len(F) - np.trace(F @ Ai @ F.T)
    sigma_w = rss / dof
    est = np.stack([np.stack([sigma_w[h] * base[int(p)] for h in range(2)]) for p in train])
    return np.stack([theta[int(p)] for p in train]), est, sigma_w


def psd_floor(C, floor=1e-4):
    w, V = np.linalg.eigh(0.5 * (C + C.T))
    return (V * np.maximum(w, floor)) @ V.T


def profile(ctx, raw):
    return np.c_[ctx[:, 0, -20:][:, [0, 1, 7, 9]], raw[:, 0, -2:]]


def knn_prior(zi, ztrain, theta, est, k):
    """Kernel-weighted neighbor mean and an uncertainty-aware prior covariance.

    cov = between-neighbor spread (estimation noise removed) for the patient's own
    deviation, plus the uncertainty of the weighted mean itself: sum w^2 est_k for
    estimation noise and spread / ESS for sampling of neighbors.
    """
    d = np.linalg.norm(ztrain - zi, axis=1)
    idx = np.argsort(d)[:k]
    scale = max(d[idx[-1]], 1e-6)
    w = np.exp(-(d[idx] / scale) ** 2)
    w /= w.sum()
    mu = np.einsum("k,kdh->dh", w, theta[idx])
    dev = theta[idx] - mu
    raw_cov = np.einsum("k,kdh,keh->hde", w, dev, dev)  # (2, 16, 16)
    noise_cov = np.einsum("k,khde->hde", w, est[idx])
    ess = 1.0 / np.sum(w ** 2)
    spread = np.stack([psd_floor(raw_cov[h] - noise_cov[h]) for h in range(2)])
    mean_unc = np.einsum("k,khde->hde", w ** 2, est[idx]) + spread / ess
    return mu, spread + mean_unc, ess


def run_bayes(z, resid, logged, foods, mus, covs, noise, use_var, squash):
    """Sequential Bayesian linear update; predictions before each update.

    mus: (n, 16, 2) prior means; covs: (n, 2, 16, 16) prior covariances.
    Returns probabilities, logit predictive variance and posterior-mean logits,
    each (n, T, 36, 2).
    """
    n, T = resid.shape[:2]
    prob = np.empty(z.shape)
    var = np.empty(z.shape)
    mean = np.empty(z.shape)
    for i in range(n):
        for h in range(2):
            prec = np.linalg.inv(covs[i, h])
            eta = prec @ mus[i, :, h]
            for t in range(T):
                P = np.linalg.inv(prec)
                theta = P @ eta
                # Probabilities use the same pooled-variance correction as DIGEST, plus the
                # coefficient uncertainty when use_var is set.
                v = squash[h] + (np.einsum("jk,kl,jl->j", foods, P, foods) if use_var else 0.0)
                zz = z[i, t, :, h] + foods @ theta
                mean[i, t, :, h] = zz
                prob[i, t, :, h] = 1 / (1 + np.exp(-np.clip(zz / np.sqrt(1 + np.pi * v / 8), -35, 35)))
                var[i, t, :, h] = noise[h] + np.einsum("jk,kl,jl->j", foods, P, foods)
                b = foods[logged[i, t]]
                prec = prec + np.outer(b, b) / noise[h]
                eta = eta + b * resid[i, t, h] / noise[h]
    return prob, var, mean


def shrink(C, rho):
    """Shrink a noisy 16x16 covariance toward its isotropic average."""
    return (1 - rho) * C + rho * np.trace(C) / len(C) * np.eye(len(C))


def priors(variant, ids, zprof, ztrain, theta, est, noise, lam, k=None, tau=None, rho=0.0):
    n, d = len(ids), theta.shape[1]
    mus = np.zeros((n, d, 2))
    covs = np.zeros((n, 2, d, d))
    jitter = 1e-3 * np.eye(d)
    if variant == "zero":
        for h in range(2):
            covs[:, h] = noise[h] / lam * np.eye(d)
    elif variant == "meta_global":
        mu = theta.mean(0)
        for h in range(2):
            C = psd_floor(np.cov(theta[:, :, h].T) - est[:, h].mean(0))
            covs[:, h] = tau * shrink(C, rho) + jitter + est[:, h].mean(0) / len(theta)
        mus[:] = mu
    elif variant == "meta_pheno":
        X = np.c_[np.ones(len(ztrain)), ztrain]
        Y = theta.reshape(len(theta), -1)
        pen = np.eye(X.shape[1]); pen[0, 0] = 0
        B = np.linalg.solve(X.T @ X + pen, X.T @ Y)
        res = (Y - X @ B).reshape(theta.shape)
        Xi = np.c_[np.ones(n), zprof]
        mus[:] = (Xi @ B).reshape(n, d, 2)
        for h in range(2):
            C = psd_floor(np.cov(res[:, :, h].T) - est[:, h].mean(0))
            covs[:, h] = tau * shrink(C, rho) + jitter
    else:
        for i in range(n):
            mu, cov, _ = knn_prior(zprof[i], ztrain, theta, est, k)
            mus[i] = mu
            for h in range(2):
                covs[i, h] = (noise[h] / lam * np.eye(d) if variant == "knn_point"
                              else tau * shrink(cov[h], rho) + jitter)
    return mus, covs


def factual_mse(prob, logged, y):
    f = np.take_along_axis(prob, logged[..., None, None].repeat(2, -1), axis=2)[:, :, 0]
    return float(((f - y) ** 2).mean())


def main():
    data, results, repo, out_npz, out_json = map(Path, sys.argv[1:6])
    m = load_model(repo)
    catalog = json.loads((data / "food_catalog.json").read_text())
    foods, _ = m.catalog_features(catalog)
    sel = json.loads((results / "gbdt_pruned_components_comparison/frozen_selection.json").read_text())["cohorts"]
    keys = ("scenario", "seed", "t", "rarity_pct")
    rec = {k: [] for k in keys}
    for v in VARIANTS:
        for k in ("top1", "regret", "sqerr", "cov_gi", "cov_mh"):
            rec[f"{v}_{k}"] = []
    selections = {}
    for s_idx, scen in enumerate(SCENARIOS):
        for seed in SEEDS:
            cohort = f"{scen}_{seed}"
            folder = data / cohort
            splits = json.loads((folder / "manifest.json").read_text())["splits"]
            train, val, test = (np.asarray(splits[k], int) for k in ("train", "validation", "test"))
            with np.load(folder / "observed.npz") as zf:
                raw, ctx, act = zf["raw"], zf["contexts"], zf["actions"]
            with np.load(folder / "oracle.npz") as zf:
                truth = zf["means"][test].mean(-1)
            chosen = sel[cohort]["selected"]
            ridge, lam = chosen["population_ridge"], chosen["patient_lambda"]
            model = m.fit_population(raw, ctx, act, train, foods, ridge)
            noise = model["noise"]
            theta, est, sigma_w = crossfit_coefficients(m, raw, ctx, act, train, foods, ridge)
            prof = profile(ctx, raw)
            mu_p, sd_p = prof[train].mean(0), prof[train].std(0) + 1e-9
            zp = (prof - mu_p) / sd_p
            ztrain = zp[train]
            zv, rv, lv = pop_logits(m, raw, ctx, act, val, foods, model)
            zt, rt, lt = pop_logits(m, raw, ctx, act, test, foods, model)
            yv, yt = raw[val, 1:, -2:], raw[test, 1:, -2:]
            cohort_sel = {}
            for variant in VARIANTS:
                grid = [(None, None, 0.0)]
                if variant in ("meta_global", "meta_pheno"):
                    grid = [(None, tau, rho) for tau in TAU_GRID for rho in RHO_GRID]
                elif variant == "knn_point":
                    grid = [(k, None, 0.0) for k in K_GRID]
                elif variant == "knn_bayes":
                    grid = [(k, tau, rho) for k in K_GRID for tau in TAU_GRID for rho in RHO_GRID]
                use_var = False  # uncertainty is reported through intervals, not the point ranking
                best = None
                for k, tau, rho in grid:
                    mus, covs = priors(variant, val, zp[val], ztrain, theta, est, noise, lam, k, tau, rho)
                    obs = sigma_w if variant != "zero" and variant != "knn_point" else noise
                    pv, _, _ = run_bayes(zv, rv, lv, foods, mus, covs, obs, use_var, noise)
                    mse = factual_mse(pv, lv, yv)
                    if best is None or mse < best[0]:
                        best = (mse, k, tau, rho)
                _, k, tau, rho = best
                cohort_sel[variant] = {"k": k, "tau": tau, "rho": rho, "validation_mse": best[0]}
                mus, covs = priors(variant, test, zp[test], ztrain, theta, est, noise, lam, k, tau, rho)
                obs = sigma_w if variant != "zero" and variant != "knn_point" else noise
                pt, var, mlog = run_bayes(zt, rt, lt, foods, mus, covs, obs, use_var, noise)
                if variant == "zero":
                    saved = np.load(results / f"gbdt_pruned_components_comparison/predictions/{cohort}.npz")
                    assert np.abs(saved["selected2d_pruned"] - pt).max() < 1e-5, cohort
                pred = pt.mean(-1)
                choice = pred.argmin(-1)
                chosen_truth = np.take_along_axis(truth, choice[..., None], -1)[..., 0]
                opt = truth.min(-1)
                pick = lt[..., None, None].repeat(2, -1)
                f = np.take_along_axis(pt, pick, axis=2)[:, :, 0]
                # Logit-scale 90% predictive interval for the factual outcome. Point
                # variants carry only the pooled residual variance.
                fvar = np.take_along_axis(var, pick, axis=2)[:, :, 0]
                if variant in ("zero", "knn_point"):
                    fvar = np.broadcast_to(noise, fvar.shape)
                fmean = np.take_along_axis(mlog, pick, axis=2)[:, :, 0]
                inside = np.abs(m.logit(yt) - fmean) <= Z90 * np.sqrt(fvar)
                rec[f"{variant}_top1"].append((chosen_truth <= opt + 1e-8).ravel().astype(float))
                rec[f"{variant}_regret"].append((chosen_truth - opt).ravel())
                rec[f"{variant}_sqerr"].append(((f - yt) ** 2).mean(-1).ravel())
                rec[f"{variant}_cov_gi"].append(inside[..., 0].ravel().astype(float))
                rec[f"{variant}_cov_mh"].append(inside[..., 1].ravel().astype(float))
            n_steps = raw.shape[1] - 1
            d = np.linalg.norm(zp[test][:, None] - ztrain[None], axis=-1)
            rar = np.sort(d, 1)[:, :5].mean(1)
            rec["scenario"].append(np.full(len(test) * n_steps, s_idx))
            rec["seed"].append(np.full(len(test) * n_steps, seed))
            rec["t"].append(np.tile(np.arange(n_steps), len(test)))
            rec["rarity_pct"].append(np.repeat(rar, n_steps))
            selections[cohort] = cohort_sel
            print(cohort, {v: (s["k"], s["tau"], s["rho"]) for v, s in cohort_sel.items() if v != "zero"}, flush=True)
    np.savez_compressed(out_npz, **{k: np.concatenate(v) for k, v in rec.items()})
    Path(out_json).write_text(json.dumps(selections, indent=1))


if __name__ == "__main__":
    main()
