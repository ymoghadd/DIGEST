"""OOF innovation diagnostics and a small factual AR(1) state correction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HERE = REPO_ROOT / "comparisons" / "food_recommendation_augmented"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "src"))
from digest.synthetic import selected2d as dynamic

DATA = HERE / "dataset_serving_scaled_v4"
BASE = HERE / "results_action_centered_state_factual_v4_servings"
OUT = HERE / "results_innovation_ar_v4"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = (101, 202, 303)
FOLDS = 5
SHRINKAGE = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)
BOOTSTRAPS = 2000


def _crossfit_innovations(raw, contexts, actions, train, setting, doses,
                          families, response, seed):
    patients = np.asarray(train, int).copy()
    np.random.default_rng(33017 + seed).shuffle(patients)
    folds = np.array_split(patients, FOLDS)
    prediction = np.zeros((raw.shape[0], raw.shape[1] - 1, len(doses), 2), float)
    for fold, held in enumerate(folds):
        held_set = set(int(p) for p in held)
        fit_ids = np.asarray([p for p in train if int(p) not in held_set], int)
        model = dynamic.fit(raw, contexts, actions, fit_ids,
            float(setting["decay"]), float(setting["ridge"]), doses, families,
            response, "structured_action_centered")
        model["patient_prior_variance"] = (np.asarray(model["patient_prior_variance"]).copy() *
                                           float(setting["prior_multiplier"]))
        fold_pred, _ = dynamic.predict(raw, contexts, actions, held, model,
                                       doses, families, response)
        prediction[held] = fold_pred
        print("OOF", seed, fold, flush=True)
    logged = actions[np.asarray(train)[:, None], np.arange(1, raw.shape[1])[None, :]]
    factual = np.take_along_axis(prediction[train], logged[..., None, None], axis=2).squeeze(2)
    actual = raw[np.asarray(train)[:, None], np.arange(1, raw.shape[1])[None, :], -2:]
    return actual - factual


def _lag_stats(errors, seed):
    # Patient bootstrap preserves within-person temporal dependence.
    centered = errors - errors.mean(axis=(0, 1), keepdims=True)

    def calculate(sample):
        previous = sample[:, :-1].reshape(-1, 2)
        current = sample[:, 1:].reshape(-1, 2)
        phi = np.sum(previous * current, axis=0) / np.maximum(np.sum(previous ** 2, axis=0), 1e-12)
        acf = np.asarray([np.corrcoef(previous[:, h], current[:, h])[0, 1] for h in range(2)])
        return phi, acf

    phi, acf = calculate(centered)
    rng = np.random.default_rng(1100 + seed)
    draws = np.empty((BOOTSTRAPS, 2, 2))
    for b in range(BOOTSTRAPS):
        sample = centered[rng.integers(0, len(centered), len(centered))]
        draws[b] = np.stack(calculate(sample))
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    # Only retain AR slopes whose patient-bootstrap ACF interval excludes zero.
    active = (ci[0, 1] > 0) | (ci[1, 1] < 0)
    phi = np.clip(phi, -0.8, 0.8)
    phi[~active] = 0.0
    return {"phi_raw": calculate(centered)[0].tolist(),
            "phi_used": phi.tolist(), "acf_lag1": acf.tolist(),
            "acf_patient_bootstrap_ci95": ci[:, 1, :].T.tolist(),
            "active_heads": active.tolist()}


def _apply_ar(base, raw, actions, ids, phi, shrink):
    """Use the previous logged-food innovation as a shared next-state offset."""
    out = base.copy()
    ids = np.asarray(ids, int)
    for row, patient in enumerate(ids):
        # Forecast step k uses the innovation observed at state time k.
        for k in range(1, base.shape[1]):
            prev_food = int(actions[patient, k])
            previous_prediction = base[row, k - 1, prev_food]
            innovation = raw[patient, k, -2:] - previous_prediction
            out[row, k] += shrink * phi * innovation
    return np.clip(out, 0.0, 1.0)


def _factual(pred, raw, actions, ids):
    ids = np.asarray(ids, int)
    logged = actions[ids, 1:]
    chosen = np.take_along_axis(pred, logged[..., None, None], axis=2).squeeze(2)
    observed = raw[ids, 1:, -2:]
    err = chosen - observed
    mse = np.mean(err ** 2, axis=(0, 1))
    return {"mse": float(np.mean(err ** 2)), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "gi_mse": float(mse[0]), "gi_rmse": float(np.sqrt(mse[0])),
            "mh_mse": float(mse[1]), "mh_rmse": float(np.sqrt(mse[1]))}


def _recommendation(pred, oracle, food_ids):
    score = pred.mean(axis=-1)
    truth = oracle.mean(axis=-1)
    lexical = np.argsort(food_ids)
    choice = lexical[np.argmin(score[..., lexical], axis=2)]
    selected = np.take_along_axis(truth, choice[..., None], axis=2).squeeze(2)
    optimum = truth.min(axis=2)
    return {"oracle_agreement": float(np.mean(selected <= optimum + 1e-8)),
            "expected_regret": float(np.mean(selected - optimum))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    doses, families, response = dynamic.catalog_features(catalog)
    response -= response.mean(axis=0, keepdims=True)
    food_ids = [f["food_id"] for f in catalog["foods"]]
    results = {"protocol": {
        "diagnostics": "patient-disjoint five-fold training innovations; patient-cluster bootstrap lag-one ACF",
        "ar_component": "per-head diagonal AR(1), using the previous logged-food one-step innovation as an online common state offset",
        "phi_source": "OOF factual training innovations; coefficients zeroed unless ACF 95% patient-bootstrap interval excludes zero",
        "selection": "common AR shrinkage selected by lowest factual validation MSE",
        "no_counterfactual_training_or_selection": True,
        "historical_test_caveat": "these v4 test cohorts have been examined previously",
    }, "cohorts": {}}
    for scenario in SCENARIOS:
        results["cohorts"][scenario] = []
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder = DATA / key
            obs = np.load(folder / "observed.npz")
            raw, contexts, actions = (obs[k] for k in ("raw", "contexts", "actions"))
            split = json.loads((folder / "manifest.json").read_text())["splits"]
            train, valid, test = [np.asarray(split[k], int) for k in ("train", "validation", "test")]
            saved = json.loads((BASE / key / "frozen_selection.json").read_text())
            selected_index = saved["selected"]
            setting = next(r for r in saved["candidates"] if r["index"] == selected_index)
            errors = _crossfit_innovations(raw, contexts, actions, train, setting,
                                           doses, families, response, seed)
            diag = _lag_stats(errors, seed)
            phi = np.asarray(diag["phi_used"], float)
            val_base = np.load(BASE / key / "candidates" / str(selected_index) / "validation_predictions.npz")["predictions"].astype(float)
            test_base = np.load(BASE / key / "test_predictions_unscored.npz")["predictions"].astype(float)
            val_candidates = []
            for shrink in SHRINKAGE:
                pred = _apply_ar(val_base, raw, actions, valid, phi, shrink)
                logged = actions[valid, 1:]
                factual = np.take_along_axis(pred, logged[..., None, None], axis=2).squeeze(2)
                actual = raw[valid, 1:, -2:]
                patient_mse = np.mean((factual - actual) ** 2, axis=(1, 2))
                val_candidates.append({"shrinkage": shrink, "mse": float(patient_mse.mean()),
                    "mse_se": float(patient_mse.std(ddof=1) / np.sqrt(len(patient_mse)))})
            best = min(val_candidates, key=lambda x: (x["mse"], x["shrinkage"]))
            val_pred = _apply_ar(val_base, raw, actions, valid, phi, best["shrinkage"])
            test_pred = _apply_ar(test_base, raw, actions, test, phi, best["shrinkage"])

            out = OUT / key
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "test_predictions_unscored.npz",
                predictions=test_pred, patient_ids=test,
                ar_component=(test_pred - test_base))
            selection = {"cohort": key, "base_selected_2d_index": selected_index,
                "base_selected_settings": {k: setting[k] for k in ("decay", "ridge", "prior_multiplier")},
                "innovation_diagnostics": diag,
                "ar_shrinkage_candidates_validation": val_candidates,
                "selected_shrinkage": best["shrinkage"],
                "selection_uses_factual_validation_only": True,
                "test_predictions_frozen_before_oracle": True}
            (out / "frozen_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
            truth = np.load(folder / "oracle.npz")["means"][test]
            metrics = {"selected_2d": {**_factual(test_base, raw, actions, test),
                                      **_recommendation(test_base, truth, food_ids)},
                       "ar_adjusted": {**_factual(test_pred, raw, actions, test),
                                       **_recommendation(test_pred, truth, food_ids)}}
            (out / "test_report.json").write_text(json.dumps(metrics, indent=2) + "\n")
            results["cohorts"][scenario].append({"cohort": key, "diagnostics": diag,
                "selected_shrinkage": best["shrinkage"],
                "validation_selected_2d": _factual(val_base, raw, actions, valid),
                "validation_ar_adjusted": _factual(val_pred, raw, actions, valid),
                "test": metrics})
            print("TEST", key, "phi", diag["phi_used"], "shrink", best["shrinkage"],
                  "mse", metrics["selected_2d"]["mse"], metrics["ar_adjusted"]["mse"], flush=True)

    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Selected 2D innovation AR(1) experiment", "",
        "Lag-one innovation autocorrelation was estimated from patient-disjoint training predictions. Per-head AR coefficients are zeroed unless patient-bootstrap 95% intervals exclude zero. A common shrinkage factor is selected by factual validation MSE. The online correction uses only the previous observed one-step innovation and is shared across candidate foods. No oracle values enter fitting or selection. Test cohorts were previously examined; test recommendation metrics are descriptive.", "",
        "| Model | Factual MSE | RMSE | GI MSE | GI RMSE | MH MSE | MH RMSE | Oracle agreement | Regret |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model_name in ("selected_2d", "ar_adjusted"):
        rows = [r["test"][model_name] for items in results["cohorts"].values() for r in items]
        fields = ("mse", "rmse", "gi_mse", "gi_rmse", "mh_mse", "mh_rmse", "oracle_agreement", "expected_regret")
        means = [float(np.mean([row[f] for row in rows])) for f in fields]
        lines.append(f"| {model_name} | " + " | ".join(f"{v:.5f}" for v in means[:6]) + f" | {means[6]:.2%} | {means[7]:.5f} |")
    lines += ["", "See `summary.json` for per-cohort ACF intervals, fitted coefficients, validation shrinkage selection, and test metrics.", ""]
    (OUT / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
