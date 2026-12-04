"""One-pass confirmatory comparison of frozen Selected 2D and DoFlow.

Selection uses factual validation MSE only. All model predictions are frozen
before any test oracle file is read.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
HERE = REPO_ROOT / "comparisons" / "food_recommendation_augmented"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "src"))
import data
from digest.synthetic import selected2d
from serving_scaled_alignment_v4 import factual_mse
from models import DoFlow

DATA = HERE / "dataset_serving_scaled_v4_selected2d_confirmatory"
OUT = HERE / "results_selected2d_confirmatory_v4" / "single_step_results"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))
SELECTED_GRID = selected2d.SETTINGS
DOFLOW_GRID = ((15, 50), (15, 150), (32, 50), (32, 150))
UPSTREAM = HERE.parent / "doflow" / ".cache" / "upstream"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cohort(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    obs = np.load(folder / "observed.npz")
    return folder, manifest, obs["raw"], obs["contexts"], obs["actions"]


def metric(pred, raw, actions, ids):
    return factual_mse(pred, raw, actions, ids)


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    catalog_path = HERE / "dataset_serving_scaled_v4" / "food_catalog.json"
    catalog = json.loads(catalog_path.read_text())
    doses, families, response = selected2d.catalog_features(catalog)
    protocol = {
        "benchmark": "serving-scaled v4 fresh Selected 2D confirmatory batch",
        "seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "cohorts": [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS],
        "split": "generator manifest; shared 70/15/15 train/validation/test patient IDs",
        "selected2d_grid": [list(x) for x in SELECTED_GRID],
        "doflow_grid": [{"hidden": h, "epochs": e} for h, e in DOFLOW_GRID],
        "selection": "minimum pooled logged-food factual probability MSE on validation patients; ties by declared grid order",
        "test_access": "Freeze every cohort's selections and all test predictions before reading any test oracle; score once after global freeze.",
        "selected2d_architecture": "Selected 2D action-centered transition with nutrient-exposure AR(1) decay, zero rolling-history window, and factual-prefix Bayesian patient adaptation; no separate innovation correction.",
        "selected2d_implementation": "digest.synthetic.selected2d (src/digest/synthetic/selected2d.py)",
        "scope": "Synthetic benchmark only; simulator oracle agreement is not clinical efficacy.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    cohorts = {}
    selections = {}

    # Factual train/validation phase.
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions = load_cohort(key)
            if digest(folder / "observed.npz") != manifest["observed_sha256"]:
                raise ValueError(f"Observed-data hash mismatch in {key}")
            train = np.asarray(manifest["splits"]["train"], int)
            val = np.asarray(manifest["splits"]["validation"], int)
            test = np.asarray(manifest["splits"]["test"], int)
            setting_rows = []
            fitted = {}
            selected_pred = {}
            # Fit each distinct transition once; prior multiplier only changes
            # patient adaptation, not the population transition fit.
            for grid_idx, (decay, ridge, prior_mult) in enumerate(SELECTED_GRID):
                fit_key = (decay, ridge)
                if fit_key not in fitted:
                    start = time.perf_counter()
                    fitted[fit_key] = selected2d.fit(
                        raw, contexts, actions, train, decay, ridge,
                        doses, families, response,
                        use_fourier="structured_action_centered",
                        rolling_history_window=0)
                    fitted[fit_key]["fit_seconds"] = time.perf_counter() - start
                model = dict(fitted[fit_key])
                model["patient_prior_variance"] = model["patient_prior_variance"] * prior_mult
                start = time.perf_counter()
                pred, _ = selected2d.predict(raw, contexts, actions, val, model,
                                              doses, families, response)
                val_seconds = time.perf_counter() - start
                loss = metric(pred, raw, actions, val)
                setting_rows.append({"index": grid_idx, "decay": decay,
                    "ridge": ridge, "patient_prior_multiplier": prior_mult,
                    "validation_factual_mse": loss,
                    "population_fit_seconds": fitted[fit_key]["fit_seconds"],
                    "validation_prediction_seconds": val_seconds})
                selected_pred[grid_idx] = (model, pred)
            s2_row = min(setting_rows, key=lambda x: (x["validation_factual_mse"], x["index"]))
            s2_model, _ = selected_pred[s2_row["index"]]

            doflow_rows = []
            for grid_idx, (hidden, epochs) in enumerate(DOFLOW_GRID):
                torch.manual_seed(seed + 9000)
                np.random.seed(seed + 9000)
                sync_cuda(); start = time.perf_counter()
                model = DoFlow(catalog, {"hidden": hidden, "epochs": epochs}, UPSTREAM)
                model.fit(raw, contexts, actions, train, seed + 9000)
                sync_cuda(); fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                pred = model.predict(raw, contexts, actions, val)
                sync_cuda(); pred_seconds = time.perf_counter() - start
                loss = metric(pred, raw, actions, val)
                doflow_rows.append({"index": grid_idx, "hidden": hidden,
                    "epochs": epochs, "validation_factual_mse": loss,
                    "fit_seconds": fit_seconds,
                    "validation_prediction_seconds": pred_seconds,
                    "parameter_count": sum(p.numel() for p in model.parameters())})
                del model
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                print("VALIDATION", key, "DoFlow", grid_idx, loss, flush=True)
            do_row = min(doflow_rows, key=lambda x: (x["validation_factual_mse"], x["index"]))
            # Freeze selected validation record only; re-fit selected DoFlow
            # and generate all test predictions in the separate freeze phase.
            selections[key] = {"selected2d": s2_row, "selected2d_grid_results": setting_rows,
                               "doflow": do_row, "doflow_grid_results": doflow_rows,
                               "validation_oracle_access": False}
            cohorts[key] = (raw, contexts, actions, train, val, test, manifest,
                            s2_model, do_row)
            print("SELECTED", key, selections[key]["selected2d"]["index"],
                  selections[key]["doflow"]["index"], flush=True)

    frozen = {"protocol_sha256": digest(OUT / "protocol.json"),
              "cohort_manifest_sha256": {k: v[6]["observed_sha256"] for k, v in cohorts.items()},
              "selected_by_cohort": selections,
              "test_oracle_scored": False}
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")

    # Freeze every test prediction before reading any oracle outcomes.
    for key, (raw, contexts, actions, train, val, test, manifest, s2_model, do_row) in cohorts.items():
        start = time.perf_counter()
        s2_pred, _ = selected2d.predict(raw, contexts, actions, test, s2_model,
                                        doses, families, response)
        s2_seconds = time.perf_counter() - start
        seed = int(key.rsplit("_", 1)[1])
        setting = {"hidden": do_row["hidden"], "epochs": do_row["epochs"]}
        torch.manual_seed(seed + 9000); np.random.seed(seed + 9000)
        sync_cuda(); start = time.perf_counter()
        do_model = DoFlow(catalog, setting, UPSTREAM).fit(raw, contexts, actions, train, seed + 9000)
        sync_cuda(); do_fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        do_pred = do_model.predict(raw, contexts, actions, test)
        sync_cuda(); do_pred_seconds = time.perf_counter() - start
        parameter_count = sum(p.numel() for p in do_model.parameters())
        sub = OUT / key; sub.mkdir(exist_ok=True)
        path = sub / "test_predictions_unscored.npz"
        np.savez_compressed(path, patient_ids=test,
                            selected2d=s2_pred, doflow=do_pred)
        (sub / "prediction_freeze.json").write_text(json.dumps({
            "sha256": digest(path), "test_oracle_scored": False,
            "selected2d_prediction_seconds": s2_seconds,
            "doflow_fit_seconds": do_fit_seconds,
            "doflow_test_prediction_seconds": do_pred_seconds,
            "doflow_parameter_count": parameter_count,
            "selected2d_population_coefficient_count": int(s2_model["weights"].size),
            "selected2d_coefficients_per_head": int(s2_model["weights"].shape[0]),
        }, indent=2) + "\n")
        del do_model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print("FROZEN_TEST", key, flush=True)

    # Single oracle-scoring pass, after every prediction archive exists.
    if any(not (OUT / k / "test_predictions_unscored.npz").exists() for k in cohorts):
        raise RuntimeError("Not all test predictions were frozen")
    food_ids = [f["food_id"] for f in catalog["foods"]]
    per_cohort = {}; per_patient = {m: {} for m in ("selected2d", "doflow")}; oracle_by_key = {}
    for key, (_, _, _, _, _, test, _, _, _) in cohorts.items():
        folder = DATA / key
        oracle = np.load(folder / "oracle.npz")["means"][test]
        oracle_by_key[key] = oracle
        archive = np.load(OUT / key / "test_predictions_unscored.npz")
        if not np.array_equal(archive["patient_ids"], test):
            raise ValueError(f"Test patient alignment mismatch in {key}")
        truth = oracle.mean(-1)
        rows = {}
        for method in per_patient:
            pred = archive[method]
            risk = pred.mean(-1)
            lexical = np.argsort(food_ids)
            choice = lexical[np.argmin(risk[..., lexical], axis=-1)]
            chosen = np.take_along_axis(truth, choice[..., None], axis=-1)[..., 0]
            opt = truth.min(-1)
            hits = chosen <= opt + 1e-8
            regret = chosen - opt
            factual = pred[np.arange(len(test))[:, None],
                           np.arange(pred.shape[1])[None, :],
                           cohorts[key][2][test, 1:]]
            factual_mse_test = ((factual - cohorts[key][0][test, 1:, -2:]) ** 2).mean()
            patient_mse = ((factual-cohorts[key][0][test,1:,-2:])**2).mean(axis=(1,2))
            per_patient[method][key] = np.c_[hits.mean(1), regret.mean(1), patient_mse]
            rows[method] = {"agreement": float(hits.mean()),
                "expected_regret": float(regret.mean()),
                "factual_mse": float(factual_mse_test),
                "n_patients": int(len(test)), "n_decisions": int(hits.size)}
        per_cohort[key] = rows
        print("SCORED", key, flush=True)

    rng = np.random.default_rng(572026)
    report = {"protocol": protocol, "frozen_selection_sha256": digest(OUT/"frozen_selection.json"),
        "per_cohort": per_cohort, "aggregate_by_scenario": {}, "aggregate_all": {},
        "paired_per_seed_difference": {}, "patient_bootstrap": {}, "runtime_and_parameters": {},
        "margin_curves": {}}
    for scenario in SCENARIOS:
        keys = [f"{scenario}_{seed}" for seed in SEEDS]
        report["aggregate_by_scenario"][scenario] = {}
        for method in per_patient:
            arrays = [per_patient[method][k] for k in keys]
            report["aggregate_by_scenario"][scenario][method] = {
                metric: float(np.concatenate(arrays)[:, j].mean())
                for j, metric in enumerate(("agreement", "expected_regret", "factual_mse"))}
        diffs = np.concatenate([per_patient["selected2d"][k][:,0] - per_patient["doflow"][k][:,0] for k in keys])
        boots = np.asarray([diffs[rng.integers(len(diffs), size=len(diffs))].mean() for _ in range(10000)])
        report["patient_bootstrap"][scenario] = {"selected2d_minus_doflow_agreement_95ci": np.quantile(boots,[.025,.975]).tolist(),
            "paired_point_difference": float(diffs.mean())}
        report["paired_per_seed_difference"][scenario] = {}
        for seed, key in zip(SEEDS, keys):
            d = per_patient["selected2d"][key][:,0] - per_patient["doflow"][key][:,0]
            db = np.asarray([d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)])
            report["paired_per_seed_difference"][scenario][str(seed)] = {
                "agreement_difference": float(d.mean()),
                "patient_bootstrap_ci95": np.quantile(db,[.025,.975]).tolist()}
    all_keys = list(per_cohort)
    for method in per_patient:
        arr = np.concatenate([per_patient[method][k] for k in all_keys])
        report["aggregate_all"][method] = {metric: float(arr[:,j].mean()) for j,metric in enumerate(("agreement","expected_regret","factual_mse"))}
    d = np.concatenate([per_patient["selected2d"][k][:,0] - per_patient["doflow"][k][:,0] for k in all_keys])
    db = np.asarray([d[rng.integers(len(d),size=len(d))].mean() for _ in range(20000)])
    report["patient_bootstrap"]["all_scenarios"] = {"paired_point_difference": float(d.mean()),
        "selected2d_minus_doflow_agreement_95ci": np.quantile(db,[.025,.975]).tolist()}
    times = {m: [] for m in ("selected2d","doflow")}; counts = []
    for key in all_keys:
        f = json.loads((OUT/key/"prediction_freeze.json").read_text())
        times["selected2d"].append(f["selected2d_prediction_seconds"])
        times["doflow"].append(f["doflow_test_prediction_seconds"])
        counts.append(f["doflow_parameter_count"])
    report["runtime_and_parameters"] = {
        "mean_test_prediction_seconds_per_cohort": {k: float(np.mean(v)) for k,v in times.items()},
        "doflow_parameter_count": {"mean": float(np.mean(counts)), "min": int(min(counts)), "max": int(max(counts))},
        "selected2d_population_coefficients": {"per_head": int(cohorts[all_keys[0]][7]["weights"].shape[0]), "heads": 2,
            "note": "Excludes variance estimates and online patient posterior state; these are not neural-network parameters."}}
    # Margin curves and paired performance figure.
    margins = {m: [] for m in per_patient}
    for key, (_,_,_,_,_,test,_,_,_) in cohorts.items():
        # Reuse the in-memory oracle already opened in the single scoring pass.
        truth = oracle_by_key[key].mean(-1)
        margin = np.sort(truth,axis=-1)[...,1]-np.sort(truth,axis=-1)[...,0]
        ar=np.load(OUT/key/"test_predictions_unscored.npz")
        for m in per_patient:
            pred=ar[m].mean(-1);ix=np.argsort(food_ids);choice=ix[np.argmin(pred[...,ix],axis=-1)]
            chosen=np.take_along_axis(truth,choice[...,None],axis=-1)[...,0]
            hit=chosen<=truth.min(-1)+1e-8
            margins[m].extend(zip(margin.ravel().tolist(),hit.ravel().astype(float).tolist()))
    for method, points in margins.items():
        arr=np.asarray(points,float); edges=np.quantile(arr[:,0],np.linspace(0,1,11));curve=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(arr[:,0]>=lo)&((arr[:,0]<=hi) if hi==edges[-1] else (arr[:,0]<hi))
            if mask.any():curve.append({"mean_margin":float(arr[mask,0].mean()),"n":int(mask.sum()),"agreement":float(arr[mask,1].mean())})
        report["margin_curves"][method]=curve
    (OUT/"confirmatory_report.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    labels=["Selected 2D + AR(1)","DoFlow"]
    for scenario in SCENARIOS:
        vals=[report["aggregate_by_scenario"][scenario][m]["agreement"]*100 for m in ("selected2d","doflow")]
        ax[0].plot(labels,vals,"o-",label=scenario.replace("_"," "))
    ax[0].set_ylabel("Oracle top-1 agreement (%)");ax[0].grid(alpha=.25);ax[0].legend()
    for m,color in (("selected2d","#4c78a8"),("doflow","#f58518")):
        curve=report["margin_curves"][m];ax[1].plot([x["mean_margin"] for x in curve],[x["agreement"] for x in curve],"o-",label=m,color=color)
    ax[1].set(xlabel="Oracle top-two margin",ylabel="Agreement",ylim=(0,1));ax[1].grid(alpha=.25);ax[1].legend()
    fig.tight_layout();fig.savefig(OUT/"confirmatory_comparison.png",dpi=180);fig.savefig(OUT/"confirmatory_comparison.svg");plt.close(fig)
    readme = OUT / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Selected 2D + AR(1) confirmatory comparison\n\n"
            "Fresh serving-scaled v4 simulator seeds 202701–202715; 15 seeds per scenario. "
            "Selected 2D + AR(1) and DoFlow use identical 70/15/15 patient splits. "
            "Hyperparameters were selected by factual validation probability MSE only. "
            "Every test prediction was frozen before the single oracle scoring pass. "
            "These synthetic oracle metrics measure simulator recovery, not clinical efficacy.\n\n"
            "See `confirmatory_report.json` for paired results and bootstrap intervals, "
            "`protocol.json` for the frozen grid, and `confirmatory_comparison.png` for charts.\n")
    print(json.dumps({"aggregate_all":report["aggregate_all"],"paired":report["patient_bootstrap"]["all_scenarios"],"runtime":report["runtime_and_parameters"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
