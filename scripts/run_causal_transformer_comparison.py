#!/usr/bin/env python3
"""Compare an upstream-CT-architecture adaptation on frozen v4 cohorts.

Training/selection use factual transitions and validation only. All test
prediction archives are frozen before this script opens any test oracle file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic.causal_transformer import fit_predict

HERE = ROOT / "comparisons" / "food_recommendation_augmented"
DATA = HERE / "dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS = HERE / "results_selected2d_confirmatory_v4" / "single_step_results"
OUT = RESULTS / "causal_transformer"
PRED = OUT / "predictions"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))

# The first setting is the upstream cancer-simulator tuned CT configuration;
# the second is a compact wider/deeper alternative from its declared grid.
GRID = (
    {"hidden": 16, "bottleneck": 4, "fc_hidden": 16, "heads": 1,
     "layers": 1, "dropout": .2, "lr": .01},
    {"hidden": 32, "bottleneck": 8, "fc_hidden": 32, "heads": 2,
     "layers": 2, "dropout": .1, "lr": .001},
)
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 100, 12, 64
UPSTREAM_COMMIT = "8452c89ef7da02f0793ca295d4e30455f5d77ee7"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = (z[k] for k in ("raw", "contexts", "actions"))
    return folder, manifest, raw, contexts, actions


def freeze_predictions():
    PRED.mkdir(parents=True, exist_ok=True)
    protocol = {
        "model": "Causal Transformer (CT) adaptation",
        "upstream_repository": "https://github.com/konstantinhess/G_transformer",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_components": "CT multi-input causal self/cross-attention, relative positional encoding, balanced representation, treatment discriminator/domain-confusion objective, and action-conditioned outcome head; adapted to 12 categorical food actions, two continuous symptoms, one scalar time-varying context, and 20 static patient features.",
        "implementation_note": "Benchmark-specific reimplementation of the upstream CT architecture in src/digest/synthetic/causal_transformer.py; not an exact reproduction of the repository's Lightning/data pipeline. G-Transformer and G-Net charts already present in this folder used local benchmark adaptations, not upstream train_gtransformer.py/train_gnet.py implementations.",
        "cohorts": [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS],
        "split": "Original manifest-defined 70/15/15 patient-disjoint splits and saved test-patient order.",
        "settings_grid": list(GRID),
        "training": {"target": "next observed GI/MH levels; outcomes standardized from train patients only",
                     "objective": "factual outcome squared error plus upstream-style domain-confusion term with alpha ramp; separate treatment-discriminator update",
                     "selection": "validation factual probability MSE only; best EMA checkpoint",
                     "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE,
                     "batch_size": BATCH_SIZE, "EMA_decay": .99},
        "prediction": "Causal prefix representation at each decision, evaluated under each of the 12 candidate foods; no test suffix outcome enters its own prediction.",
        "test_access": "Freeze and hash all test predictions before loading any oracle outcomes.",
        "reuse_note": "Seeds 202701-202715 were examined in prior comparisons. This is a retrospective secondary comparison, not independent final-test evidence.",
        "scope": "One-step counterfactual next-outcome recommendation comparison. No five-step CT rollout is claimed by this result.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    frozen = {"protocol_sha256": digest(OUT / "protocol.json"),
              "test_oracle_scored": False, "selected_by_cohort": {},
              "prediction_sha256": {}}
    for scenario_i, scenario in enumerate(SCENARIOS):
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            _, manifest, raw, contexts, actions = load(key)
            train = np.asarray(manifest["splits"]["train"], int)
            validation = np.asarray(manifest["splits"]["validation"], int)
            test = np.asarray(manifest["splits"]["test"], int)
            if (len(train), len(validation), len(test)) != (70, 15, 15):
                raise ValueError(f"Unexpected patient split in {key}")
            start = time.perf_counter()
            prediction, metadata = fit_predict(
                raw, contexts, actions, train, validation, test, GRID,
                seed + scenario_i * 100000, max_epochs=MAX_EPOCHS,
                patience=PATIENCE, batch_size=BATCH_SIZE,
            )
            if prediction.shape != (len(test), raw.shape[1] - 1, 12, 2):
                raise ValueError(f"Unexpected test prediction shape in {key}: {prediction.shape}")
            path = PRED / f"{key}.npz"
            np.savez_compressed(path, patient_ids=test, causal_transformer=prediction)
            frozen["selected_by_cohort"][key] = {
                "setting": metadata["selected_setting"],
                "selected_epoch": metadata["selected_epoch"],
                "validation_factual_mse": metadata["validation_factual_mse"],
                "parameter_count": metadata["parameter_count"],
                "grid_results": metadata["grid_results"],
                "elapsed_seconds": time.perf_counter() - start,
                "prediction_path": str(path.relative_to(ROOT)),
            }
            frozen["prediction_sha256"][key] = digest(path)
            print("FROZEN", key, "epoch", metadata["selected_epoch"],
                  "val_mse", round(metadata["validation_factual_mse"], 6), flush=True)
    frozen["test_oracle_scored"] = False
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def score_and_plot(frozen):
    expected = [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS]
    if list(frozen["selected_by_cohort"]) != expected:
        raise RuntimeError("Not all expected CT predictions were frozen")
    for key in expected:
        path = ROOT / frozen["selected_by_cohort"][key]["prediction_path"]
        if digest(path) != frozen["prediction_sha256"][key]:
            raise RuntimeError(f"Prediction hash mismatch: {key}")

    per_patient = {m: {} for m in ("selected2d", "doflow", "g_transformer", "causal_transformer")}
    by_cohort, margin_rows, records = {}, {m: [] for m in per_patient}, []
    for key in expected:
        folder, manifest, raw, contexts, actions = load(key)
        test = np.asarray(manifest["splits"]["test"], int)
        base_path = RESULTS / key / "test_predictions_unscored.npz"
        with np.load(base_path) as a:
            if not np.array_equal(a["patient_ids"], test):
                raise ValueError(f"Baseline test order mismatch: {key}")
            pred = {"selected2d": a["selected2d"], "doflow": a["doflow"]}
        # Frozen local G-Transformer adaptation on the exact same saved split.
        gt_path = RESULTS / "g_transformer_predictions" / f"{key}.npz"
        with np.load(gt_path) as a:
            if not np.array_equal(a["patient_ids"], test):
                raise ValueError(f"G-Transformer test order mismatch: {key}")
            pred["g_transformer"] = a["g_transformer"]
        ct_path = ROOT / frozen["selected_by_cohort"][key]["prediction_path"]
        with np.load(ct_path) as a:
            if not np.array_equal(a["patient_ids"], test):
                raise ValueError(f"CT test order mismatch: {key}")
            pred["causal_transformer"] = a["causal_transformer"]
        # First test-oracle read occurs after all predictions/hashes were frozen.
        with np.load(folder / "oracle.npz") as a:
            oracle = a["means"][test]
        oracle_risk = oracle.mean(-1)
        sorted_risk = np.sort(oracle_risk, axis=-1)
        margin = sorted_risk[..., 1] - sorted_risk[..., 0]
        rows = {}
        for method, prediction in pred.items():
            estimated = prediction.mean(-1)
            choice = estimated.argmin(-1)
            chosen_oracle = np.take_along_axis(oracle_risk, choice[..., None], -1)[..., 0]
            hit = chosen_oracle <= oracle_risk.min(-1) + 1e-8
            regret = chosen_oracle - oracle_risk.min(-1)
            factual_actions = actions[test, 1:prediction.shape[1] + 1]
            factual_pred = prediction[np.arange(len(test))[:, None], np.arange(prediction.shape[1])[None, :], factual_actions]
            factual_target = raw[test, 1:prediction.shape[1] + 1, -2:]
            scores = np.c_[hit.mean(1), regret.mean(1), ((factual_pred-factual_target)**2).mean((1,2))]
            per_patient[method][key] = scores
            rows[method] = {"agreement": float(hit.mean()), "expected_regret": float(regret.mean()),
                            "factual_mse": float(((factual_pred-factual_target)**2).mean()),
                            "n_patients": len(test), "n_decisions": int(hit.size)}
            margin_rows[method].extend(zip(margin.ravel().tolist(), hit.ravel().astype(float).tolist()))
            records.append({"cohort": key, "scenario": key.rsplit("_", 1)[0],
                            "seed": int(key.rsplit("_", 1)[1]), "method": method, **rows[method]})
        by_cohort[key] = rows
        print("SCORED", key, flush=True)

    # Cluster bootstrap across the 15 seed blocks; each block contains all 3 scenarios.
    rng = np.random.default_rng(8472026)
    seed_blocks = {}
    for method in per_patient:
        seed_blocks[method] = {}
        for seed in SEEDS:
            arrays = [per_patient[method][f"{scenario}_{seed}"] for scenario in SCENARIOS]
            seed_blocks[method][seed] = np.concatenate(arrays, axis=0)
    aggregate, scenario_aggregate = {}, {}
    for method in per_patient:
        all_rows = np.concatenate([seed_blocks[method][s] for s in SEEDS])
        aggregate[method] = {k: float(all_rows[:, j].mean()) for j,k in enumerate(("agreement","expected_regret","factual_mse"))}
        scenario_aggregate[method] = {}
        for scenario in SCENARIOS:
            arr = np.concatenate([per_patient[method][f"{scenario}_{s}"] for s in SEEDS])
            scenario_aggregate[method][scenario] = {k:float(arr[:,j].mean()) for j,k in enumerate(("agreement","expected_regret","factual_mse"))}
    frozen["test_oracle_scored"] = True
    (OUT/"frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    paired = {}
    for other in ("doflow", "g_transformer", "causal_transformer"):
        diffs = np.asarray([seed_blocks[other][s][:,0].mean() - seed_blocks["selected2d"][s][:,0].mean() for s in SEEDS])
        boot = np.asarray([diffs[rng.integers(len(SEEDS), size=len(SEEDS))].mean() for _ in range(10000)])
        paired[other] = {"agreement_difference_vs_selected2d_pp": float(diffs.mean()*100),
                         "ci95_pp": (boot[[0]] if False else np.quantile(boot, [.025,.975])*100).tolist(),
                         "seeds_won": int(np.sum(diffs > 0)), "per_seed_differences_pp": (diffs*100).tolist()}
    margin_curves = {}
    for method, points in margin_rows.items():
        x,y=np.asarray(points,float).T
        edges=np.unique(np.quantile(x,np.linspace(0,1,11)))
        bx,by=[],[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask=(x>=lo)&(x<hi)
            if mask.sum(): bx.append(float(x[mask].mean()));by.append(float(y[mask].mean()))
        margin_curves[method]={"margin":bx,"agreement":by}
    report={"protocol":json.loads((OUT/"protocol.json").read_text()),
            "frozen_selection_sha256":digest(OUT/"frozen_selection.json"),
            "per_cohort":by_cohort,"aggregate_all":aggregate,
            "aggregate_by_scenario":scenario_aggregate,
            "paired_seed_difference_vs_selected2d":paired,
            "margin_curves":margin_curves,"seed_count":len(SEEDS),
            "cohort_count":len(expected),"test_patients":675,"test_decisions":19575}
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    draw_charts(report)
    update_parent_charts(report)
    print(json.dumps({"aggregate":aggregate,"paired":paired,"output":str(OUT)},indent=2))


def draw_charts(report):
    names={"selected2d":"Selected 2D","doflow":"DoFlow",
           "g_transformer":"G-Transformer adaptation","causal_transformer":"Causal Transformer adaptation"}
    methods=list(names)
    colors={"selected2d":"#4C78A8","doflow":"#F58518","g_transformer":"#54A24B","causal_transformer":"#B279A2"}
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,metric,title in zip(axs,("agreement","expected_regret"),("One-step oracle agreement","One-step expected regret")):
        vals=[report["aggregate_all"][m][metric] for m in methods]
        labels=["Selected 2D","DoFlow","G-Transformer\nadaptation","Causal Transformer\nadaptation"]
        ax.bar(labels, vals, color=[colors[m] for m in methods])
        ax.set_title(title);ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.25)
        if metric=="agreement": ax.set_ylabel("Top-1 agreement")
        else: ax.set_ylabel("Burden regret (lower is better)")
    fig.suptitle("One-step recommendation comparison on matching confirmatory cohorts")
    fig.tight_layout();fig.savefig(OUT/"comparison.png",dpi=180,bbox_inches="tight");fig.savefig(OUT/"comparison.svg",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for m in methods:
        c=report["margin_curves"][m]
        ax.plot(c["margin"],np.array(c["agreement"])*100,"o-",label=names[m],color=colors[m])
    ax.set(xlabel="Oracle top-two margin",ylabel="Top-1 agreement (%)",title="Agreement by oracle decision margin")
    ax.grid(alpha=.25);ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(OUT/"margin_curve.png",dpi=180,bbox_inches="tight");fig.savefig(OUT/"margin_curve.svg",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); rows=[report["paired_seed_difference_vs_selected2d"][m] for m in ("doflow","g_transformer","causal_transformer")]
    labels=[names[m] for m in ("doflow","g_transformer","causal_transformer")]
    for y,(lab,row) in enumerate(zip(labels,rows)):
        lo,hi=row["ci95_pp"];mid=row["agreement_difference_vs_selected2d_pp"]
        ax.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt='o',capsize=3)
    ax.axvline(0,color='k',ls='--',lw=1);ax.set_yticks(range(len(labels)),labels)
    ax.set_xlabel("Paired agreement difference vs Selected 2D (pp)");ax.set_title("Paired seed-cluster 95% intervals")
    ax.grid(axis='x',alpha=.25);fig.tight_layout()
    fig.savefig(OUT/"paired_seed_differences.png",dpi=180,bbox_inches="tight");fig.savefig(OUT/"paired_seed_differences.svg",bbox_inches="tight");plt.close(fig)


def update_parent_charts(report):
    """Add CT to the existing main one-step benchmark figures, retaining inputs."""
    base=json.loads((RESULTS/"confirmatory_report.json").read_text())
    gt=json.loads((RESULTS/"g_transformer_report.json").read_text())
    names={"selected2d":"Selected 2D","doflow":"DoFlow","g_transformer":"G-Transformer adaptation","causal_transformer":"Causal Transformer adaptation"}
    colors={"selected2d":"#4C78A8","doflow":"#F58518","g_transformer":"#54A24B","causal_transformer":"#B279A2"}
    def curve_arrays(source, method):
        curve = source.get("margin_curves", {}).get(method)
        if isinstance(curve, list):
            return ([row["mean_margin"] for row in curve],
                    [row["agreement"] for row in curve])
        if isinstance(curve, dict):
            return curve["margin"], curve["agreement"]
        return [], []
    def scenario_metric(source, scenario, method, metric="agreement"):
        rows = source["aggregate_by_scenario"]
        if method == "causal_transformer":
            return rows[method][scenario][metric]
        return rows[scenario][method][metric]
    # Main comparison: per-scenario agreement on left; all four margin curves on right.
    fig,axs=plt.subplots(1,2,figsize=(15,5.4))
    methods=("selected2d","doflow","g_transformer","causal_transformer")
    for m in methods:
        vals=[]
        for scenario in SCENARIOS:
            r=(base if m in ("selected2d","doflow") else gt if m=="g_transformer" else report)
            vals.append(scenario_metric(r, scenario, m)*100)
        axs[0].plot(range(3),vals,'o-',label=names[m],color=colors[m])
        r=(base if m in ("selected2d","doflow") else gt if m=="g_transformer" else report)
        curve_x, curve_y = curve_arrays(r, m)
        if curve_x:
            axs[1].plot(curve_x,np.asarray(curve_y)*100,'o-',label=names[m],color=colors[m])
    axs[0].set_xticks(range(3),["No Predictive","Weak","Moderate"]);axs[0].set_ylabel("Oracle top-1 agreement (%)")
    axs[0].set_title("Agreement by scenario");axs[0].grid(alpha=.25);axs[0].legend(frameon=False)
    axs[1].set_xlabel("Oracle top-two margin");axs[1].set_ylabel("Agreement (%)")
    axs[1].set_title("Agreement by oracle margin");axs[1].grid(alpha=.25);axs[1].legend(frameon=False)
    fig.suptitle("One-step comparison on the same 45 confirmatory cohorts")
    fig.tight_layout();fig.savefig(RESULTS/"confirmatory_comparison.png",dpi=180,bbox_inches="tight");fig.savefig(RESULTS/"confirmatory_comparison.svg",bbox_inches="tight");plt.close(fig)
    # Existing G-Transformer comparison figure: aggregate and per-scenario bars.
    fig,axs=plt.subplots(1,2,figsize=(14,5.5));x=np.arange(4)
    vals=[report["aggregate_all"][m]["agreement"]*100 for m in methods]
    labels=["Selected 2D","DoFlow","G-Transformer\nadaptation","Causal Transformer\nadaptation"]
    axs[0].bar(x,vals,color=[colors[m] for m in methods]);axs[0].set_xticks(x,labels)
    axs[0].tick_params(axis="x",labelsize=8)
    axs[0].set_ylabel("Oracle top-1 agreement (%)");axs[0].set_title("All scenarios");axs[0].grid(axis="y",alpha=.25)
    width=.19
    for j,m in enumerate(methods):
        source = base if m in ("selected2d", "doflow") else gt if m == "g_transformer" else report
        ys=[scenario_metric(source, s, m)*100 for s in SCENARIOS]
        axs[1].bar(np.arange(3)+(j-1.5)*width,ys,width,label=names[m],color=colors[m])
    axs[1].set_xticks(np.arange(3),["No Predictive","Weak","Moderate"]);axs[1].set_ylabel("Oracle top-1 agreement (%)")
    axs[1].set_title("By scenario");axs[1].set_ylim(0,68);axs[1].grid(axis="y",alpha=.25)
    fig.suptitle("One-step model comparison (same seeds and held-out patients)")
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53,.94), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0,0,1,.89]);fig.savefig(RESULTS/"g_transformer_comparison.png",dpi=180,bbox_inches="tight");fig.savefig(RESULTS/"g_transformer_comparison.svg",bbox_inches="tight");plt.close(fig)
    # Add the CT margin curve to existing companion figure.
    fig,ax=plt.subplots(figsize=(7,5))
    for m in methods:
        r=(base if m in ("selected2d","doflow") else gt if m=="g_transformer" else report)
        curve_x, curve_y = curve_arrays(r, m)
        ax.plot(curve_x,np.array(curve_y)*100,'o-',label=names[m],color=colors[m])
    ax.set(xlabel="Oracle top-two margin",ylabel="Agreement (%)",title="One-step agreement by oracle margin")
    ax.grid(alpha=.25);ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(RESULTS/"g_transformer_margin_curve.png",dpi=180,bbox_inches="tight");fig.savefig(RESULTS/"g_transformer_margin_curve.svg",bbox_inches="tight");plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = freeze_predictions()
    score_and_plot(frozen)


if __name__ == "__main__":
    main()
