#!/usr/bin/env python3
"""High-path-count oracle rescoring for frozen multi-step recommendations."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "comparisons/food_recommendation_augmented"))
spec = importlib.util.spec_from_file_location(
    "gtransformer_multistep",
    ROOT / "scripts/run_g_transformer_multistep_comparison.py")
gm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gm)

PATHS = 256


def main():
    out = gm.OUT
    catalog = json.loads((ROOT / "scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    utilities = {m: {} for m in ("selected2d", "doflow", "g_transformer")}
    rows = []
    margins = {m: [] for m in utilities}
    for scenario in gm.SCENARIOS:
        for seed in gm.SEEDS:
            key = f"{scenario}_{seed}"
            _, manifest, raw, contexts, actions, memories = gm.load(key)
            test = np.asarray(manifest["splits"]["test"], int)
            patient_latents, permutation = gm.latent_patients(
                seed, scenario, manifest["source_seed"], catalog)
            expected = np.asarray(manifest["splits"]["train"] +
                                  manifest["splits"]["validation"] +
                                  manifest["splits"]["test"])
            if not np.array_equal(permutation, expected):
                raise ValueError(f"Generator patient ordering mismatch for {key}")
            sim = gm.Simulator(seed, catalog, alignment=0.0)
            oracle = np.zeros((len(test), raw.shape[1]-1, 12), np.float32)
            for i, patient in enumerate(test):
                for t in range(raw.shape[1]-1):
                    rng = np.random.default_rng(seed*2000003 + int(patient)*2017 + t*53 + 91)
                    oracle[i, t] = gm.vectorized_oracle_rollout(
                        sim, patient_latents[int(patient)], raw[patient,t,-2:],
                        contexts[patient,t,0], memories[patient,t], rng,
                        path_count=PATHS)
            np.savez_compressed(out/f"{key}_oracle_scored.npz", patient_ids=test,
                                utility=oracle)
            with np.load(out/f"{key}.npz") as z:
                pred = z["utility"]
                saved_ids = z["patient_ids"]
            if not np.array_equal(saved_ids, test):
                raise ValueError(f"Frozen G-Transformer patient order mismatch for {key}")
            with np.load(gm.RESULTS/key/"test_predictions_unscored.npz") as z:
                if not np.array_equal(z["patient_ids"], test):
                    raise ValueError(f"Baseline patient order mismatch for {key}")
                choices = {"selected2d":z["selected2d"].mean(-1).argmin(-1),
                           "doflow":z["doflow"].mean(-1).argmin(-1),
                           "g_transformer":pred.argmin(-1)}
            oracle_choice=oracle.argmin(-1); opt=oracle.min(-1)
            margin=np.partition(oracle,1,axis=-1)[...,1]-opt
            for method, choice in choices.items():
                value=np.take_along_axis(oracle,choice[...,None],axis=-1)[...,0]
                hit=choice==oracle_choice
                patient=np.c_[hit.mean(1),(value-opt).mean(1)]
                utilities[method][key]=patient
                margins[method].extend(zip(margin.ravel(),hit.ravel().astype(float)))
                rows.append({"cohort":key,"method":method,"agreement":float(hit.mean()),
                             "cumulative_burden_regret":float((value-opt).mean()),
                             "n_patients":len(test),"n_decisions":int(hit.size)})
            print(f"ORACLE_{PATHS}",key,flush=True)

    rng=np.random.default_rng(78192026)
    report={"protocol":json.loads((out/"protocol.json").read_text()),
            "aggregate":{},"patient_bootstrap":{},"seed_cluster_bootstrap":{},
            "paired_patient_difference":{},"by_scenario":{},"per_cohort":rows,
            "margin_curves":{},"monte_carlo_oracle_paths_per_candidate":PATHS,
            "interval_note":"Patient and seed bootstrap intervals condition on the Monte Carlo utility estimates; simulator integration uncertainty is summarized separately in monte_carlo_precision.json."}
    for method in utilities:
        arr=np.concatenate(list(utilities[method].values()))
        report["aggregate"][method]={"agreement":float(arr[:,0].mean()),"cumulative_burden_regret":float(arr[:,1].mean())}
        draws=np.asarray([arr[rng.integers(len(arr),size=len(arr))].mean(0) for _ in range(10000)])
        report["patient_bootstrap"][method]={"agreement_ci95":np.quantile(draws[:,0],[.025,.975]).tolist(),"regret_ci95":np.quantile(draws[:,1],[.025,.975]).tolist()}
        report["by_scenario"][method]=[]
        for scenario in gm.SCENARIOS:
            a=np.concatenate([utilities[method][f"{scenario}_{s}"] for s in gm.SEEDS])
            report["by_scenario"][method].append({"scenario":scenario,"agreement":float(a[:,0].mean()),"cumulative_burden_regret":float(a[:,1].mean())})
    for base in ("selected2d","doflow"):
        a=np.concatenate([utilities["g_transformer"][f"{sc}_{s}"][:,0]-utilities[base][f"{sc}_{s}"][:,0] for sc in gm.SCENARIOS for s in gm.SEEDS])
        r=np.concatenate([utilities["g_transformer"][f"{sc}_{s}"][:,1]-utilities[base][f"{sc}_{s}"][:,1] for sc in gm.SCENARIOS for s in gm.SEEDS])
        ab=np.asarray([a[rng.integers(len(a),size=len(a))].mean() for _ in range(10000)])
        rb=np.asarray([r[rng.integers(len(r),size=len(r))].mean() for _ in range(10000)])
        report["paired_patient_difference"][f"g_transformer_minus_{base}"]={"mean_agreement_difference":float(a.mean()),"agreement_ci95":np.quantile(ab,[.025,.975]).tolist(),"mean_cumulative_regret_difference":float(r.mean()),"regret_ci95":np.quantile(rb,[.025,.975]).tolist()}
        sa=[];sr=[]
        for seed in gm.SEEDS:
            aa=[];rr=[]
            for scenario in gm.SCENARIOS:
                key=f"{scenario}_{seed}"
                aa.extend(utilities["g_transformer"][key][:,0]-utilities[base][key][:,0])
                rr.extend(utilities["g_transformer"][key][:,1]-utilities[base][key][:,1])
            sa.append(float(np.mean(aa)));sr.append(float(np.mean(rr)))
        ai=np.asarray([np.mean(rng.choice(sa,len(sa),replace=True)) for _ in range(10000)])
        ri=np.asarray([np.mean(rng.choice(sr,len(sr),replace=True)) for _ in range(10000)])
        report["seed_cluster_bootstrap"][f"g_transformer_minus_{base}"]={"mean_agreement_difference":float(np.mean(sa)),"agreement_ci95":np.quantile(ai,[.025,.975]).tolist(),"mean_cumulative_regret_difference":float(np.mean(sr)),"regret_ci95":np.quantile(ri,[.025,.975]).tolist(),"per_seed_agreement_difference":dict(zip(map(str,gm.SEEDS),sa)),"per_seed_regret_difference":dict(zip(map(str,gm.SEEDS),sr))}
    for method,points in margins.items():
        arr=np.asarray(points,float); ix=np.argsort(arr[:,0]); chunks=np.array_split(ix,10)
        report["margin_curves"][method]=[{"mean_margin":float(arr[i,0].mean()),"agreement":float(arr[i,1].mean()),"n":len(i)} for i in chunks if len(i)]
    with (out/"cohort_metrics.csv").open("w",newline="") as f:
        import csv
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    gm.make_charts(report)
    (out/"scoring_complete.json").write_text(json.dumps({"test_oracle_scored":True,"oracle_paths_per_candidate":PATHS,"frozen_selection_sha256":gm.digest(out/"frozen_selection.json"),"report_sha256":gm.digest(out/"report.json")},indent=2)+"\n")
    print(json.dumps(report["aggregate"],indent=2))
    print(json.dumps(report["seed_cluster_bootstrap"],indent=2))


if __name__ == "__main__":
    main()
