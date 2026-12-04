#!/usr/bin/env python3
"""Run a G-Net-style LSTM g-computation adaptation on saved v4 cohorts.

Predictions are selected using factual validation probability MSE only. The
same saved cohorts, split, horizon, QMC oracle utilities, and frozen baseline
recommendations as the G-Transformer comparison are used.
"""
from __future__ import annotations

import csv, hashlib, json, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"comparisons/food_recommendation_augmented"))
from digest.synthetic.g_net import fit_predict, GNetOneStep
from digest.synthetic.g_transformer import prepare_inputs
from digest.synthetic.serving_scaled_v4_simulator import Simulator
from run_g_transformer_multistep_comparison import (
    DATA, RESULTS, OUT as GT_OUT, SCENARIOS, SEEDS, HORIZON, MODEL_PATHS,
    load, gcomp_values, digest,
)

OUT=RESULTS.parent/"multi_step_results"/"g_net_multistep"
GRID=({"hidden_dim":32,"layers":1,"dropout":0.1},
      {"hidden_dim":64,"layers":2,"dropout":0.1})
METHODS=("selected2d","doflow","g_transformer","g_net")
LABELS={"selected2d":"Selected 2D","doflow":"DoFlow",
        "g_transformer":"G-Transformer multi-step","g_net":"G-Net-style multi-step"}
COLORS={"selected2d":"#4c78a8","doflow":"#f58518",
        "g_transformer":"#54a24b","g_net":"#b279a2"}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((ROOT/"scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    evidence=np.asarray(catalog["evidence_features"],dtype=np.float32)
    device="cuda" if torch.cuda.is_available() else "cpu"
    protocol={"paper":"Li et al., G-Net, Proceedings of Machine Learning for Health (2021)",
      "paper_url":"https://proceedings.mlr.press/v158/li21a.html",
      "adaptation":"Unidirectional LSTM history encoder and candidate-food Gaussian transition head, trained by factual transition likelihood and selected by factual validation probability MSE; Monte Carlo g-computation rollout.",
      "not_reproduction":"Outcome-only adaptation for two symptoms. The published G-Net models longitudinal covariate distributions in its intended setting; this adaptation uses the benchmark's known future context/action laws and is not an exact reproduction.",
      "estimand":f"Choose one first food then follow the benchmark uniform-random food policy for {HORIZON-1} further transitions; minimize mean joint GI/MH burden over {HORIZON} transitions.",
      "selection":"Factual train transitions and factual validation probability MSE only. No oracle utilities used for fit, hyperparameter selection, or stopping.",
      "cohorts":"Same previously examined saved patient-disjoint 70/15/15 splits; 15 seeds in each of No Predictive, Weak, Moderate.",
      "rollout_paths":MODEL_PATHS,"oracle_paths":256,
      "scoring":"Reuses the exact saved simulator oracle utility arrays from the matched G-Transformer multistep run. Selected 2D, DoFlow, and G-Transformer predictions remain frozen.",
      "caveat":"Retrospective diagnostic on examined cohorts, not independent final-test evidence. G-Net and G-Transformer are horizon-evaluated; Selected 2D and DoFlow are frozen one-step recommendations evaluated as first-action policies under the same horizon utility."}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    frozen={"test_oracle_scored":False,"protocol":protocol,"cohorts":{}}
    predictions={}
    for si,scenario in enumerate(SCENARIOS):
      for seed in SEEDS:
        key=f"{scenario}_{seed}"
        folder,manifest,raw,contexts,actions,_=load(key)
        tr=np.asarray(manifest["splits"]["train"],int); va=np.asarray(manifest["splits"]["validation"],int); te=np.asarray(manifest["splits"]["test"],int)
        if (len(tr),len(va),len(te))!=(70,15,15): raise ValueError(f"Unexpected splits: {key}")
        start=time.perf_counter()
        factual,selection=fit_predict(raw,contexts,actions,tr,va,te,GRID,seed+si*100000,
                                      max_epochs=100,patience=12,batch_size=32,
                                      learning_rate=1e-3,weight_decay=1e-4,device=device)
        model=GNetOneStep(input_dim=2+contexts.shape[-1],n_foods=12,
          hidden_dim=selection["selected_setting"]["hidden_dim"],
          layers=selection["selected_setting"]["layers"],dropout=selection["selected_setting"]["dropout"],
          max_steps=raw.shape[1]+HORIZON).to(device)
        model.load_state_dict(selection["state_dict"]); model.eval()
        train_pack=prepare_inputs(raw,contexts,actions,tr)
        mean=np.asarray(selection["input_mean"],dtype=np.float32).reshape(1,1,-1)
        scale=np.asarray(selection["input_scale"],dtype=np.float32).reshape(1,1,-1)
        utility=np.zeros((len(te),raw.shape[1]-1,12),dtype=np.float32)
        for pi,p in enumerate(te):
          for t in range(raw.shape[1]-1):
            rng=np.random.default_rng(seed*1000003+int(p)*1009+t*37+17)
            utility[pi,t]=gcomp_values(model,mean,scale,raw,contexts,actions,int(p),t,evidence,rng)
        path=OUT/f"{key}.npz"
        np.savez_compressed(path,patient_ids=te,utility=utility,one_step_prediction=factual)
        predictions[key]=(utility,te)
        frozen["cohorts"][key]={"prediction_path":str(path.relative_to(ROOT)),"sha256":digest(path),
          "selected_setting":selection["selected_setting"],"selected_epoch":selection["selected_epoch"],
          "validation_factual_probability_mse":selection["validation_factual_probability_mse"],
          "parameter_count":selection["parameter_count"],"fit_and_rollout_seconds":time.perf_counter()-start}
        print("FROZEN_GNET",key,"val_mse",round(selection["validation_factual_probability_mse"],6),flush=True)
    frozen_path=OUT/"frozen_selection.json"; frozen_path.write_text(json.dumps(frozen,indent=2)+"\n")
    # Score all four policies against the shared saved simulator utilities.
    scores={m:{} for m in METHODS}; margins={m:[] for m in METHODS}; records=[]
    for scenario in SCENARIOS:
      for seed in SEEDS:
        key=f"{scenario}_{seed}"
        utility,te=predictions[key]
        with np.load(GT_OUT/f"{key}_oracle_scored.npz") as z:
          if not np.array_equal(z["patient_ids"],te): raise ValueError(f"Oracle patient ordering mismatch: {key}")
          oracle=z["utility"]
        with np.load(RESULTS/key/"test_predictions_unscored.npz") as z:
          if not np.array_equal(z["patient_ids"],te): raise ValueError(f"Baseline patient ordering mismatch: {key}")
          s2=z["selected2d"].mean(axis=-1).argmin(axis=-1); df=z["doflow"].mean(axis=-1).argmin(axis=-1)
        with np.load(GT_OUT/f"{key}.npz") as z: gt=z["utility"].argmin(axis=-1)
        choices={"selected2d":s2,"doflow":df,"g_transformer":gt,"g_net":utility.argmin(axis=-1)}
        best=oracle.argmin(axis=-1); lo=oracle.min(axis=-1)
        margin=np.partition(oracle,1,axis=-1)[...,1]-lo
        for method,choice in choices.items():
          selected=np.take_along_axis(oracle,choice[...,None],axis=-1)[...,0]
          hit=choice==best
          pp=np.c_[hit.mean(axis=1),(selected-lo).mean(axis=1)]
          scores[method][key]=pp; margins[method].extend(zip(margin.ravel(),hit.ravel().astype(float)))
          records.append({"cohort":key,"method":method,"agreement":float(hit.mean()),
            "cumulative_burden_regret":float((selected-lo).mean()),"n_patients":len(te),"n_decisions":int(hit.size)})
        print("SCORED_GNET",key,flush=True)
    report=build_report(scores,margins,records,frozen_path)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    # Also copy a combined report and charts into the established multistep result directory.
    shared=GT_OUT
    (shared/"four_method_report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (shared/"four_method_cohort_metrics.csv").open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    make_charts(report,shared)
    frozen["test_oracle_scored"]=True; frozen_path.write_text(json.dumps(frozen,indent=2)+"\n")
    (OUT/"scoring_complete.json").write_text(json.dumps({
      "test_oracle_scored":True,"frozen_selection_sha256":digest(frozen_path),
      "report_sha256":digest(OUT/"report.json"),
      "shared_report_sha256":digest(shared/"four_method_report.json")},indent=2)+"\n")
    print(json.dumps({"aggregate":report["aggregate"],"paired_seed":report["seed_cluster_bootstrap"]},indent=2))

def build_report(scores,margins,records,frozen_path):
    rng=np.random.default_rng(19012026)
    report={"protocol":json.loads((OUT/"protocol.json").read_text()),"frozen_selection_sha256":digest(frozen_path),
      "aggregate":{},"patient_bootstrap":{},"by_scenario":{},"margin_curves":{},"paired_seed_differences":{},"seed_cluster_bootstrap":{},"per_cohort":records}
    for m in METHODS:
      rows=np.concatenate(list(scores[m].values())); report["aggregate"][m]={"agreement":float(rows[:,0].mean()),"cumulative_burden_regret":float(rows[:,1].mean())}
      b=np.asarray([rows[rng.integers(len(rows),size=len(rows))].mean(axis=0) for _ in range(10000)])
      report["patient_bootstrap"][m]={"agreement_ci95":np.quantile(b[:,0],[.025,.975]).tolist(),"regret_ci95":np.quantile(b[:,1],[.025,.975]).tolist()}
      report["by_scenario"][m]=[]
      for sc in SCENARIOS:
        a=np.concatenate([scores[m][f"{sc}_{sd}"] for sd in SEEDS])
        report["by_scenario"][m].append({"scenario":sc,"agreement":float(a[:,0].mean()),"cumulative_burden_regret":float(a[:,1].mean())})
      vals=np.asarray(margins[m],float); chunks=np.array_split(np.argsort(vals[:,0]),10)
      report["margin_curves"][m]=[{"mean_margin":float(vals[ix,0].mean()),"agreement":float(vals[ix,1].mean()),"n":len(ix)} for ix in chunks]
    for other in ("selected2d","doflow","g_transformer"):
      per_seed=[]; per_seed_reg=[]; paired=[]; paired_reg=[]
      for sd in SEEDS:
        d=[]; dr=[]
        for sc in SCENARIOS:
          k=f"{sc}_{sd}"; d.extend(scores["g_net"][k][:,0]-scores[other][k][:,0]); dr.extend(scores["g_net"][k][:,1]-scores[other][k][:,1])
        per_seed.append(float(np.mean(d)));per_seed_reg.append(float(np.mean(dr)));paired.extend(d);paired_reg.extend(dr)
      boot=np.asarray([np.mean(rng.choice(per_seed,len(per_seed),replace=True)) for _ in range(10000)])
      bootr=np.asarray([np.mean(rng.choice(per_seed_reg,len(per_seed_reg),replace=True)) for _ in range(10000)])
      report["seed_cluster_bootstrap"][f"g_net_minus_{other}"]={"mean_agreement_difference":float(np.mean(per_seed)),"agreement_ci95":np.quantile(boot,[.025,.975]).tolist(),
       "mean_cumulative_regret_difference":float(np.mean(per_seed_reg)),"regret_ci95":np.quantile(bootr,[.025,.975]).tolist(),
       "per_seed_agreement_difference":dict(zip(map(str,SEEDS),per_seed)),"per_seed_regret_difference":dict(zip(map(str,SEEDS),per_seed_reg))}
      p=np.asarray(paired); pr=np.asarray(paired_reg)
      bp=np.asarray([p[rng.integers(len(p),size=len(p))].mean() for _ in range(10000)])
      bpr=np.asarray([pr[rng.integers(len(pr),size=len(pr))].mean() for _ in range(10000)])
      report["paired_patient_difference"]=report.get("paired_patient_difference",{})
      report["paired_patient_difference"][f"g_net_minus_{other}"]={"mean_agreement_difference":float(p.mean()),"agreement_ci95":np.quantile(bp,[.025,.975]).tolist(),"mean_cumulative_regret_difference":float(pr.mean()),"regret_ci95":np.quantile(bpr,[.025,.975]).tolist()}
    return report

def make_charts(report,out):
    names=METHODS; labels=[LABELS[m] for m in names]; colors=[COLORS[m] for m in names]
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    for ax,metric,title in ((axs[0],"agreement","Five-step optimal-action agreement"),(axs[1],"cumulative_burden_regret","Five-step horizon-average burden regret")):
      v=[report["aggregate"][m][metric] for m in names]
      ax.bar(labels,v,color=colors);ax.set_title(title);ax.tick_params(axis="x",rotation=15);ax.grid(axis="y",alpha=.25)
      if metric=="agreement": low=[report["patient_bootstrap"][m]["agreement_ci95"][0] for m in names];high=[report["patient_bootstrap"][m]["agreement_ci95"][1] for m in names]
      else: low=[report["patient_bootstrap"][m]["regret_ci95"][0] for m in names];high=[report["patient_bootstrap"][m]["regret_ci95"][1] for m in names]
      ax.errorbar(range(len(names)),v,yerr=[np.asarray(v)-low,np.asarray(high)-v],fmt="none",ecolor="black",capsize=4)
    fig.suptitle("Five-transition intervention: candidate now, randomized continuation");fig.tight_layout()
    fig.savefig(out/"multistep_comparison.png",dpi=180);fig.savefig(out/"multistep_comparison.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for m in names:
      pts=report["margin_curves"][m];ax.plot([p["mean_margin"] for p in pts],[100*p["agreement"] for p in pts],marker="o",label=LABELS[m],color=COLORS[m])
    ax.set_xlabel("Oracle five-step top-two burden margin");ax.set_ylabel("Optimal-action agreement (%)");ax.set_title("Agreement by multi-step oracle margin");ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(out/"multistep_margin_curve.png",dpi=180);fig.savefig(out/"multistep_margin_curve.svg");plt.close(fig)
    comps=[f"g_net_minus_{x}" for x in ("selected2d","doflow","g_transformer")]
    fig,ax=plt.subplots(figsize=(9,5));
    for i,(key,other) in enumerate(zip(comps,("selected2d","doflow","g_transformer"))):
      r=report["seed_cluster_bootstrap"][key];lo,hi=r["agreement_ci95"];mu=r["mean_agreement_difference"]
      ax.errorbar(100*mu,i,xerr=[[100*(mu-lo)],[100*(hi-mu)]],fmt="o",capsize=5,color=COLORS["g_net"])
      vals=np.asarray(list(r["per_seed_agreement_difference"].values()))*100
      ax.scatter(vals,i+np.linspace(-.08,.08,len(vals)),s=18,alpha=.45,color="#555")
    ax.axvline(0,color="black",ls="--",lw=1);ax.set_yticks(range(3),[f"G-Net − {LABELS[x]}" for x in ("selected2d","doflow","g_transformer")]);ax.set_xlabel("Agreement difference (percentage points)");ax.set_title("Paired seed-cluster differences; dots are seed blocks");ax.grid(axis="x",alpha=.25);fig.tight_layout()
    fig.savefig(out/"multistep_paired_seed_differences.png",dpi=180);fig.savefig(out/"multistep_paired_seed_differences.svg");plt.close(fig)

if __name__=="__main__": main()
