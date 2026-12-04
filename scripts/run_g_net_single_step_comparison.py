#!/usr/bin/env python3
"""One-step G-Net-style adaptation on the saved Selected 2D confirmatory cohorts.

Factual training and validation only; local architecture adaptation, not paper
reproduction. Test predictions are frozen before oracle scoring.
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
from digest.synthetic.g_net import fit_predict
HERE=ROOT/"comparisons/food_recommendation_augmented"
DATA=HERE/"dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS=HERE/"results_selected2d_confirmatory_v4/single_step_results"
OUT=RESULTS/"g_net_single_step"; PRED=OUT/"predictions"
SCENARIOS=("no_predictive","weak","moderate"); SEEDS=tuple(range(202701,202716))
GRID=({"hidden_dim":32,"layers":1,"dropout":.1},{"hidden_dim":64,"layers":2,"dropout":.1})
METHODS=("selected2d","doflow","g_transformer","causal_transformer","g_net")
LABELS={"selected2d":"Selected 2D","doflow":"DoFlow","g_transformer":"G-Transformer adaptation","causal_transformer":"Causal Transformer adaptation","g_net":"G-Net adaptation"}
COLORS={"selected2d":"#4c78a8","doflow":"#f58518","g_transformer":"#54a24b","causal_transformer":"#b279a2","g_net":"#e45756"}
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(key):
    d=DATA/key; m=json.loads((d/"manifest.json").read_text())
    with np.load(d/"observed.npz") as z: return d,m,z["raw"],z["contexts"],z["actions"]
def main():
    OUT.mkdir(parents=True,exist_ok=True); PRED.mkdir(exist_ok=True)
    protocol={"model":"G-Net-style one-step adaptation","implementation":"Local unidirectional LSTM history encoder and candidate-food Gaussian outcome head in src/digest/synthetic/g_net.py; not the upstream repository's training/data pipeline.","cohorts":"Same saved 45 cohorts, seeds 202701-202715 in No Predictive, Weak, Moderate; manifest-defined 70/15/15 patient splits.","training":"Factual transition Gaussian likelihood; grid and stopping epoch selected by validation factual probability MSE only.","prediction":"Candidate-food next-outcome means at each test decision; each factual next outcome is scored before any update from that outcome.","grid":list(GRID),"oracle_access":"All test prediction arrays are frozen and hashed before oracle.npz is opened.","test_reuse":"Previously examined cohorts; retrospective diagnostic, not independent final-test evidence."}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    frozen={"protocol_sha256":digest(OUT/"protocol.json"),"oracle_scored":False,"cohorts":{}}
    # Fit/freeze all test predictions without reading oracle data.
    for si,sc in enumerate(SCENARIOS):
      for seed in SEEDS:
        key=f"{sc}_{seed}"; _,m,raw,ctx,act=load(key); sp=m["splits"]
        tr,va,te=(np.asarray(sp[k],int) for k in ("train","validation","test"))
        if (len(tr),len(va),len(te))!=(70,15,15): raise ValueError(key)
        st=time.perf_counter(); pred,meta=fit_predict(raw,ctx,act,tr,va,te,GRID,seed+si*100000,max_epochs=100,patience=12,batch_size=32,device="cuda" if torch.cuda.is_available() else "cpu")
        if pred.shape!=(15,raw.shape[1]-1,12,2): raise ValueError((key,pred.shape))
        path=PRED/f"{key}.npz"; np.savez_compressed(path,patient_ids=te,g_net=pred)
        frozen["cohorts"][key]={"path":str(path.relative_to(ROOT)),"sha256":digest(path),"setting":meta["selected_setting"],"epoch":meta["selected_epoch"],"validation_factual_probability_mse":meta["validation_factual_probability_mse"],"parameter_count":meta["parameter_count"],"seconds":time.perf_counter()-st}
        print("FROZEN_GNET",key,"val_mse",round(meta["validation_factual_probability_mse"],6),flush=True)
    fp=OUT/"frozen_selection.json"; fp.write_text(json.dumps(frozen,indent=2)+"\n")
    # Score after every cohort's predictions are frozen.
    scores={m:{} for m in METHODS}; margins={m:[] for m in METHODS}; records=[]
    base_report=json.loads((RESULTS/"confirmatory_report.json").read_text()); gt_report=json.loads((RESULTS/"g_transformer_report.json").read_text())
    ct_report=json.loads((RESULTS/"causal_transformer/report.json").read_text())
    for sc in SCENARIOS:
      for seed in SEEDS:
        key=f"{sc}_{seed}"; folder,m,raw,ctx,act=load(key); te=np.asarray(m["splits"]["test"],int)
        with np.load(RESULTS/key/"test_predictions_unscored.npz") as z:
          if not np.array_equal(z["patient_ids"],te): raise ValueError("baseline order "+key)
          pred={"selected2d":z["selected2d"],"doflow":z["doflow"]}
        for method,path,keyname in (("g_transformer",RESULTS/"g_transformer_predictions"/f"{key}.npz","g_transformer"),("causal_transformer",RESULTS/"causal_transformer/predictions"/f"{key}.npz","causal_transformer"),("g_net",ROOT/frozen["cohorts"][key]["path"],"g_net")):
          with np.load(path) as z:
            if not np.array_equal(z["patient_ids"],te): raise ValueError(f"{method} order {key}")
            pred[method]=z[keyname]
        # First test oracle read, after all frozen hashes have been verified.
        with np.load(folder/"oracle.npz") as z: oracle=z["means"][te]
        risk=oracle.mean(-1); best=risk.min(-1); margin=np.partition(risk,1,axis=-1)[...,1]-best
        for method,arr in pred.items():
          choice=arr.mean(-1).argmin(-1); selected=np.take_along_axis(risk,choice[...,None],-1)[...,0]
          hit=selected<=best+1e-8; regret=selected-best
          fa=act[te,1:arr.shape[1]+1]; actual=arr[np.arange(len(te))[:,None],np.arange(arr.shape[1])[None,:],fa]
          target=raw[te,1:arr.shape[1]+1,-2:]
          pp=np.c_[hit.mean(1),regret.mean(1),((actual-target)**2).mean((1,2))]; scores[method][key]=pp
          margins[method].extend(zip(margin.ravel(),hit.ravel().astype(float)))
          records.append({"cohort":key,"scenario":sc,"seed":seed,"method":method,"agreement":float(hit.mean()),"expected_regret":float(regret.mean()),"factual_mse":float(((actual-target)**2).mean()),"n_patients":len(te),"n_decisions":int(hit.size)})
        print("SCORED_GNET_SINGLE",key,flush=True)
    rng=np.random.default_rng(14091926); report={"protocol":protocol,"frozen_selection_sha256":digest(fp),"aggregate":{},"by_scenario":{},"per_cohort":records,"margin_curves":{},"paired_seed_vs_selected2d":{},"selection_sources":{"base":base_report.get("frozen_selection_sha256"),"g_transformer":gt_report.get("frozen_selection_sha256"),"causal_transformer":ct_report.get("frozen_selection_sha256")}}
    for method in METHODS:
      allp=np.concatenate(list(scores[method].values())); report["aggregate"][method]={k:float(allp[:,i].mean()) for i,k in enumerate(("agreement","expected_regret","factual_mse"))}
      report["by_scenario"][method]={}
      for sc in SCENARIOS:
        arr=np.concatenate([scores[method][f"{sc}_{sd}"] for sd in SEEDS]); report["by_scenario"][method][sc]={k:float(arr[:,i].mean()) for i,k in enumerate(("agreement","expected_regret","factual_mse"))}
      vals=np.asarray(margins[method]); curves=[]
      for ix in np.array_split(np.argsort(vals[:,0]),10): curves.append({"mean_margin":float(vals[ix,0].mean()),"agreement":float(vals[ix,1].mean()),"n":len(ix)})
      report["margin_curves"][method]=curves
    for other in METHODS:
      if other=="selected2d": continue
      diffs=np.asarray([np.concatenate([scores[other][f"{sc}_{sd}"][:,0] for sc in SCENARIOS]).mean()-np.concatenate([scores["selected2d"][f"{sc}_{sd}"][:,0] for sc in SCENARIOS]).mean() for sd in SEEDS])
      boot=np.asarray([rng.choice(diffs,len(diffs),replace=True).mean() for _ in range(10000)])
      report["paired_seed_vs_selected2d"][other]={"mean_difference_pp":float(diffs.mean()*100),"ci95_pp":(np.quantile(boot,[.025,.975])*100).tolist(),"seed_differences_pp":(diffs*100).tolist()}
    report["test_patients"]=675; report["test_decisions"]=19575
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    make_charts(report); frozen["oracle_scored"]=True;fp.write_text(json.dumps(frozen,indent=2)+"\n")
    print(json.dumps({"aggregate":report["aggregate"],"paired":report["paired_seed_vs_selected2d"],"output":str(OUT)},indent=2))
def make_charts(r):
    fig,axs=plt.subplots(1,2,figsize=(15,5))
    for ax,metric,title in ((axs[0],"agreement","One-step oracle agreement"),(axs[1],"expected_regret","One-step expected regret")):
      vals=[r["aggregate"][m][metric] for m in METHODS]; labels=[LABELS[m] for m in METHODS]; ax.bar(labels,vals,color=[COLORS[m] for m in METHODS]);ax.set_title(title);ax.tick_params(axis="x",rotation=18);ax.grid(axis="y",alpha=.25)
      if metric=="agreement": ax.set_ylabel("Top-1 agreement")
      else: ax.set_ylabel("Burden regret (lower is better)")
    fig.tight_layout();fig.savefig(OUT/"comparison.png",dpi=180,bbox_inches="tight");fig.savefig(OUT/"comparison.svg",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for m in METHODS:
      pts=r["margin_curves"][m];ax.plot([p["mean_margin"] for p in pts],[100*p["agreement"] for p in pts],"o-",label=LABELS[m],color=COLORS[m])
    ax.set(xlabel="Oracle top-two margin",ylabel="Agreement (%)",title="One-step agreement by oracle margin");ax.grid(alpha=.25);ax.legend(frameon=False);fig.tight_layout();fig.savefig(OUT/"margin_curve.png",dpi=180);fig.savefig(OUT/"margin_curve.svg");plt.close(fig)
    comps=list(r["paired_seed_vs_selected2d"]);fig,ax=plt.subplots(figsize=(8,5))
    for i,m in enumerate(comps):
      row=r["paired_seed_vs_selected2d"][m];lo,hi=row["ci95_pp"];mu=row["mean_difference_pp"];ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt="o",capsize=4,color=COLORS[m]);ax.scatter(row["seed_differences_pp"],np.full(15,i)+np.linspace(-.08,.08,15),s=16,alpha=.45,color="#555")
    ax.axvline(0,color="black",ls="--");ax.set_yticks(range(len(comps)),[f"{LABELS[m]} − Selected 2D" for m in comps]);ax.set_xlabel("Paired seed-cluster difference (percentage points)");ax.grid(axis="x",alpha=.25);fig.tight_layout();fig.savefig(OUT/"paired_seed_differences.png",dpi=180);fig.savefig(OUT/"paired_seed_differences.svg");plt.close(fig)
if __name__=="__main__": main()
