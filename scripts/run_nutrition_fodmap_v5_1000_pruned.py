#!/usr/bin/env python3
"""Fit ablation-trimmed Pruned GBDT + online ridge on the 1,000-patient v5 set."""
from __future__ import annotations
import csv, hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gbdt.synthetic import pruned_gbdt_nutrition_fodmap_v5 as model

BASE = ROOT / "comparisons/food_recommendation_augmented"
DATA = BASE / "dataset_nutrition_fodmap_v5_1000_patients"
OUT = BASE / "results_nutrition_fodmap_v5_1000_patients/pruned_online_ridge_ablation_trimmed"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(303101, 303116))
RIDGES = (10.0, 100.0)
LAMBDAS = (1.0, 10.0, 100.0, 1000.0)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def trimmed_design(state, context, drivers, foods):
    """Keep state/context/baseline + linear and pairwise food terms.

    Ablations support online ridge and named FODMAP descriptors. Positive-part,
    squared, and food-by-context blocks were dropped for negligible ablation
    gains; pairwise terms remain because their removal worsened factual MSE.
    """
    state_logit=model.logit(state)
    common=np.r_[1.0,*state_logit,*np.tanh(state_logit),
                 state_logit[0]*state_logit[1],float(context),drivers]
    foods=np.asarray(foods,dtype=float)
    ii,jj=np.triu_indices(foods.shape[1],1)
    food_block=np.concatenate([foods, foods[:,ii]*foods[:,jj]],axis=1)
    food_block-=food_block.mean(axis=0,keepdims=True)
    design=np.c_[np.broadcast_to(common,(len(foods),len(common))),food_block]
    if design.shape[1]!=147: raise ValueError(f"Expected 147 columns, got {design.shape[1]}")
    return design

def fit_population(raw,contexts,actions,train,foods,ridge):
    xrows=[]; yrows=[]
    for p in train:
        drivers=np.asarray(contexts[p,0,-20:])[[0,1,7,9]]
        for t in range(raw.shape[1]-1):
            xrows.append(trimmed_design(raw[p,t,-2:],contexts[p,t,0],drivers,foods)[int(actions[p,t+1])])
            yrows.append(model.logit(raw[p,t+1,-2:]))
    x=np.asarray(xrows); y=np.asarray(yrows)
    center=x.mean(0); scale=np.maximum(x.std(0),.05); center[0]=0.; scale[0]=1.
    xs=(x-center)/scale; penalty=np.eye(xs.shape[1])*ridge; penalty[0,0]=1e-6
    weights=np.linalg.solve(xs.T@xs+penalty,xs.T@y)
    noise=np.maximum((y-xs@weights).var(0),.03)
    return {"center":center,"scale":scale,"weights":weights,"noise":noise,
            "ridge":float(ridge),"train_rows":int(len(y)),"feature_count":int(xs.shape[1])}

def predict(raw,contexts,actions,ids,foods,fit,lam):
    out=np.empty((len(ids),raw.shape[1]-1,len(foods),2),dtype=np.float32)
    for ri,p in enumerate(ids):
        drivers=np.asarray(contexts[p,0,-20:])[[0,1,7,9]]; hx=[]; hy=[]
        for t in range(raw.shape[1]-1):
            d=trimmed_design(raw[p,t,-2:],contexts[p,t,0],drivers,foods)
            pop=((d-fit['center'])/fit['scale'])@fit['weights']
            correction=np.zeros((len(foods),2))
            if hx:
                fx=np.asarray(hx); fy=np.asarray(hy)
                coef=np.linalg.solve(fx.T@fx+lam*np.eye(foods.shape[1]),fx.T@fy)
                correction=foods@coef
            out[ri,t]=model.sigmoid((pop+correction)/np.sqrt(1+np.pi*fit['noise'][None,:]/8))
            a=int(actions[p,t+1]); hx.append(foods[a].copy())
            hy.append(model.logit(raw[p,t+1,-2:])-pop[a])
    return out

def factual_mse(pred,raw,actions,ids):
    fact=pred[np.arange(len(ids))[:,None],np.arange(pred.shape[1])[None,:],actions[ids,1:pred.shape[1]+1]]
    target=raw[ids,1:pred.shape[1]+1,-2:]
    return float(np.mean((fact-target)**2))

def score(pred,oracle,raw,actions,ids):
    truth=oracle.mean(-1); burden=pred.mean(-1); choice=burden.argmin(-1)
    selected=np.take_along_axis(truth,choice[...,None],-1)[...,0]; best=truth.min(-1)
    order=np.argsort(burden,-1); oracle_best=truth.argmin(-1)
    fact=pred[np.arange(len(ids))[:,None],np.arange(pred.shape[1])[None,:],actions[ids,1:pred.shape[1]+1]]
    target=raw[ids,1:pred.shape[1]+1,-2:]
    return {"top1_agreement":(selected<=best+1e-8).astype(float),
      "top1_regret":selected-best,
      "top3_inclusion":np.any(order[...,:3]==oracle_best[...,None],-1).astype(float),
      "top5_inclusion":np.any(order[...,:5]==oracle_best[...,None],-1).astype(float),
      "factual_mse":np.mean((fact-target)**2,-1)}

def main():
    global OUT, DATA, SEEDS
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    DATA, OUT, SEEDS = args.data, args.output, tuple(args.seeds)
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'predictions').mkdir(exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
    catalog=json.loads((DATA/'food_catalog.json').read_text()); foods,names=model.catalog_features(catalog)
    try:
        import torch
        torch.set_num_threads(1); gpu_available=torch.cuda.is_available()
    except Exception: gpu_available=False
    try:
        smi=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        gpu_hardware=smi.stdout.strip() if smi.returncode==0 else 'not detected'
    except Exception: gpu_hardware='not detected'
    protocol={"dataset":str(DATA.relative_to(ROOT)),"cohorts":len(SCENARIOS)*len(SEEDS),"patients_per_cohort":1000,"total_patients":len(SCENARIOS)*len(SEEDS)*1000,
      "split_per_cohort":{"train":700,"validation":150,"test":150},
      "method":"Ablation-trimmed Pruned GBDT population ridge + factual-prefix online ridge over 16 centered food descriptors.",
      "architecture":"147 population coefficients per outcome: 11 shared terms + 16 linear food terms + 120 pairwise terms; no positive-part, squared-food, or food-by-context terms. Retains baseline drivers and all named FODMAP descriptors; excludes aggregate load, exposure memory, and food-by-state interactions.",
      "ablation_basis":"Prior saved pruned GBDT ablations: online ridge and named FODMAP descriptors improve metrics; removing food-by-context or positive-part/squared terms has negligible effect; removing pairwise terms worsens factual MSE. See prior component ablation report.",
      "selection":"Population ridge {10,100} and patient lambda {1,10,100,1000}; validation factual probability MSE only; no oracle is read during fitting/selection.",
      "test":"Frozen predictions are written before the test oracle is read, for descriptive held-out metrics.",
      "compute":"NumPy/linear algebra CPU implementation; CUDA is not used. Timings are recorded per cohort. The RSS column is the process high-water mark at cohort completion (cumulative), and the summary reports the whole-run peak; GPU visibility is reported separately.",
      "gpu":{"torch_cuda_available":bool(gpu_available),"hardware_query":gpu_hardware,"model_gpu_usage_bytes":0}}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    model_records=[]; cost_rows=[]; selections=[]
    for sc in SCENARIOS:
      for seed in SEEDS:
        key=f'{sc}_{seed}'; folder=DATA/key; manifest=json.loads((folder/'manifest.json').read_text())
        with np.load(folder/'observed.npz') as z: raw,ctx,acts=(z[k].copy() for k in ('raw','contexts','actions'))
        tr,va,te=(np.asarray(manifest['splits'][k],int) for k in ('train','validation','test'))
        wall0=time.perf_counter(); cpu0=time.process_time(); rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        cache={}; grid=[]; best=None
        for ridge in RIDGES:
          fit=fit_population(raw,ctx,acts,tr,foods,ridge); cache[ridge]=fit
          for lam in LAMBDAS:
            vp=predict(raw,ctx,acts,va,foods,fit,lam); mse=factual_mse(vp,raw,acts,va)
            rec={"population_ridge":ridge,"patient_lambda":lam,"validation_factual_mse":mse}; grid.append(rec)
            if best is None or mse<best[0]: best=(mse,ridge,lam)
        _,ridge,lam=best; fit=cache[ridge]
        pred=predict(raw,ctx,acts,te,foods,fit,lam)
        pp=OUT/'predictions'/f'{key}.npz'; np.savez_compressed(pp,patient_ids=te,predictions=pred)
        mp=OUT/'models'/f'{key}.npz'; np.savez_compressed(mp,center=fit['center'],scale=fit['scale'],weights=fit['weights'],noise=fit['noise'],foods=foods)
        record={"cohort":key,"scenario":sc,"seed":seed,"selected_population_ridge":ridge,"selected_patient_lambda":lam,
          "validation_factual_mse":float(best[0]),"population_feature_count":fit['feature_count'],"train_rows":fit['train_rows'],
          "prediction_file_bytes":pp.stat().st_size,"model_file_bytes":mp.stat().st_size,"model_file":str(mp.relative_to(ROOT)),
          "prediction_file":str(pp.relative_to(ROOT)),"prediction_sha256":sha(pp),"model_sha256":sha(mp),"observed_sha256":sha(folder/'observed.npz'),"validation_grid":grid}
        model_records.append(record); selections.append({k:v for k,v in record.items() if k not in ('validation_grid',)})
        cost_rows.append({"cohort":key,"scenario":sc,"seed":seed,"wall_seconds":time.perf_counter()-wall0,
          "process_cpu_seconds":time.process_time()-cpu0,"process_peak_rss_bytes_cumulative":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
          "model_file_bytes":mp.stat().st_size,"prediction_file_bytes":pp.stat().st_size,"gpu_used":False,"gpu_memory_bytes":0})
        print('FROZEN',key,'wall_s',round(cost_rows[-1]['wall_seconds'],2),flush=True)
    (OUT/'selected_settings.json').write_text(json.dumps(selections,indent=2)+'\n')
    (OUT/'model_manifest.json').write_text(json.dumps(model_records,indent=2)+'\n')
    per=[]
    for sc in SCENARIOS:
      for seed in SEEDS:
        key=f'{sc}_{seed}'; folder=DATA/key
        with np.load(folder/'observed.npz') as z: raw,acts=z['raw'],z['actions']
        with np.load(folder/'manifest.json' if False else folder/'oracle.npz') as z: oracle=z['means']
        ids=np.asarray(json.loads((folder/'manifest.json').read_text())['splits']['test'],int)
        with np.load(OUT/'predictions'/f'{key}.npz') as z: pred=z['predictions']
        metrics=score(pred,oracle[ids],raw,acts,ids)
        r={'cohort':key,'scenario':sc,'seed':seed,'test_patients':len(ids),'test_decisions':len(ids)*29}
        r.update({k:float(np.mean(v)) for k,v in metrics.items()}); per.append(r)
        print('SCORED',key,flush=True)
    write_csv(OUT/'per_cohort_metrics.csv',per); write_csv(OUT/'computational_costs_per_cohort.csv',cost_rows)
    metrics=('top1_agreement','top1_regret','top3_inclusion','top5_inclusion','factual_mse'); summary=[]
    for sc in SCENARIOS:
      rows=[r for r in per if r['scenario']==sc]
      summary.append({'scenario':sc,'cohorts':len(rows),'test_patients':sum(r['test_patients'] for r in rows),**{m:float(np.mean([r[m] for r in rows])) for m in metrics}})
    summary.append({'scenario':'overall','cohorts':len(per),'test_patients':sum(r['test_patients'] for r in per),**{m:float(np.mean([r[m] for r in per])) for m in metrics}})
    write_csv(OUT/'summary_metrics.csv',summary)
    # Seed-cluster summary gives equal weight to each cohort seed across scenarios.
    cluster=[]
    for seed in SEEDS:
      rows=[r for r in per if r['seed']==seed]
      cluster.append({'seed':seed,**{m:float(np.mean([r[m] for r in rows])) for m in metrics}})
    write_csv(OUT/'per_seed_metrics.csv',cluster)
    fig,axs=plt.subplots(1,3,figsize=(14,4.5))
    labels=['No Predictive','Weak','Moderate','Overall']; x=np.arange(4)
    for ax,m,title in zip(axs,('top1_agreement','top1_regret','factual_mse'),('Top-1 oracle agreement','Top-1 regret','Factual probability MSE')):
      vals=[r[m] for r in summary]; ax.bar(x,vals,color=['#72b7b2','#4c78a8','#f58518','#555555']); ax.set_xticks(x,labels,rotation=18); ax.set_title(title); ax.grid(axis='y',alpha=.25)
      if m=='top1_agreement': ax.set_ylabel('Fraction')
    fig.suptitle('Ablation-trimmed Pruned GBDT + online ridge (1,000 patients/cohort)'); fig.tight_layout(); fig.savefig(OUT/'model_metrics.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.5))
    axs[0].bar(['Wall clock','CPU time'],[np.mean([r['wall_seconds'] for r in cost_rows]),np.mean([r['process_cpu_seconds'] for r in cost_rows])],color=['#4c78a8','#72b7b2']); axs[0].set_title('Mean compute per cohort (s)')
    axs[1].bar(['Model archive','Prediction archive'],[np.mean([r['model_file_bytes'] for r in model_records])/1024,np.mean([r['prediction_file_bytes'] for r in model_records])/1024],color=['#54a24b','#f58518']); axs[1].set_title('Mean saved size per cohort (KiB)')
    axs[2].bar(['GPU used','GPU memory'],[0,0],color='#9d755d'); axs[2].set_title('GPU use (CPU-only implementation)')
    for ax in axs: ax.grid(axis='y',alpha=.25)
    fig.suptitle('Computational cost and artifact sizes'); fig.tight_layout(); fig.savefig(OUT/'computational_costs.png',dpi=180); plt.close(fig)
    total_model=sum(r['model_file_bytes'] for r in model_records); total_pred=sum(r['prediction_file_bytes'] for r in model_records)
    cost_summary={'total_wall_seconds':sum(r['wall_seconds'] for r in cost_rows),'total_process_cpu_seconds':sum(r['process_cpu_seconds'] for r in cost_rows),
      'mean_wall_seconds_per_cohort':float(np.mean([r['wall_seconds'] for r in cost_rows])),
      'mean_process_cpu_seconds_per_cohort':float(np.mean([r['process_cpu_seconds'] for r in cost_rows])),
      'peak_process_rss_bytes':max(r['process_peak_rss_bytes_cumulative'] for r in cost_rows),'saved_model_bytes_total':total_model,
      'saved_prediction_bytes_total':total_pred,'gpu_used':False,'gpu_memory_bytes':0,'gpu_hardware_detected':gpu_hardware,
      'model_coefficient_count_per_outcome':147,'model_coefficient_count_total':294,'model_artifact_count':len(model_records)}
    (OUT/'computational_cost_summary.json').write_text(json.dumps(cost_summary,indent=2)+'\n')
    (OUT/'README.md').write_text(f'''# 1,000-patient v5 Pruned GBDT run\n\nDataset: `{DATA}`. Results: `{OUT}`.\n\nThis run uses the ablation-trimmed Pruned GBDT population model (147 columns per outcome: shared state/context/baseline, 16 linear food features, and 120 pairwise food features) with factual-prefix online ridge personalization. It retains the named FODMAP descriptors and baseline drivers. Positive-part, squared-food, and food-by-context feature blocks are omitted based on negligible gains in the prior saved ablations. Pairwise terms remain because removing them worsened factual MSE. Ridge penalties are selected on validation factual MSE; test oracle labels are read only after predictions are frozen.\n\nSee `protocol.json`, `selected_settings.json`, `model_manifest.json`, `per_cohort_metrics.csv`, `per_seed_metrics.csv`, and `summary_metrics.csv`. Charts are `model_metrics.png` and `computational_costs.png`. The implementation is CPU-only; GPU use and GPU memory are zero.\n''')
    print('SUMMARY',json.dumps(cost_summary),flush=True)
    print('OUT',OUT,flush=True)

if __name__=='__main__': main()
