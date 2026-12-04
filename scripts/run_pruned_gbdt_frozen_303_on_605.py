#!/usr/bin/env python3
"""Evaluate a development-fitted Pruned GBDT on the seed-605 test patients.

Population coefficients and both ridge penalties are selected using only
the 303 development batch, then frozen. The factual-prefix patient ridge
correction is the only component updated on 605 test patients.
"""
from __future__ import annotations

import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import pruned_digest_nutrition_fodmap_v5 as model

BASE = ROOT / "comparisons/food_recommendation_augmented"
DEV = BASE / "dataset_nutrition_fodmap_v5"
TEST = BASE / "dataset_nutrition_fodmap_v5_confirmatory_seed605"
RESULTS = BASE / "results_nutrition_fodmap_v5_confirmatory_seed605/single_step_results"
REFIT = RESULTS / "pruned_gbdt_online_ridge/predictions"
OUT = BASE / "results_nutrition_fodmap_v5_frozen_303_transfer_seed605"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS303 = range(303101, 303116)
SEEDS605 = range(605101, 605146)
METHODS = ("frozen_digest", "refit_digest", "doflow", "g_transformer", "g_net", "causal_transformer")
LABELS = {"frozen_digest":"GBDT frozen from 303", "refit_digest":"GBDT refit on 605",
          "doflow":"DoFlow (saved 605 fit)", "g_transformer":"G-Transformer (saved 605 fit)",
          "g_net":"G-Net (saved 605 fit)", "causal_transformer":"Causal Transformer (saved 605 fit)"}
COLORS = {"frozen_digest":"#2a9d8f", "refit_digest":"#264653", "doflow":"#f58518",
          "g_transformer":"#54a24b", "g_net":"#e45756", "causal_transformer":"#b279a2"}
METRICS = ("top1", "top3", "top5", "regret", "factual_mse")


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drivers_for(contexts):
    return np.stack([np.asarray(contexts[p, 0, -20:])[[0, 1, 7, 9]] for p in range(len(contexts))])


def make_design_cube(raw, contexts, drivers, foods):
    n, nt = raw.shape[:2]
    pairs = np.triu_indices(foods.shape[1], 1)
    static = np.concatenate([foods, np.maximum(foods, 0), foods * foods,
                             foods[:, pairs[0]] * foods[:, pairs[1]]], axis=1)
    static -= static.mean(axis=0, keepdims=True)
    cube = np.empty((n, nt-1, len(foods), 195), dtype=np.float32)
    for i in range(n):
        for t in range(nt-1):
            z = model.logit(raw[i, t, -2:])
            common = np.r_[1., z, np.tanh(z), z[0]*z[1], float(contexts[i,t,0]), drivers[i]]
            food = np.concatenate([static[:, :48], foods*float(contexts[i,t,0]), static[:, 48:]], axis=1)
            food -= food.mean(axis=0, keepdims=True)
            cube[i,t] = np.c_[np.broadcast_to(common, (len(foods), len(common))), food]
    return cube


def factual_rows(raw, actions, ids, cube):
    times = np.arange(raw.shape[1]-1)
    x = cube[ids[:, None], times[None, :], actions[ids, 1:]].reshape(-1,195).astype(float)
    y = model.logit(raw[ids,1:,-2:]).reshape(-1,2)
    return x, y


def fit_population(X, Y, ridge):
    center = X.mean(axis=0); scale = np.maximum(X.std(axis=0), .05)
    center[0] = 0.; scale[0] = 1.
    xs = (X-center)/scale
    penalty = np.eye(xs.shape[1])*float(ridge); penalty[0,0] = 1e-6
    weights = np.linalg.solve(xs.T@xs+penalty, xs.T@Y)
    residual = Y-xs@weights
    noise = np.maximum(residual.var(axis=0), .03)
    return {"center":center,"scale":scale,"weights":weights,"noise":noise}


def predict_cube(raw, actions, ids, cube, foods, fitted, patient_lambda):
    x=(cube[ids].astype(float)-fitted["center"])/fitted["scale"]
    pop=np.einsum("ntfd,do->ntfo",x,fitted["weights"],optimize=True)
    out=np.empty((len(ids),pop.shape[1],len(foods),2),dtype=np.float32)
    den=np.sqrt(1+np.pi*fitted["noise"]/8)
    for row,patient in enumerate(ids):
        hx=[]; hy=[]
        for t in range(pop.shape[1]):
            if hx:
                fx,fy=np.asarray(hx),np.asarray(hy)
                coef=np.linalg.solve(fx.T@fx+patient_lambda*np.eye(foods.shape[1]),fx.T@fy)
                correction=foods@coef
            else: correction=np.zeros((len(foods),2))
            out[row,t]=model.sigmoid((pop[row,t]+correction)/den)
            action=int(actions[patient,t+1])
            hx.append(foods[action].copy())
            hy.append(model.logit(raw[patient,t+1,-2:])-pop[row,t,action])
    return out


def factual_mse(pred, raw, actions, ids):
    t=pred.shape[1]
    logged=actions[ids,1:t+1]
    p=pred[np.arange(len(ids))[:,None],np.arange(t)[None,:],logged]
    y=raw[ids,1:t+1,-2:]
    return float(np.mean((p-y)**2))


def load_cohort(root, scenario, seed):
    cohort=f"{scenario}_{seed}"; folder=root/cohort
    manifest=json.loads((folder/"manifest.json").read_text())
    with np.load(folder/"observed.npz") as z: raw,contexts,actions=z["raw"],z["contexts"],z["actions"]
    return cohort,folder,manifest,raw,contexts,actions


def choose_weights(pred, oracle):
    # Port of alpha_calibration: fit one global GI weight to equal-weight
    # oracle pairwise margins, with shrinkage toward .5. This is not direct
    # regret minimization.
    alphas=np.linspace(0,1,101)
    truth_obj=.5*(oracle[...,0]+oracle[...,1])
    preferred=truth_obj.argmin(axis=-1)
    chosen_truth=np.take_along_axis(truth_obj,preferred[...,None],axis=-1)
    gi_pref=np.take_along_axis(pred[...,0],preferred[...,None],axis=-1)
    mh_pref=np.take_along_axis(pred[...,1],preferred[...,None],axis=-1)
    target=truth_obj-chosen_truth
    gi_margin=pred[...,0]-gi_pref
    mh_margin=pred[...,1]-mh_pref
    keep=np.broadcast_to(np.arange(pred.shape[-2])!=preferred[...,None],preferred.shape+(pred.shape[-2],))
    gi_margin=gi_margin[keep]; mh_margin=mh_margin[keep]; target=target[keep]
    losses=[]
    for alpha in alphas:
        margins=alpha*gi_margin+(1-alpha)*mh_margin
        diff=np.abs(margins-target)
        huber=np.where(diff<=1.,.5*diff**2,diff-.5)
        losses.append(float(np.mean(huber)+.1*(alpha-.5)**2))
    idx=int(np.argmin(losses))
    return float(alphas[idx]), {"rule":"pairwise Huber fit to equal-weight oracle margins; regularization 0.1*(alpha-0.5)^2; Huber delta 1.0",
                                "alpha_grid":alphas.tolist(),"validation_loss":losses}


def score(pred, oracle, raw, actions, ids, alpha):
    truth=alpha*oracle[...,0]+(1-alpha)*oracle[...,1]
    burden=alpha*pred[...,0]+(1-alpha)*pred[...,1]
    choice=burden.argmin(axis=-1)
    chosen=np.take_along_axis(truth,choice[...,None],axis=-1)[...,0]
    opt=truth.argmin(axis=-1)
    order=np.argsort(burden,axis=-1)
    t=pred.shape[1]
    logged=actions[ids,1:t+1]
    factual=pred[np.arange(len(ids))[:,None],np.arange(t)[None,:],logged]
    observed=raw[ids,1:t+1,-2:]
    return {"top1":(choice==opt).astype(float),
            "top3":np.any(order[...,:3]==opt[...,None],axis=-1).astype(float),
            "top5":np.any(order[...,:5]==opt[...,None],axis=-1).astype(float),
            "regret":chosen-truth.min(axis=-1),
            "factual_mse":np.mean((factual-observed)**2,axis=-1)}


def boot(values, rng, n=20000):
    a=np.asarray(values,float); draws=rng.integers(0,len(a),size=(n,len(a)))
    return [float(v) for v in np.quantile(a[draws].mean(axis=1),[.025,.975])]


def summarize(seed_metrics):
    seeds=sorted(seed_metrics); rng=np.random.default_rng(20261106)
    absolute={}; paired={}; by_scenario={}
    for method in METHODS:
        absolute[method]={}
        for metric in METRICS:
            vals=[np.mean([seed_metrics[s][sc][method][metric] for sc in SCENARIOS]) for s in seeds]
            absolute[method][metric]={"mean":float(np.mean(vals)),"ci95":boot(vals,rng)}
    for method in METHODS[1:]:
        paired[method]={}
        for metric in METRICS:
            vals=[np.mean([seed_metrics[s][sc]["frozen_digest"][metric]-seed_metrics[s][sc][method][metric] for sc in SCENARIOS]) for s in seeds]
            paired[method][metric]={"mean":float(np.mean(vals)),"ci95":boot(vals,rng)}
    for sc in SCENARIOS:
        by_scenario[sc]={}
        for method in METHODS:
            by_scenario[sc][method]={}
            for metric in ("top1","regret","factual_mse"):
                vals=[seed_metrics[s][sc][method][metric] for s in seeds]
                by_scenario[sc][method][metric]={"mean":float(np.mean(vals)),"ci95":boot(vals,rng)}
    return absolute,paired,by_scenario,seeds


def plot_results(summary):
    absolute,paired,by_scenario=summary
    fields=[("top1","Top-1 agreement","percent"),("top3","Top-3 inclusion","percent"),
            ("top5","Top-5 inclusion","percent"),("regret","Weighted oracle regret","value"),
            ("factual_mse","Factual probability MSE","value")]
    fig,axes=plt.subplots(2,3,figsize=(16,9)); axes=axes.flat
    for ax,(metric,title,kind) in zip(axes,fields):
        vals=np.array([absolute[m][metric]["mean"] for m in METHODS]);
        lo=np.array([absolute[m][metric]["ci95"][0] for m in METHODS]); hi=np.array([absolute[m][metric]["ci95"][1] for m in METHODS])
        bars=ax.bar(np.arange(len(METHODS)),vals,yerr=[vals-lo,hi-vals],capsize=3,color=[COLORS[m] for m in METHODS])
        ax.set_title(title); ax.set_xticks(np.arange(len(METHODS)),[LABELS[m] for m in METHODS],rotation=24,ha="right",fontsize=8); ax.grid(axis="y",alpha=.25)
        if kind=="percent": ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"{v:.0%}"))
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,b.get_height(),f"{v:.3f}" if kind=="value" else f"{v:.1%}",ha="center",va="bottom",fontsize=7)
    axes[-1].axis("off")
    fig.suptitle("Frozen development GBDT transferred to seed-605 test patients\n95% bootstrap intervals over 45 seed clusters")
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(OUT/"frozen_transfer_comparison.png",dpi=180); fig.savefig(OUT/"frozen_transfer_comparison.svg"); plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,(metric,title) in zip(axes,[("top1","Top-1 agreement"),("regret","Weighted regret"),("factual_mse","Factual probability MSE")]):
        for method in METHODS:
            means=[by_scenario[sc][method][metric]["mean"] for sc in SCENARIOS]
            lo=[by_scenario[sc][method][metric]["ci95"][0] for sc in SCENARIOS]; hi=[by_scenario[sc][method][metric]["ci95"][1] for sc in SCENARIOS]
            ax.errorbar(range(3),means,yerr=[np.asarray(means)-lo,np.asarray(hi)-means],marker="o",capsize=2,label=LABELS[method],color=COLORS[method])
        ax.set_title(title); ax.set_xticks(range(3),[s.replace("_"," ").title() for s in SCENARIOS]); ax.grid(alpha=.25)
        if metric=="top1": ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"{v:.0%}"))
    axes[-1].legend(fontsize=7); fig.suptitle("Seed-605 results by scenario"); fig.tight_layout(); fig.savefig(OUT/"frozen_transfer_by_scenario.png",dpi=180); fig.savefig(OUT/"frozen_transfer_by_scenario.svg"); plt.close(fig)

    comparators=METHODS[1:]; fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric,title,mult in zip(axes,("top1","regret"),("Top-1 difference (percentage points)","Weighted regret difference"),(100,1)):
        mean=np.array([paired[m][metric]["mean"]*mult for m in comparators]); lo=np.array([paired[m][metric]["ci95"][0]*mult for m in comparators]); hi=np.array([paired[m][metric]["ci95"][1]*mult for m in comparators]); y=np.arange(len(comparators))
        ax.errorbar(mean,y,xerr=[mean-lo,hi-mean],fmt="o",capsize=4,color="#264653"); ax.axvline(0,color="black",lw=1); ax.set_yticks(y,[LABELS[m] for m in comparators],fontsize=8); ax.set_title(title); ax.grid(axis="x",alpha=.25)
        ax.set_xlabel("Positive favors frozen GBDT" if metric=="top1" else "Negative favors frozen GBDT")
    fig.suptitle("Frozen GBDT minus reference methods (paired seed-cluster intervals)\nReference methods were fitted on 605; these are not train-size-matched contrasts")
    fig.tight_layout(); fig.savefig(OUT/"frozen_transfer_paired_differences.png",dpi=180); fig.savefig(OUT/"frozen_transfer_paired_differences.svg"); plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((DEV/"food_catalog.json").read_text()); foods,_=model.catalog_features(catalog)
    fitted_by_scenario={}; selected={}; validation_predictions=[]; validation_oracles=[]

    # Pool all 15 development cohorts' factual training transitions within scenario.
    for scenario in SCENARIOS:
        rows=[]; targets=[]; val_records=[]
        for seed in SEEDS303:
            cohort,folder,manifest,raw,contexts,actions=load_cohort(DEV,scenario,seed)
            train=np.asarray(manifest["splits"]["train"],int); val=np.asarray(manifest["splits"]["validation"],int)
            cube=make_design_cube(raw,contexts,drivers_for(contexts),foods)
            X,Y=factual_rows(raw,actions,train,cube); rows.append(X); targets.append(Y)
            val_records.append((cohort,folder,raw,contexts,actions,val,cube,sha(folder/"observed.npz")))
        X=np.concatenate(rows); Y=np.concatenate(targets)
        candidates=[]
        fits={}
        for ridge in model.POPULATION_RIDGES:
            fit=fit_population(X,Y,ridge); fits[float(ridge)]=fit
            for lam in model.ONLINE_RIDGE_LAMBDAS:
                errors=[]
                for _,_,raw,_,actions,val,cube,_ in val_records:
                    pred=predict_cube(raw,actions,val,cube,foods,fit,float(lam))
                    errors.append(factual_mse(pred,raw,actions,val))
                candidates.append({"population_ridge":float(ridge),"patient_lambda":float(lam),"validation_factual_mse":float(np.mean(errors))})
        chosen=min(candidates,key=lambda x:(x["validation_factual_mse"],list(model.POPULATION_RIDGES).index(x["population_ridge"]),list(model.ONLINE_RIDGE_LAMBDAS).index(x["patient_lambda"])))
        frozen=fits[chosen["population_ridge"]]; fitted_by_scenario[scenario]=(frozen,chosen["patient_lambda"])
        selected[scenario]={"training_cohorts":[f"{scenario}_{s}" for s in SEEDS303],"training_patient_count":15*70,
                            "selected":chosen,"grid":candidates,"design_features":195,
                            "frozen_population_sha256":None}
        # Validation predictions are used only to choose one global outcome weight.
        for cohort,folder,raw,contexts,actions,val,cube,observed_hash in val_records:
            pred=predict_cube(raw,actions,val,cube,foods,frozen,chosen["patient_lambda"])
            with np.load(folder/"oracle.npz") as z: oracle=z["means"][val]
            validation_predictions.append(pred); validation_oracles.append(oracle)

    alpha,alpha_trace=choose_weights(np.concatenate(validation_predictions),np.concatenate(validation_oracles))
    seed_metrics={s:{sc:{} for sc in SCENARIOS} for s in SEEDS605}
    per_cohort=[]; pred_dir=OUT/"predictions"; pred_dir.mkdir(exist_ok=True)
    frozen_serialized={}
    for scenario,(fit,patient_lambda) in fitted_by_scenario.items():
        path=OUT/f"population_{scenario}.npz"
        np.savez_compressed(path,center=fit["center"],scale=fit["scale"],weights=fit["weights"],noise=fit["noise"])
        selected[scenario]["frozen_population_sha256"]=sha(path)
        frozen_serialized[scenario]=path.name

    for scenario in SCENARIOS:
        fit,patient_lambda=fitted_by_scenario[scenario]
        for seed in SEEDS605:
            cohort,folder,manifest,raw,contexts,actions=load_cohort(TEST,scenario,seed)
            test=np.asarray(manifest["splits"]["test"],int); cube=make_design_cube(raw,contexts,drivers_for(contexts),foods)
            frozen_pred=predict_cube(raw,actions,test,cube,foods,fit,patient_lambda)
            np.savez_compressed(pred_dir/f"{cohort}.npz",prediction=frozen_pred,patient_ids=test)
            # Oracle is read after the frozen prediction is written.
            with np.load(folder/"oracle.npz") as z: oracle=z["means"][test]
            preds={"frozen_digest":frozen_pred}
            with np.load(REFIT/f"{cohort}.npz") as z:
                prediction_key = "pruned_digest_online_ridge" if "pruned_digest_online_ridge" in z.files else "pruned_gbdt_online_ridge"
                preds["refit_digest"] = z[prediction_key]
            with np.load(RESULTS/"predictions"/f"{cohort}.npz") as z:
                for key in METHODS[2:]: preds[key]=z[key]
            for method,pred in preds.items():
                m=score(pred,oracle,raw,actions,test,alpha)
                seed_metrics[seed][scenario][method]={key:float(np.mean(val)) for key,val in m.items()}
                per_cohort.append({"cohort":cohort,"scenario":scenario,"seed":seed,"method":method,**seed_metrics[seed][scenario][method]})
    absolute,paired,by_scenario,seeds=summarize(seed_metrics)
    report={"purpose":"Frozen development-to-seed-605 transfer; no 605 population fit or penalty selection.",
            "selection_status":"Development validation and oracle information were previously examined; this transfer is descriptive/post-selection, not independent confirmation.",
            "weighting":{"rule":alpha_trace["rule"],"alpha_gi":alpha,"alpha_mh":1-alpha,"trace":alpha_trace},
            "population_selection":selected,"seed_clusters":seeds,"test_cohorts":135,"test_patients":4050,"test_decisions":117450,
            "patient_adaptation":"Only factual-prefix online ridge updates on each 605 test patient; penalty fixed from 303 validation.",
            "comparisons_note":"605-refit GBDT and saved comparator predictions are contextual references, each fitted using 605 cohort training/validation data; cross-method differences are not train-size-matched.",
            "absolute":absolute,"paired_frozen_minus_reference":paired,"by_scenario":by_scenario}
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(per_cohort[0])); w.writeheader(); w.writerows(per_cohort)
    (OUT/"frozen_selection.json").write_text(json.dumps({"report":{k:v for k,v in report.items() if k not in ("absolute","paired_frozen_minus_reference","by_scenario")},"population_models":frozen_serialized},indent=2)+"\n")
    plot_results((absolute,paired,by_scenario))
    lines=["# Frozen Pruned GBDT transfer to seed-605 test patients","",
      "The population model was pooled and fitted on the 303 development training patients within each scenario. Its population coefficients and both ridge penalties were then frozen. On 605, the only updating component was online ridge using each held-out test patient's own factual prefix. No 605 training or validation rows were used for the frozen model or its penalties.","",
      f"A single GI/MH weight was calibrated on pooled 303 validation predictions using pairwise Huber loss against equal-weight oracle margins, with regularization toward 0.5: GI weight = {alpha:.2f}, MH weight = {1-alpha:.2f}. It is held fixed on 605. Development and 605 oracle results had both previously been examined, so this is a transfer analysis, not independent confirmation.","",
      "The refitted 605 GBDT and saved comparators are shown as context; they were trained/selected using 605 training/validation data. Their comparisons with the frozen GBDT are not matched for training data.","",
      "## Charts","","![Comparison](frozen_transfer_comparison.png)","","![Scenario results](frozen_transfer_by_scenario.png)","","![Paired differences](frozen_transfer_paired_differences.png)","",
      "All uncertainty intervals are 95% percentile bootstrap intervals over 45 seed clusters, keeping the three scenarios grouped. See `report.json`, `cohort_metrics.csv`, `frozen_selection.json`, and `predictions/` for the run details and outputs.",""]
    (OUT/"README.md").write_text("\n".join(lines))
    print(f"Saved frozen transfer experiment and charts to {OUT}")


if __name__=="__main__": main()
