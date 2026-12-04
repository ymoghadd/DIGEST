#!/usr/bin/env python3
"""Fit pruned online-ridge GBDT on saved seed-605 cohorts and refresh plots.

Only Pruned GBDT is fitted. Existing comparator predictions and scores are
reused. This is a post-selection rerun on cohorts whose oracle scores have
already been examined, not a new independent confirmation.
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
DATA = BASE / "dataset_nutrition_fodmap_v5_confirmatory_seed605"
RESULTS = BASE / "results_nutrition_fodmap_v5_confirmatory_seed605/single_step_results"
OUT = RESULTS / "pruned_digest_online_ridge"
SCENARIOS = ("no_predictive", "weak", "moderate")
METHODS = ("pruned_digest", "doflow", "g_transformer", "g_net", "causal_transformer")
LABELS = {"pruned_digest":"Pruned GBDT (online ridge)", "doflow":"DoFlow",
          "g_transformer":"G-Transformer", "g_net":"G-Net",
          "causal_transformer":"Causal Transformer"}
COLORS = {"pruned_digest":"#2a9d8f", "doflow":"#f58518",
          "g_transformer":"#54a24b", "g_net":"#e45756",
          "causal_transformer":"#b279a2"}
METRICS = ("top1", "top3", "top5", "regret", "factual_mse")


def make_design_cached(state, context, drivers, foods, static_food):
    """Equivalent pruned design reusing menu-only nonlinear food columns."""
    state=np.asarray(state,dtype=float); z=model.logit(state)
    common=np.r_[1.,z,np.tanh(z),z[0]*z[1],float(context),drivers]
    food=np.concatenate([static_food[:,:48],foods*float(context),static_food[:,48:]],axis=1)
    food-=food.mean(axis=0,keepdims=True)
    return np.c_[np.broadcast_to(common,(len(foods),len(common))),food]

def make_design_cube(raw, contexts, drivers_by_patient, foods):
    """Build one cohort's candidate designs once, then reuse for all grid fits."""
    n,tmax=raw.shape[:2]; static_food=np.concatenate([
        foods,np.maximum(foods,0),foods*foods,
        foods[:,np.triu_indices(foods.shape[1],1)[0]]*
        foods[:,np.triu_indices(foods.shape[1],1)[1]],
    ],axis=1)
    static_food-=static_food.mean(axis=0,keepdims=True)
    cube=np.empty((n,tmax-1,len(foods),195),dtype=np.float32)
    for i in range(n):
        for t in range(tmax-1):
            cube[i,t]=make_design_cached(raw[i,t,-2:],contexts[i,t,0],
                                          drivers_by_patient[i],foods,static_food)
    return cube

def fit_population_cube(raw,actions,train,cube,ridge):
    times=np.arange(raw.shape[1]-1)
    x=cube[train[:,None],times[None,:],actions[train,1:]].reshape(-1,cube.shape[-1]).astype(float)
    y=model.logit(raw[train,1:,-2:]).reshape(-1,2)
    center=x.mean(axis=0); scale=np.maximum(x.std(axis=0),.05); center[0]=0.;scale[0]=1.
    xs=(x-center)/scale; penalty=np.eye(xs.shape[1])*float(ridge);penalty[0,0]=1e-6
    weights=np.linalg.solve(xs.T@xs+penalty,xs.T@y)
    residual=y-xs@weights; noise=np.maximum(residual.var(axis=0),.03)
    return {"center":center,"scale":scale,"weights":weights,"noise":noise}

def predict_cube(raw,actions,ids,cube,foods,fitted,lam):
    x=(cube[ids].astype(float)-fitted["center"])/fitted["scale"]
    pop=np.einsum("ntfd,do->ntfo",x,fitted["weights"],optimize=True)
    out=np.empty((len(ids),pop.shape[1],len(foods),2),dtype=np.float32)
    for row,patient in enumerate(ids):
        hx=[];hy=[]
        for t in range(pop.shape[1]):
            if hx:
                fx,fy=np.asarray(hx),np.asarray(hy)
                coef=np.linalg.solve(fx.T@fx+lam*np.eye(foods.shape[1]),fx.T@fy)
                correction=foods@coef
            else: correction=np.zeros((len(foods),2))
            out[row,t]=model.sigmoid((pop[row,t]+correction)/np.sqrt(1+np.pi*fitted["noise"][None,:]/8))
            action=int(actions[patient,t+1]); hx.append(foods[action].copy())
            hy.append(model.logit(raw[patient,t+1,-2:])-pop[row,t,action])
    return out


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def score_one(pred, oracle, raw, actions, ids):
    truth = oracle.mean(axis=-1)
    pred_burden = pred.mean(axis=-1)
    choice = pred_burden.argmin(axis=-1)
    chosen = np.take_along_axis(truth, choice[..., None], axis=-1)[..., 0]
    best = truth.min(axis=-1)
    oracle_best = truth.argmin(axis=-1)
    order = np.argsort(pred_burden, axis=-1)
    top1 = (chosen <= best + 1e-8)
    top3 = np.any(order[..., :3] == oracle_best[..., None], axis=-1)
    top5 = np.any(order[..., :5] == oracle_best[..., None], axis=-1)
    logged = actions[ids, 1:pred.shape[1]+1]
    factual = pred[np.arange(len(ids))[:,None], np.arange(pred.shape[1])[None,:], logged]
    observed = raw[ids, 1:pred.shape[1]+1, -2:]
    return {"top1":top1.astype(float), "top3":top3.astype(float),
            "top5":top5.astype(float), "regret":chosen-best,
            "factual_mse":np.mean((factual-observed)**2,axis=-1)}, truth, pred_burden

def cohort_means(metrics): return {m:float(np.mean(v)) for m,v in metrics.items()}

def boot_ci(values, rng, n=20000):
    a=np.asarray(values,dtype=float); ids=rng.integers(0,len(a),size=(n,len(a)))
    return [float(x) for x in np.quantile(a[ids].mean(axis=1),[.025,.975])]

def summarize(seed_metrics):
    seeds=sorted(seed_metrics)
    rng=np.random.default_rng(20261024)
    absolute={}; diffs={}
    for meth in METHODS:
        absolute[meth]={}
        for metric in METRICS:
            vals=[np.mean([seed_metrics[s][sc][meth][metric] for sc in SCENARIOS]) for s in seeds]
            absolute[meth][metric]={"mean":float(np.mean(vals)),"ci95":boot_ci(vals,rng),"per_seed":vals}
    for meth in METHODS[1:]:
        diffs[meth]={}
        for metric in METRICS:
            vals=[np.mean([seed_metrics[s][sc]["pruned_digest"][metric]-seed_metrics[s][sc][meth][metric] for sc in SCENARIOS]) for s in seeds]
            diffs[meth][metric]={"mean":float(np.mean(vals)),"ci95":boot_ci(vals,rng),"per_seed":vals}
    by_scenario={}
    for sc in SCENARIOS:
        by_scenario[sc]={}
        for meth in METHODS:
            by_scenario[sc][meth]={}
            for metric in METRICS:
                vals=[seed_metrics[s][sc][meth][metric] for s in seeds]
                by_scenario[sc][meth][metric]={"mean":float(np.mean(vals)),"ci95":boot_ci(vals,rng)}
    return absolute,diffs,by_scenario,seeds

def plot_absolute(absolute):
    fields=[("top1","Top-1 agreement",".1%"),("top3","Top-3 inclusion",".1%"),
            ("top5","Top-5 inclusion",".1%"),("regret","Top-1 expected regret",".4f"),
            ("factual_mse","Factual probability MSE",".4f")]
    fig,axes=plt.subplots(2,3,figsize=(16,9)); axes=axes.flat
    for ax,(metric,title,fmt) in zip(axes,fields):
        means=np.array([absolute[m][metric]["mean"] for m in METHODS])
        lows=np.array([absolute[m][metric]["ci95"][0] for m in METHODS]); highs=np.array([absolute[m][metric]["ci95"][1] for m in METHODS])
        bars=ax.bar(range(len(METHODS)),means,yerr=np.array([means-lows,highs-means]),capsize=3,color=[COLORS[m] for m in METHODS])
        ax.set_title(title); ax.set_xticks(range(len(METHODS))); ax.set_xticklabels([LABELS[m] for m in METHODS],rotation=20,ha="right",fontsize=8); ax.grid(axis="y",alpha=.25)
        ax.set_ylim(0, max(highs) * 1.28)
        if metric in ("top1", "top3", "top5"):
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"{v:.0%}"))
        for bar,val,upper in zip(bars,means,highs):
            ax.text(bar.get_x()+bar.get_width()/2,upper+max(highs)*.025,format(val,fmt),ha="center",va="bottom",fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("Seed-605 cohorts: Pruned GBDT and saved comparator predictions\n95% bootstrap intervals over 45 seed clusters")
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(OUT/"pruned_model_comparison.png",dpi=180); fig.savefig(OUT/"pruned_model_comparison.svg"); plt.close(fig)

def plot_scenarios(by_scenario):
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,metric,title in zip(axes,("top1","regret"),("Top-1 agreement","Top-1 expected regret")):
        x=np.arange(len(SCENARIOS)); width=.15
        for ix,meth in enumerate(METHODS):
            vals=[by_scenario[sc][meth][metric]["mean"] for sc in SCENARIOS]
            low=[by_scenario[sc][meth][metric]["ci95"][0] for sc in SCENARIOS]; high=[by_scenario[sc][meth][metric]["ci95"][1] for sc in SCENARIOS]
            vals=np.asarray(vals); err=np.array([vals-np.asarray(low),np.asarray(high)-vals])
            ax.bar(x+(ix-2)*width,vals,width,yerr=err,capsize=2,label=LABELS[meth],color=COLORS[meth])
        ax.set_title(title); ax.set_xticks(x, [s.replace("_"," ").title() for s in SCENARIOS]); ax.grid(axis="y",alpha=.25)
        if metric=="top1": ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f"{v:.0%}"))
    axes[1].legend(fontsize=8); fig.suptitle("Scenario results (95% intervals over 45 seed clusters, within scenario)"); fig.tight_layout(); fig.savefig(OUT/"pruned_by_scenario.png",dpi=180); fig.savefig(OUT/"pruned_by_scenario.svg"); plt.close(fig)

def plot_differences(diffs):
    comps=METHODS[1:]; fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric,title,mult in zip(axes,("top1","regret"),("Top-1 difference (percentage points)","Expected regret difference"),(100,1)):
        means=np.array([diffs[m][metric]["mean"]*mult for m in comps]); lo=np.array([diffs[m][metric]["ci95"][0]*mult for m in comps]); hi=np.array([diffs[m][metric]["ci95"][1]*mult for m in comps]); y=np.arange(len(comps))
        ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt="o",capsize=4,color="#264653"); ax.axvline(0,color="black",lw=1); ax.set_yticks(y,[LABELS[m] for m in comps]); ax.set_title(title); ax.grid(axis="x",alpha=.25)
        ax.set_xlabel("Positive favors Pruned GBDT" if metric=="top1" else "Negative favors Pruned GBDT")
    fig.suptitle("Pruned GBDT minus saved comparators (paired seed-cluster 95% CI)"); fig.tight_layout(); fig.savefig(OUT/"pruned_paired_differences.png",dpi=180); fig.savefig(OUT/"pruned_paired_differences.svg"); plt.close(fig)

def plot_margin(margin):
    fig,ax=plt.subplots(figsize=(9,5))
    for meth in METHODS:
        rows=margin[meth]
        x=[r["mean_margin"] for r in rows]; y=[r["agreement"] for r in rows]
        ax.plot(x,y,marker="o",label=LABELS[meth],color=COLORS[meth])
    ax.set_xlabel("Oracle top-two burden margin"); ax.set_ylabel("Top-1 agreement"); ax.set_ylim(0,1); ax.grid(alpha=.25); ax.legend(fontsize=8); ax.set_title("Agreement by oracle decision margin"); fig.tight_layout(); fig.savefig(OUT/"pruned_margin_curve.png",dpi=180); fig.savefig(OUT/"pruned_margin_curve.svg"); plt.close(fig)

def refresh_parent_figures():
    """Replace the old Selected 2D charts while retaining an archived copy."""
    archive=RESULTS/"selected2d_original_figures"
    chart_names=("primary_comparison_intervals","paired_primary_differences",
                 "secondary_shortlist_intervals","by_scenario","margin_curve")
    if not archive.exists():
        archive.mkdir()
        for name in chart_names:
            for ext in ("png","svg"):
                source=RESULTS/f"{name}.{ext}"
                if source.exists():
                    import shutil
                    shutil.copy2(source,archive/source.name)
    mapping={"primary_comparison_intervals":"pruned_model_comparison",
             "paired_primary_differences":"pruned_paired_differences",
             "secondary_shortlist_intervals":"pruned_model_comparison",
             "by_scenario":"pruned_by_scenario","margin_curve":"pruned_margin_curve"}
    import shutil
    for old,new in mapping.items():
        for ext in ("png","svg"):
            shutil.copy2(OUT/f"{new}.{ext}",RESULTS/f"{old}.{ext}")

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((DATA/"food_catalog.json").read_text()); foods,names=model.catalog_features(catalog)
    old_rows=list(csv.DictReader((RESULTS/"cohort_metrics.csv").open()))
    prior={r["cohort"]:{k:float(r[k]) for k in ("agreement","top1_regret","top3_inclusion","shortlist_inclusion","factual_mse")} for r in old_rows}
    # Fit and tune only the requested model. No oracle file is opened in this phase.
    selections={}; predictions={}
    for scenario in SCENARIOS:
        for seed in range(605101,605146):
            cohort=f"{scenario}_{seed}"; folder=DATA/cohort
            manifest=json.loads((folder/"manifest.json").read_text()); splits=manifest["splits"]
            train,val,test=(np.asarray(splits[k],dtype=int) for k in ("train","validation","test"))
            with np.load(folder/"observed.npz") as z: raw,contexts,actions=z["raw"],z["contexts"],z["actions"]
            drivers_by_patient=np.stack([np.asarray(contexts[p,0,-20:])[[0,1,7,9]] for p in range(len(raw))])
            cube=make_design_cube(raw,contexts,drivers_by_patient,foods)
            grids=[]; fits={}
            for ridge in model.POPULATION_RIDGES:
                fitted=fit_population_cube(raw,actions,train,cube,ridge); fits[ridge]=fitted
                for lam in model.ONLINE_RIDGE_LAMBDAS:
                    vp=predict_cube(raw,actions,val,cube,foods,fitted,lam)
                    mse=model.factual_mse(vp,raw,actions,val)
                    grids.append({"population_ridge":float(ridge),"patient_lambda":float(lam),"validation_probability_mse":mse})
            chosen=min(grids,key=lambda d:(d["validation_probability_mse"],list(model.POPULATION_RIDGES).index(d["population_ridge"]),list(model.ONLINE_RIDGE_LAMBDAS).index(d["patient_lambda"])))
            pred=predict_cube(raw,actions,test,cube,foods,fits[chosen["population_ridge"]],chosen["patient_lambda"])
            predictions[cohort]=pred
            selections[cohort]={"selected":chosen,"grid":grids,"test_patient_ids":test.tolist(),"observed_sha256":sha(folder/"observed.npz"),"population_feature_count":195,"personalization":"factual-prefix online ridge over 16 centered food descriptors"}
    pred_dir=OUT/"predictions"; pred_dir.mkdir(exist_ok=True)
    for cohort,pred in predictions.items():
        np.savez_compressed(pred_dir/f"{cohort}.npz",pruned_digest_online_ridge=pred,patient_ids=selections[cohort]["test_patient_ids"])
    freeze={"status":"post-selection rerun on previously oracle-scored seed-605 cohorts; not independent confirmation","dataset":str(DATA.relative_to(ROOT)),"selection":"Population ridge and online-ridge penalty selected per cohort by factual validation probability MSE only; oracle excluded from fitting and selection.","reference_predictions":str((RESULTS/"predictions").relative_to(ROOT)),"grid":{"population_ridge":list(model.POPULATION_RIDGES),"patient_lambda":list(model.ONLINE_RIDGE_LAMBDAS)},"cohorts":selections,"predictions_sha256":{p.name:sha(p) for p in sorted(pred_dir.glob("*.npz"))}}
    (OUT/"frozen_selection.json").write_text(json.dumps(freeze,indent=2)+"\n")
    # Evaluate Pruned GBDT and reuse prior cohort-level scores for comparators.
    seed_metrics={s:{sc:{} for sc in SCENARIOS} for s in range(605101,605146)}
    edges=np.array([0,.002,.005,.01,.02,.04,.08,np.inf])
    all_margin={m:{i:[0,0,0.0] for i in range(len(edges)-1)} for m in METHODS}
    cohort_rows=[]
    for scenario in SCENARIOS:
        for seed in range(605101,605146):
            cohort=f"{scenario}_{seed}"; folder=DATA/cohort; test=np.asarray(selections[cohort]["test_patient_ids"],int)
            with np.load(folder/"observed.npz") as z: raw,actions=z["raw"],z["actions"]
            # One read of this cohort's oracle file, after the GBDT prediction is frozen.
            with np.load(folder/"oracle.npz") as z: oracle=z["means"][test]
            scored,truth,pb=score_one(predictions[cohort],oracle,raw,actions,test)
            pm=cohort_means(scored); seed_metrics[seed][scenario]["pruned_digest"]={"top1":pm["top1"],"top3":pm["top3"],"top5":pm["top5"],"regret":pm["regret"],"factual_mse":pm["factual_mse"]}
            old=prior[cohort]; seed_metrics[seed][scenario].update({
              "doflow":{"top1":old["agreement"],"top3":float('nan'),"top5":old["shortlist_inclusion"],"regret":old["top1_regret"],"factual_mse":old["factual_mse"]},
              "g_transformer":{"top1":float('nan'),"top3":old["top3_inclusion"],"top5":old["shortlist_inclusion"],"regret":old["top1_regret"],"factual_mse":old["factual_mse"]},
              "g_net":{"top1":float('nan'),"top3":old["top3_inclusion"],"top5":old["shortlist_inclusion"],"regret":old["top1_regret"],"factual_mse":old["factual_mse"]},
              "causal_transformer":{"top1":float('nan'),"top3":old["top3_inclusion"],"top5":old["shortlist_inclusion"],"regret":old["top1_regret"],"factual_mse":old["factual_mse"]}})
            # Exact decision-level comparator metrics are available from saved predictions; use them
            # for same-definition scoring while the oracle is already loaded once here.
            baseline=np.load(RESULTS/"predictions"/f"{cohort}.npz")
            for meth in METHODS[1:]:
                if meth not in baseline: continue
                bmetrics,_,bpred=score_one(baseline[meth][...],oracle,raw,actions,test)
                bmean=cohort_means(bmetrics)
                seed_metrics[seed][scenario][meth]={"top1":bmean["top1"],"top3":bmean["top3"],"top5":bmean["top5"],"regret":bmean["regret"],"factual_mse":bmean["factual_mse"]}
            preds={"pruned_digest":predictions[cohort],**{m:baseline[m] for m in METHODS[1:]}}
            # Bin by the oracle's scalar top-two burden margin.
            for meth,p in preds.items():
                pchoice=p.mean(axis=-1).argmin(axis=-1); opt=truth.argmin(axis=-1); hit=(pchoice==opt)
                sorted_truth=np.sort(truth,axis=-1)
                margin=sorted_truth[...,1]-sorted_truth[...,0]
                for bi,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                    mask=(margin>=lo)&(margin<hi)
                    row=all_margin[meth][bi]
                    row[0]+=int(mask.sum()); row[1]+=int(hit[mask].sum())
                    row[2]+=float(margin[mask].sum())
            for meth in METHODS:
                mm=seed_metrics[seed][scenario][meth]
                cohort_rows.append({"cohort":cohort,"scenario":scenario,"seed":seed,"method":meth,**mm})
            baseline.close()
    # Report/bootstrap over 45 seed clusters; all three scenarios stay grouped.
    abs_sum,diffs,by_scenario,seeds=summarize(seed_metrics)
    margin_summary={}
    for meth in METHODS:
      margin_summary[meth]=[{"bin":i,"lower":float(edges[i]),"upper":float(edges[i+1]),"n":v[0],"mean_margin":v[2]/v[0] if v[0] else None,"agreement":v[1]/v[0] if v[0] else None} for i,v in all_margin[meth].items() if v[0]]
    OUT.joinpath("report.json").write_text(json.dumps({"status":freeze["status"],"cohort_count":135,"seed_clusters":seeds,"test_patients_per_cohort":30,"test_decisions":117450,"absolute_seed_cluster_summary":abs_sum,"paired_pruned_minus_comparator":diffs,"by_scenario":by_scenario,"margin_curve":margin_summary},indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=list(cohort_rows[0]));w.writeheader();w.writerows(cohort_rows)
    plot_absolute(abs_sum); plot_scenarios(by_scenario); plot_differences(diffs); plot_margin(margin_summary)
    lines=["# Pruned GBDT (online ridge) on seed-605 cohorts","",
      "This is a post-selection rerun on the 135 seed-605 cohorts (45 seed clusters across No Predictive, Weak, and Moderate), each with 30 held-out patients. These cohorts' oracle results had already been opened for the original Selected 2D comparison; this rerun is not an independent confirmation. Only Pruned GBDT was refit. Saved comparator predictions were reused, not retrained.","",
      "For each cohort, the 195-feature population ridge model was fitted on factual training transitions. Population ridge `{10, 100}` and online-ridge penalty `{1, 10, 100, 1000}` were selected jointly by factual validation probability MSE. Test predictions were frozen before oracle scoring. The original preregistered protocol and old Selected 2D artifacts remain in the parent directory.","",
      "## Results","","All intervals are 95% percentile bootstrap intervals over 45 seed clusters, preserving the three scenarios within each cluster.","",
      "| Model | Top-1 | Top-3 inclusion | Top-5 inclusion | Expected regret | Factual MSE |","|---|---:|---:|---:|---:|---:|"]
    for meth in METHODS:
      vals=abs_sum[meth]
      lines.append(f"| {LABELS[meth]} | {vals['top1']['mean']:.2%} [{vals['top1']['ci95'][0]:.2%}, {vals['top1']['ci95'][1]:.2%}] | {vals['top3']['mean']:.2%} [{vals['top3']['ci95'][0]:.2%}, {vals['top3']['ci95'][1]:.2%}] | {vals['top5']['mean']:.2%} [{vals['top5']['ci95'][0]:.2%}, {vals['top5']['ci95'][1]:.2%}] | {vals['regret']['mean']:.5f} [{vals['regret']['ci95'][0]:.5f}, {vals['regret']['ci95'][1]:.5f}] | {vals['factual_mse']['mean']:.5f} [{vals['factual_mse']['ci95'][0]:.5f}, {vals['factual_mse']['ci95'][1]:.5f}] |")
    lines += ["","## Figures","","![Metrics](pruned_model_comparison.png)","","![Scenario comparison](pruned_by_scenario.png)","","![Paired differences](pruned_paired_differences.png)","","![Margin curve](pruned_margin_curve.png)","","Per-cohort choices and grid MSE are in `frozen_selection.json`; saved Pruned GBDT predictions are in `predictions/`; all summary values are in `report.json` and `cohort_metrics.csv`.",""]
    (OUT/"README.md").write_text("\n".join(lines))
    refresh_parent_figures()
    print(f"Saved Pruned GBDT refit and updated figures in {OUT}")

if __name__=="__main__": main()
