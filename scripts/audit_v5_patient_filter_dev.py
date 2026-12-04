#!/usr/bin/env python3
"""Factual-fit validation and examined-cohort ablation for the v5 patient filter."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from run_nutrition_fodmap_v5_comparison import (SCENARIOS, fit_s2d, load_cohort,
    shared_contexts, digest)
from digest.synthetic import selected2d_nutrition_fodmap_v5 as s2d
DATA=ROOT/'comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5'
OUT=ROOT/'comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_confirmatory_seed605/development_filter_ablation'
SEEDS=tuple(range(303101,303116))

def main():
    OUT.mkdir(parents=True,exist_ok=True); pred_dir=OUT/'predictions'; pred_dir.mkdir(exist_ok=True)
    catalog=json.loads((DATA/'food_catalog.json').read_text()); foods,_=s2d.catalog_features(catalog)
    frozen={}; val_rows=[]
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key=f'{scenario}_{seed}'; folder,manifest,raw,contexts,actions=load_cohort(key)
            contexts=shared_contexts(contexts); split=manifest['splits']
            train,val,test=(np.asarray(split[x],int) for x in ('train','validation','test'))
            model,setting,grid=fit_s2d(raw,contexts,actions,train,val,foods)
            full=s2d.predict(raw,contexts,actions,test,foods,model,setting['patient_prior_variance'],method='ekf')
            pop=s2d.predict_population_only(raw,contexts,actions,test,foods,model)
            full_val=s2d.predict(raw,contexts,actions,val,foods,model,setting['patient_prior_variance'],method='ekf')
            pop_val=s2d.predict_population_only(raw,contexts,actions,val,foods,model)
            full_mse=s2d.factual_mse(full_val,raw,actions,val); pop_mse=s2d.factual_mse(pop_val,raw,actions,val)
            p=pred_dir/f'{key}.npz'; np.savez_compressed(p,test_ids=test,personalized=full,population_only=pop)
            frozen[key]={'prediction':str(p.relative_to(ROOT)),'prediction_sha256':digest(p),
                'observed_sha256':manifest['observed_sha256'],'test_ids':test.tolist(),
                'selected':setting,'grid':grid,'validation_mse_personalized':full_mse,
                'validation_mse_population_only':pop_mse,'validation_mse_delta_pop_minus_personalized':pop_mse-full_mse}
            val_rows.append({'cohort':key,'scenario':scenario,'seed':seed,'personalized_mse':full_mse,
                             'population_only_mse':pop_mse,'improvement':pop_mse-full_mse})
            print('FROZEN',key,'val_mse',full_mse,pop_mse,flush=True)
    (OUT/'frozen_predictions.json').write_text(json.dumps(frozen,indent=2)+'\n')
    results=[]
    for key,entry in frozen.items():
        folder,manifest,raw,contexts,actions=load_cohort(key); ids=np.asarray(entry['test_ids'],int)
        p=ROOT/entry['prediction']; assert digest(p)==entry['prediction_sha256']
        with np.load(p) as z: pred={m:z[m] for m in ('personalized','population_only')}
        # Development oracle, read once per cohort after the prediction set is frozen.
        with np.load(folder/'oracle.npz') as z: oracle=z['means'][ids].copy()
        truth=oracle.mean(axis=-1); optimum=truth.min(axis=-1); seed=int(entry['selected'].get('seed',key.rsplit('_',1)[-1]))
        for name,arr in pred.items():
            scores=arr.mean(axis=-1); choice=scores.argmin(axis=-1)
            chosen=np.take_along_axis(truth,choice[...,None],axis=-1)[...,0]
            hit=chosen<=optimum+1e-8; regret=chosen-optimum
            results.append({'cohort':key,'scenario':key.rsplit('_',1)[0],'seed':seed,'model':name,
                'agreement':float(hit.mean()),'regret':float(regret.mean()),'n_test_patients':len(ids)})
    # Pair scenario cohorts within each development seed, then bootstrap seed clusters.
    rng=np.random.default_rng(605100); by_seed={}
    for seed in SEEDS:
        for metric in ('agreement','regret'):
            full=np.mean([r[metric] for r in results if r['seed']==seed and r['model']=='personalized'])
            pop=np.mean([r[metric] for r in results if r['seed']==seed and r['model']=='population_only'])
            by_seed.setdefault(str(seed),{})[metric]=float(full-pop)
    report={'status':'examined development cohorts; not confirmatory',
        'data':str(DATA.relative_to(ROOT)),'cohorts':len(frozen),'seeds':list(SEEDS),
        'validation_mse':{'personalized_mean':float(np.mean([r['personalized_mse'] for r in val_rows])),
            'population_only_mean':float(np.mean([r['population_only_mse'] for r in val_rows])),
            'personalized_better_cohorts':int(sum(r['improvement']>0 for r in val_rows)),
            'cohorts':len(val_rows),'rows':val_rows},'test_metrics':results,
        'paired_seed_differences_personalized_minus_population_only':by_seed}
    for metric in ('agreement','regret'):
        vals=np.array([by_seed[str(s)][metric] for s in SEEDS]); boot=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(20000)])
        report.setdefault('paired_summary',{})[metric]={'estimate':float(vals.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    # Compact diagnostic chart.
    fig,axs=plt.subplots(1,2,figsize=(10,4.5))
    labels=['Personalized','Population only']
    for ax,metric,title in zip(axs,('agreement','regret'),('Top-1 agreement','Top-1 expected regret')):
        values=[np.mean([r[metric] for r in results if r['model']==m]) for m in ('personalized','population_only')]
        ax.bar(labels,values,color=['#4c78a8','#72b7b2']); ax.set_title(title); ax.grid(axis='y',alpha=.25)
        for i,v in enumerate(values): ax.text(i,v,f'{v:.3f}',ha='center',va='bottom')
    fig.tight_layout(); fig.savefig(OUT/'filter_ablation_development.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    (OUT/'README.md').write_text('# v5 development patient-filter ablation\n\nExamined seeds 303101–303115, three scenarios, existing 15-patient test split. Hyperparameters selected on factual validation MSE only. This is a development diagnostic, not independent confirmation. Population-only uses the same selected population fit and factual memory updates, with patient EKF updates disabled. See `report.json` for validation MSE, per-cohort oracle diagnostics, and paired seed-cluster differences.\n\n![Development filter ablation](filter_ablation_development.png)\n')
    print(json.dumps(report['validation_mse']|{'paired_summary':report['paired_summary']},indent=2))
if __name__=='__main__': main()
