#!/usr/bin/env python3
"""Create seed-303 GI/MH weighting and robustness diagnostics from frozen predictions."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'comparisons/food_recommendation_augmented'
DATA=BASE/'dataset_nutrition_fodmap_v5_1000_patients'
RUN=BASE/'results_nutrition_fodmap_v5_1000_patients_seed303_split_metrics'
OUT=BASE/'DIGEST_Figures'
METHODS=['selected2d','missing_fodmap_zero','population_only','g_transformer','g_net','causal_transformer','doflow']
LABELS={'selected2d':'DIGEST + online ridge','missing_fodmap_zero':'DIGEST (FODMAP sensitivity)',
        'population_only':'DIGEST (population only)','g_transformer':'G-Transformer','g_net':'G-Net',
        'causal_transformer':'Causal Transformer','doflow':'DoFlow'}
COLORS={'selected2d':'#2a78d6','missing_fodmap_zero':'#52514e','population_only':'#898780',
        'g_transformer':'#1bad7a','g_net':'#eda100','causal_transformer':'#e87ba4','doflow':'#eb6834'}
SCENARIOS=['no_predictive','weak','moderate']; SEEDS=list(range(303101,303116))
WEIGHTS=np.round(np.linspace(0,1,11),2) # alpha is GI; MH weight is 1-alpha
SPLITS=['severity','rarity','uncertainty']
STRATA=['Low','Middle','High']

def dump_csv(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def cluster_summary(rows, keys, value):
    grouped={}
    for r in rows:
        k=tuple(r[x] for x in keys)
        grouped.setdefault(k,{}).setdefault(int(r['seed']),[]).append(float(r[value]))
    out=[]; rng=np.random.default_rng(3032026)
    for k,by_seed in grouped.items():
        vals=np.asarray([np.mean(by_seed[s]) for s in sorted(by_seed)])
        boot=vals[rng.integers(0,len(vals),size=(10000,len(vals)))].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        out.append({**dict(zip(keys,k)),'estimate':float(vals.mean()),'ci95_low':float(lo),
                    'ci95_high':float(hi),'seed_clusters':len(vals)})
    return out

def main():
    catalog=json.loads((DATA/'food_catalog.json').read_text())
    food_names=[x['name'] for x in catalog['foods']]
    cohorts=[]; severity_pool=[]; uncertainty_pool=[]; weight_rows=[]
    # Predictions were frozen for all methods before this script opens any oracle.
    for scenario in SCENARIOS:
      for seed in SEEDS:
        cohort=f'{scenario}_{seed}'; folder=DATA/cohort
        manifest=json.loads((folder/'manifest.json').read_text())
        with np.load(folder/'observed.npz') as z:
          raw=z['raw']; actions=z['actions']
        train=np.asarray(manifest['splits']['train'],int); ids=np.asarray(manifest['splits']['test'],int)
        with np.load(RUN/'predictions_all_splits'/f'{cohort}.npz') as z:
          pred={m:np.asarray(z[f'test__{m}'],dtype=np.float32) for m in METHODS}
          if not np.array_equal(z['test_patient_ids'],ids): raise ValueError(f'{cohort}: test ID mismatch')
        # Oracle access is strictly for post-freeze scoring and target strata.
        with np.load(folder/'oracle.npz') as z: oracle=np.asarray(z['means'][ids],dtype=np.float32)
        truth=.5*(oracle[...,0]+oracle[...,1])
        best=truth.argmin(axis=-1)
        margin=np.partition(truth,1,axis=-1)[...,1]-truth.min(axis=-1)
        severity=raw[ids,:-1,-2:].mean(axis=-1)
        counts=np.bincount(actions[train,1:].reshape(-1),minlength=len(food_names))
        # Rarity is the within-cohort training exposure rank of the equal-weight oracle-best food.
        food_rank=np.empty_like(np.argsort(counts,kind='stable'))
        food_rank[np.argsort(counts,kind='stable')]=np.arange(len(counts))
        best_rarity=food_rank[best]
        # Shared uncertainty proxy: disagreement among frozen methods about candidate burden.
        pred_stack=np.stack([.5*(pred[m][...,0]+pred[m][...,1]) for m in METHODS],axis=0)
        uncertainty=np.std(pred_stack,axis=0).mean(axis=-1)
        severity_pool.extend(severity.ravel()); uncertainty_pool.extend(uncertainty.ravel())
        method_scores={}
        for m in METHODS:
          p=.5*(pred[m][...,0]+pred[m][...,1]); choice=p.argmin(axis=-1)
          chosen=np.take_along_axis(truth,choice[...,None],axis=-1)[...,0]
          method_scores[m]={'hit':(choice==best).astype(np.float32),'regret':(chosen-truth.min(axis=-1)).astype(np.float32),'choice':choice,'pred':p}
        for alpha in WEIGHTS:
          weighted_truth=alpha*oracle[...,0]+(1-alpha)*oracle[...,1]
          best_weighted=weighted_truth.argmin(axis=-1); optimum=weighted_truth.min(axis=-1)
          for m in METHODS:
            channels=pred[m]
            choice=(alpha*channels[...,0]+(1-alpha)*channels[...,1]).argmin(axis=-1)
            chosen=np.take_along_axis(weighted_truth,choice[...,None],axis=-1)[...,0]
            weight_rows.append({'cohort':cohort,'scenario':scenario,'seed':seed,
              'gi_weight':float(alpha),'mh_weight':float(1-alpha),'method':m,'model':LABELS[m],
              'top1_accuracy':float(np.mean(choice==best_weighted)),'regret':float(np.mean(chosen-optimum)),
              'decisions':int(choice.size)})
        cohorts.append({'cohort':cohort,'scenario':scenario,'seed':seed,'ids':ids,'raw':raw,'actions':actions,
                        'train':train,'truth_channels':oracle,'truth':truth,'best':best,'margin':margin,
                        'severity':severity,'counts':counts,'best_rarity':best_rarity,
                        'uncertainty':uncertainty,'scores':method_scores})

    # GI/MH objective sensitivity: alpha=1 is GI-only and alpha=0 is MH-only.
    weight_summary=[]
    for metric in ('top1_accuracy','regret'):
      for r in cluster_summary(weight_rows,['gi_weight','mh_weight','method','model'],metric):
        weight_summary.append({**r,'metric':metric})
    dump_csv(OUT/'v5_1000_patients_seed303_gi_mh_weight_by_cohort.csv',weight_rows)
    dump_csv(OUT/'v5_1000_patients_seed303_gi_mh_weight_summary.csv',weight_summary)
    fig,axs=plt.subplots(1,2,figsize=(13,5.5))
    for ax,metric,title in ((axs[0],'top1_accuracy','Top-1 accuracy'),(axs[1],'regret','Top-1 regret')):
      for m in METHODS:
        sub=[r for r in weight_summary if r['method']==m and r['metric']==metric]
        sub=sorted(sub,key=lambda r:r['gi_weight']); x=np.array([r['gi_weight'] for r in sub]); y=np.array([r['estimate'] for r in sub]); lo=np.array([r['ci95_low'] for r in sub]); hi=np.array([r['ci95_high'] for r in sub])
        ax.plot(x,y,marker='o',ms=3,lw=1.8,color=COLORS[m],label=LABELS[m]); ax.fill_between(x,lo,hi,color=COLORS[m],alpha=.08,lw=0)
      ax.set_title(title); ax.set_xlabel('GI weight (MH weight = 1 − GI weight)'); ax.grid(alpha=.22)
      ax.set_xlim(0,1)
    axs[0].set_ylabel('Accuracy'); axs[0].set_ylim(0,1); axs[1].set_ylabel('Mean weighted oracle regret')
    axs[1].legend(frameon=False,fontsize=8); fig.suptitle('GI/MH preference-weight sensitivity · v5 · 1,000 patients · seed 303')
    fig.text(.5,.01,'Each weight defines both the model ranking score and oracle target. Intervals resample 15 seed clusters.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.95)); name='v5_1000_patients_seed303_gi_mh_weight_comparison'
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight'); fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)

    sev_cut=np.quantile(np.asarray(severity_pool),[1/3,2/3]); unc_cut=np.quantile(np.asarray(uncertainty_pool),[1/3,2/3])
    strata_rows=[]; food_rows=[]
    for c in cohorts:
      severity=np.where(c['severity']<=sev_cut[0],0,np.where(c['severity']<=sev_cut[1],1,2))
      rarity=np.where(c['best_rarity']<len(food_names)//3,0,np.where(c['best_rarity']<2*len(food_names)//3,1,2))
      uncert=np.where(c['uncertainty']<=unc_cut[0],0,np.where(c['uncertainty']<=unc_cut[1],1,2))
      strata={'severity':severity,'rarity':rarity,'uncertainty':uncert}
      for sname,arr in strata.items():
        for si,label in enumerate(STRATA):
          mask=arr==si
          if not np.any(mask): continue
          for m in METHODS:
            score=c['scores'][m]
            strata_rows.append({'cohort':c['cohort'],'scenario':c['scenario'],'seed':c['seed'],
              'stratifier':sname,'stratum':label,'method':m,'model':LABELS[m],
              'top1_accuracy':float(score['hit'][mask].mean()),'regret':float(score['regret'][mask].mean()),
              'decisions':int(mask.sum())})
      # Food-by-current-severity choices: DIGEST + online ridge vs Causal Transformer.
      for si,label in enumerate(STRATA):
        mask=severity==si
        if not mask.any(): continue
        for m in ('selected2d','causal_transformer'):
          choice=c['scores'][m]['choice']; pred=c['scores'][m]['pred']
          for food_id,name in enumerate(food_names):
            sel=(choice==food_id)&mask
            food_rows.append({'cohort':c['cohort'],'scenario':c['scenario'],'seed':c['seed'],
              'severity_stratum':label,'food_id':food_id,'food_name':name,'method':m,'model':LABELS[m],
              'selection_rate':float(sel.sum()/mask.sum()),'selected_count':int(sel.sum()),
              'decisions':int(mask.sum()),'oracle_mean_burden':float(c['truth'][...,food_id][mask].mean()),
              'predicted_mean_burden':float(pred[...,food_id][mask].mean())})
    strat_summary=[]
    for metric in ('top1_accuracy','regret'):
      for r in cluster_summary(strata_rows,['stratifier','stratum','method','model'],metric): strat_summary.append({**r,'metric':metric})
    dump_csv(OUT/'v5_1000_patients_seed303_robustness_strata_by_cohort.csv',strata_rows)
    dump_csv(OUT/'v5_1000_patients_seed303_robustness_strata_summary.csv',strat_summary)
    fig,axs=plt.subplots(3,2,figsize=(14,13),sharex='col')
    order=['selected2d','missing_fodmap_zero','population_only','g_transformer','g_net','causal_transformer','doflow']; x=np.arange(3)
    for ri,sname in enumerate(SPLITS):
      for ci,metric in enumerate(('top1_accuracy','regret')):
        ax=axs[ri,ci]
        for m in order:
          vals=[next(z for z in strat_summary if z['stratifier']==sname and z['stratum']==label and z['method']==m and z['metric']==metric) for label in STRATA]
          yv=np.array([z['estimate'] for z in vals]); lo=np.array([z['ci95_low'] for z in vals]); hi=np.array([z['ci95_high'] for z in vals])
          ax.errorbar(x,yv,yerr=[yv-lo,hi-yv],marker='o',ms=3,lw=1.5,capsize=2,color=COLORS[m],label=LABELS[m])
        ax.set_xticks(x,STRATA); ax.grid(alpha=.22); ax.set_title(f'{sname.title()} · {"Top-1 accuracy" if metric=="top1_accuracy" else "Top-1 regret"}')
        ax.set_ylabel('Accuracy' if metric=='top1_accuracy' else 'Mean regret')
        if ci==0 and ri==0: ax.legend(frameon=False,fontsize=7)
    fig.suptitle('Robustness by severity, optimal-food rarity, and model disagreement · seed 303',y=.995)
    fig.text(.5,.008,'Severity = current mean GI/MH state; rarity = training exposure rank of equal-weight oracle-best food. Uncertainty = cross-method prediction disagreement across foods (proxy, not calibrated). Tercile cutoffs; intervals resample 15 seed clusters.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.975),h_pad=1.3,w_pad=1.5); name='v5_1000_patients_seed303_robustness_strata'
    fig.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight'); fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)

    # Macro-average food selection rates by severity and compare DIGEST with CT.
    food_summary=[]
    for label in STRATA:
      for food_id,food_name in enumerate(food_names):
        rec={'severity_stratum':label,'food_id':food_id,'food_name':food_name}
        for m in ('selected2d','causal_transformer'):
          vals=[r['selection_rate'] for r in food_rows if r['severity_stratum']==label and r['food_id']==food_id and r['method']==m]
          pred=[r['predicted_mean_burden'] for r in food_rows if r['severity_stratum']==label and r['food_id']==food_id and r['method']==m]
          oracle_vals=[r['oracle_mean_burden'] for r in food_rows if r['severity_stratum']==label and r['food_id']==food_id and r['method']==m]
          rec[LABELS[m]+'_selection_rate']=float(np.mean(vals)); rec[LABELS[m]+'_predicted_mean_burden']=float(np.mean(pred)); rec['oracle_mean_burden']=float(np.mean(oracle_vals))
        rec['selection_rate_difference_DIGEST_minus_CT']=rec[LABELS['selected2d']+'_selection_rate']-rec[LABELS['causal_transformer']+'_selection_rate']
        food_summary.append(rec)
    dump_csv(OUT/'v5_1000_patients_seed303_food_by_severity_cohort.csv',food_rows)
    dump_csv(OUT/'v5_1000_patients_seed303_food_by_severity_summary.csv',food_summary)
    matrix=np.asarray([[next(r['selection_rate_difference_DIGEST_minus_CT'] for r in food_summary if r['severity_stratum']==label and r['food_id']==fid)*100 for label in STRATA] for fid in range(len(food_names))])
    vmax=max(float(np.max(np.abs(matrix))),1.0)
    fig,ax=plt.subplots(figsize=(12,12)); im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax)
    ax.set_xticks(range(3),STRATA); ax.set_yticks(range(len(food_names)),food_names,fontsize=7)
    ax.set_xlabel('Current baseline severity stratum'); ax.set_title('Food recommendation share: DIGEST minus Causal Transformer (percentage points)')
    cb=fig.colorbar(im,ax=ax,pad=.02); cb.set_label('Selection-rate difference (pp)')
    fig.suptitle('Food-by-severity comparison · v5 · 1,000 patients · seed 303',y=.995)
    fig.text(.5,.005,'Blue: DIGEST recommends the food more often; red: Causal Transformer recommends it more often. Severity strata use pooled test-decision terciles.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.02,1,.98)); name='v5_1000_patients_seed303_food_by_severity_digest_vs_causal_transformer'
    fig.savefig(OUT/(name+'.png'),dpi=220,bbox_inches='tight'); fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)

    (OUT/'README.md').open('a').write('\nSeed-303 diagnostics: `v5_1000_patients_seed303_gi_mh_weight_comparison` sweeps the GI preference weight from 0 to 1 (MH weight = 1 − GI weight). Robustness strata use current equal-mean GI/MH severity, training frequency rank of the equal-weight oracle-best food, and cross-method prediction disagreement across candidate foods as an uncertainty proxy; this proxy is not calibrated predictive uncertainty. The food-by-severity figure compares DIGEST and Causal Transformer recommendation shares for each menu item. Companion summary and by-cohort CSVs use matching prefixes.\n')
    print('WROTE GI/MH weighting, robustness strata, and food-by-severity figures to',OUT)

if __name__=='__main__': main()
