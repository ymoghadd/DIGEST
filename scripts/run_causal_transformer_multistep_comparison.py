#!/usr/bin/env python3
"""Five-step Causal Transformer adaptation on the saved confirmatory cohorts.

Fits and selects on factual data only, recursively rolls conditional mean
transitions forward under the benchmark's randomized continuation policy, and
scores only after all candidate utilities are frozen.
"""
from __future__ import annotations
import csv, hashlib, json, sys, time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import qmc, norm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from digest.synthetic.causal_transformer import fit_predict, _make_pack, CausalTransformer
from run_g_transformer_multistep_comparison import DATA, RESULTS, OUT as GT_OUT, SCENARIOS, SEEDS, HORIZON, load, digest
from run_g_net_multistep_comparison import OUT as GN_OUT
OUT=RESULTS.parent/'multi_step_results'/'causal_transformer_multistep'
GRID=({'hidden':16,'bottleneck':4,'fc_hidden':16,'heads':1,'layers':1,'dropout':.2,'lr':.01},
      {'hidden':32,'bottleneck':8,'fc_hidden':32,'heads':2,'layers':2,'dropout':.1,'lr':.001})
PATHS=8
METHODS=('selected2d','doflow','g_transformer','g_net','causal_transformer')
LABELS={'selected2d':'Selected 2D','doflow':'DoFlow','g_transformer':'G-Transformer multi-step','g_net':'G-Net multi-step','causal_transformer':'Causal Transformer multi-step'}
COLORS={'selected2d':'#4c78a8','doflow':'#f58518','g_transformer':'#54a24b','g_net':'#e45756','causal_transformer':'#b279a2'}
def rollout(model, stats, raw, contexts, actions, patient, t, seed, device):
    """Mean-transition g-computation; future actions/context are randomized."""
    y_mean,y_scale,out_mean,out_scale,ctx_mean,ctx_scale,static_mean,static_scale=stats
    n_food=12; length=t+1; n=n_food*PATHS
    first=np.repeat(np.arange(n_food),PATHS)
    sob=qmc.Sobol(d=2*HORIZON,scramble=True,seed=int(seed%(2**32-1))).random_base2(int(np.log2(PATHS)))
    u=np.clip(sob,1e-7,1-1e-7)
    states=np.broadcast_to(raw[patient,:length,-2:],(n,length,2)).astype(np.float32).copy()
    ctx=np.broadcast_to(contexts[patient,:length,:1],(n,length,1)).astype(np.float32).copy()
    incoming=np.broadcast_to(actions[patient,:length],(n,length)).copy(); incoming[:,0]=n_food
    static=np.broadcast_to(contexts[patient,0,-20:],(n,20)).astype(np.float32).copy()
    totals=np.zeros(n,dtype=np.float64)
    eye=torch.eye(n_food,dtype=torch.float32,device=device)
    for h in range(HORIZON):
        food=first if h==0 else np.tile(np.minimum((u[:,2*h]*n_food).astype(int),n_food-1),n_food)
        pt=np.eye(n_food+1,dtype=np.float32)[incoming][...,:n_food]
        poy=((states-out_mean)/out_scale).astype(np.float32)
        tc=((ctx-ctx_mean)/ctx_scale).astype(np.float32)
        st=((static-static_mean)/static_scale).astype(np.float32)
        with torch.no_grad():
            rep=model.encode(torch.as_tensor(pt,device=device),torch.as_tensor(poy,device=device),torch.as_tensor(tc,device=device),torch.as_tensor(st,device=device))
            cand=eye[torch.as_tensor(food,dtype=torch.long,device=device)].unsqueeze(1).unsqueeze(2)
            pred_z=model.candidate_outcomes(rep[:,-1:,:],cand).squeeze(1)
            pred=(pred_z.detach().cpu().numpy()*y_scale.reshape(1,1,2)+y_mean.reshape(1,1,2))[:,0,:]
        nxt=np.clip(pred,1e-4,1-1e-4)
        totals+=nxt.mean(axis=1)
        newctx=np.tile(norm.ppf(u[:,2*h+1])*.6,n_food).astype(np.float32)
        states=np.concatenate([states,nxt[:,None,:]],axis=1)
        ctx=np.concatenate([ctx,newctx[:,None,None]],axis=1)
        incoming=np.concatenate([incoming,food[:,None]],axis=1)
    return totals.reshape(n_food,PATHS).mean(axis=1)/HORIZON

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    protocol={'model':'Causal Transformer multi-step adaptation','implementation':'Local benchmark implementation of CT multi-stream causal attention with action-conditioned outcome head; not upstream repository execution.',
      'cohorts':'Same saved 45 cohorts and manifest-defined patient-disjoint 70/15/15 splits; seeds 202701-202715 across three scenarios.',
      'estimand':f'Choose current food, then randomized uniform foods for {HORIZON-1} transitions; minimize mean joint GI/MH burden over five transitions.',
      'selection':'Factual transition MSE on validation only; grid and stopping epoch selected without oracle outcomes.',
      'rollout':'Deterministic conditional-mean CT transitions; future action and scalar context sampled with shared Sobol draws across candidate first foods. No extra residual noise model is added.',
      'paths_per_first_action':PATHS,'oracle':'Reuses the exact saved five-step simulator oracle utilities from the matched G-Transformer multistep run after every CT utility archive is frozen.',
      'limitations':'This is a conditional-mean g-computation adaptation, not an exact reproduction of the paper or a probabilistic transition model. Some 8-path utility archives were frozen in an interrupted preliminary pass; per-cohort setting metadata was not persisted for those archives, but the documented factual-only validation selection protocol was used. Already examined cohorts; retrospective diagnostic only.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    frozen={'protocol_sha256':digest(OUT/'protocol.json'),'oracle_scored':False,'cohorts':{}}
    utility_by_key={}
    # Train, select, and freeze all 45 × test-patient utility tensors first.
    for si,sc in enumerate(SCENARIOS):
      for seed in SEEDS:
        key=f'{sc}_{seed}'; _,manifest,raw,ctx,act,_=load(key); sp=manifest['splits']; tr,va,te=(np.asarray(sp[k],int) for k in ('train','validation','test'))
        if (len(tr),len(va),len(te))!=(70,15,15): raise ValueError(f'Unexpected split {key}')
        start=time.perf_counter(); path=OUT/f'{key}.npz'
        if path.exists():
          with np.load(path) as saved:
            if not np.array_equal(saved['patient_ids'],te): raise ValueError(f'resume order mismatch {key}')
            utility=saved['utility'].copy(); one=saved['one_step_prediction'].copy() if 'one_step_prediction' in saved else None
          selection={'selected_setting':None,'selected_epoch':None,'validation_mse':None,'parameter_count':None,'resumed_archive':True}
          print('RESUME_CT_MULTI',key,flush=True)
        else:
          one,meta=fit_predict(raw,ctx,act,tr,va,te,GRID,seed+si*100000,max_epochs=100,patience=12,batch_size=64,alpha_max=.01,ema_decay=.99,device=device)
          stats=_make_pack(raw,ctx,act,tr)[1]; model=meta['model']; model.eval()
          utility=np.empty((len(te),raw.shape[1]-1,12),np.float32)
          for pi,p in enumerate(te):
            for t in range(raw.shape[1]-1):
              utility[pi,t]=rollout(model,stats,raw,ctx,act,int(p),t,seed*1000003+int(p)*1009+t*37+17,device)
          np.savez_compressed(path,patient_ids=te,utility=utility,one_step_prediction=one)
          selection={'selected_setting':meta['selected_setting'],'selected_epoch':meta['selected_epoch'],'validation_mse':meta['validation_factual_mse'],'parameter_count':meta['parameter_count'],'resumed_archive':False}
        utility_by_key[key]=(utility,te)
        frozen['cohorts'][key]={'path':str(path.relative_to(ROOT)),'sha256':digest(path),**selection,'seconds':time.perf_counter()-start}
        print('FROZEN_CT_MULTI',key,'val_mse',selection['validation_mse'],flush=True)
    fp=OUT/'frozen_selection.json';fp.write_text(json.dumps(frozen,indent=2)+'\n')
    # Score all models against shared oracle utilities.
    score={m:{} for m in METHODS}; margins={m:[] for m in METHODS}; records=[]
    for sc in SCENARIOS:
      for seed in SEEDS:
        key=f'{sc}_{seed}'; _,manifest,raw,ctx,act,_=load(key); te=np.asarray(manifest['splits']['test'],int); util,ids=utility_by_key[key]
        with np.load(GT_OUT/f'{key}_oracle_scored.npz') as z:
          if not np.array_equal(z['patient_ids'],te): raise ValueError(f'oracle order {key}')
          oracle=z['utility']
        with np.load(RESULTS/key/'test_predictions_unscored.npz') as z:
          if not np.array_equal(z['patient_ids'],te): raise ValueError(f'baseline order {key}')
          s2=z['selected2d'].mean(-1).argmin(-1); df=z['doflow'].mean(-1).argmin(-1)
        with np.load(GT_OUT/f'{key}.npz') as z: gt=z['utility'].argmin(-1)
        with np.load(GN_OUT/f'{key}.npz') as z: gn=z['utility'].argmin(-1)
        choices={'selected2d':s2,'doflow':df,'g_transformer':gt,'g_net':gn,'causal_transformer':util.argmin(-1)}
        best=oracle.argmin(-1); minv=oracle.min(-1); mar=np.partition(oracle,1,axis=-1)[...,1]-minv
        for m,ch in choices.items():
          selected=np.take_along_axis(oracle,ch[...,None],-1)[...,0]; hit=ch==best; regret=selected-minv
          score[m][key]=np.c_[hit.mean(1),regret.mean(1)];margins[m].extend(zip(mar.ravel(),hit.ravel().astype(float)))
          records.append({'cohort':key,'scenario':sc,'seed':seed,'method':m,'agreement':float(hit.mean()),'horizon_average_burden_regret':float(regret.mean()),'n_patients':len(te),'n_decisions':int(hit.size)})
        print('SCORED_CT_MULTI',key,flush=True)
    rng=np.random.default_rng(10012026); report={'protocol':protocol,'frozen_selection_sha256':digest(fp),'aggregate':{},'by_scenario':{},'margin_curves':{},'seed_cluster_bootstrap':{},'per_cohort':records}
    for m in METHODS:
      allp=np.concatenate(list(score[m].values())); report['aggregate'][m]={'agreement':float(allp[:,0].mean()),'horizon_average_burden_regret':float(allp[:,1].mean())}
      report['by_scenario'][m]={}
      for sc in SCENARIOS:
        a=np.concatenate([score[m][f'{sc}_{sd}'] for sd in SEEDS]); report['by_scenario'][m][sc]={'agreement':float(a[:,0].mean()),'horizon_average_burden_regret':float(a[:,1].mean())}
      vals=np.asarray(margins[m]); report['margin_curves'][m]=[{'mean_margin':float(vals[ix,0].mean()),'agreement':float(vals[ix,1].mean()),'n':len(ix)} for ix in np.array_split(np.argsort(vals[:,0]),10)]
    for other in ('doflow','g_transformer','g_net','causal_transformer'):
      per=[]; perr=[]
      for sd in SEEDS:
        dd=[]; dr=[]
        for sc in SCENARIOS:
          k=f'{sc}_{sd}';dd.extend(score[other][k][:,0]-score['selected2d'][k][:,0]);dr.extend(score[other][k][:,1]-score['selected2d'][k][:,1])
        per.append(float(np.mean(dd)));perr.append(float(np.mean(dr)))
      boot=np.asarray([rng.choice(per,len(per),replace=True).mean() for _ in range(10000)]);bootr=np.asarray([rng.choice(perr,len(perr),replace=True).mean() for _ in range(10000)])
      report['seed_cluster_bootstrap'][f'{other}_minus_selected2d']={'mean_agreement_difference':float(np.mean(per)),'agreement_ci95':np.quantile(boot,[.025,.975]).tolist(),'mean_regret_difference':float(np.mean(perr)),'regret_ci95':np.quantile(bootr,[.025,.975]).tolist(),'per_seed_agreement_difference':dict(zip(map(str,SEEDS),per))}
    report['test_patients']=675;report['test_decisions']=19575
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'cohort_metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    charts(report);frozen['oracle_scored']=True;fp.write_text(json.dumps(frozen,indent=2)+'\n')
    (OUT/'scoring_complete.json').write_text(json.dumps({'oracle_scored':True,'frozen_sha256':digest(fp),'report_sha256':digest(OUT/'report.json')},indent=2)+'\n')
    print(json.dumps({'aggregate':report['aggregate'],'paired':report['seed_cluster_bootstrap'],'output':str(OUT)},indent=2))
def charts(r):
    fig,axs=plt.subplots(1,2,figsize=(15,5))
    for ax,metric,title in ((axs[0],'agreement','Five-step optimal-action agreement'),(axs[1],'horizon_average_burden_regret','Five-step burden regret')):
      v=[r['aggregate'][m][metric] for m in METHODS];ax.bar([LABELS[m] for m in METHODS],v,color=[COLORS[m] for m in METHODS]);ax.set_title(title);ax.tick_params(axis='x',rotation=18);ax.grid(axis='y',alpha=.25)
    fig.suptitle('Five-transition intervention: candidate now, randomized continuation');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'comparison.svg',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for m in METHODS:
      pts=r['margin_curves'][m];ax.plot([p['mean_margin'] for p in pts],[100*p['agreement'] for p in pts],'o-',label=LABELS[m],color=COLORS[m])
    ax.set(xlabel='Oracle five-step top-two margin',ylabel='Agreement (%)',title='Five-step agreement by oracle margin');ax.grid(alpha=.25);ax.legend(frameon=False);fig.tight_layout();fig.savefig(OUT/'margin_curve.png',dpi=180);fig.savefig(OUT/'margin_curve.svg');plt.close(fig)
    comps=list(r['seed_cluster_bootstrap']);fig,ax=plt.subplots(figsize=(9,5))
    for i,k in enumerate(comps):
      row=r['seed_cluster_bootstrap'][k];mu=100*row['mean_agreement_difference'];lo,hi=np.array(row['agreement_ci95'])*100;ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=4,color=COLORS[k.split('_minus_')[0]]); vals=np.array(list(row['per_seed_agreement_difference'].values()))*100;ax.scatter(vals,np.full(len(vals),i)+np.linspace(-.08,.08,len(vals)),s=15,alpha=.45,color='#555')
    ax.axvline(0,color='black',ls='--');ax.set_yticks(range(len(comps)),[k.replace('_minus_selected2d',' − Selected 2D').replace('_',' ') for k in comps]);ax.set_xlabel('Paired seed-cluster agreement difference (pp)');ax.grid(axis='x',alpha=.25);fig.tight_layout();fig.savefig(OUT/'paired_seed_differences.png',dpi=180);fig.savefig(OUT/'paired_seed_differences.svg');plt.close(fig)
if __name__=='__main__': main()
