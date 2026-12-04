#!/usr/bin/env python3
"""Compare 8-path CT utilities with 32-path CT utilities on six fixed cohorts.

Uses the same saved patient splits and factual-only selected CT fits. No oracle
outcomes are read. The 32-point Sobol designs contain the 8-point designs as
prefixes, allowing a direct numerical integration comparison.
"""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
import run_causal_transformer_multistep_comparison as ct
from digest.synthetic.causal_transformer import fit_predict, _make_pack
OUT=ct.OUT/'path_budget_validation'; OUT.mkdir(parents=True,exist_ok=True)
SCENARIOS=ct.SCENARIOS; SEEDS=(202701,202708); HIGH_PATHS=32

def main():
    rows=[]; by_cohort={}; device='cuda' if torch.cuda.is_available() else 'cpu'
    cohorts=[(sc,seed) for sc in SCENARIOS for seed in SEEDS]
    for si,(sc,seed) in enumerate(cohorts):
        key=f'{sc}_{seed}';_,manifest,raw,ctx,act,_=ct.load(key);sp=manifest['splits'];tr,va,te=(np.asarray(sp[k],int) for k in ('train','validation','test'))
        start=time.perf_counter()
        one,meta=fit_predict(raw,ctx,act,tr,va,te,ct.GRID,seed+SCENARIOS.index(sc)*100000,max_epochs=100,patience=12,batch_size=64,alpha_max=.01,ema_decay=.99,device=device)
        stats=_make_pack(raw,ctx,act,tr)[1];model=meta['model'];model.eval()
        low=np.empty((len(te),raw.shape[1]-1,12),np.float32);high=np.empty_like(low)
        ct.PATHS=8
        for pi,p in enumerate(te):
          for t in range(raw.shape[1]-1): low[pi,t]=ct.rollout(model,stats,raw,ctx,act,int(p),t,seed*1000003+int(p)*1009+t*37+17,device)
        ct.PATHS=32
        for pi,p in enumerate(te):
          for t in range(raw.shape[1]-1): high[pi,t]=ct.rollout(model,stats,raw,ctx,act,int(p),t,seed*1000003+int(p)*1009+t*37+17,device)
        d=low-high;low_choice=low.argmin(-1);high_choice=high.argmin(-1)
        regrets=np.take_along_axis(high,low_choice[...,None],-1)[...,0]-high.min(-1)
        cohort={'cohort':key,'n_decisions':int(low_choice.size),'mean_abs_utility_error':float(np.abs(d).mean()),
          'p95_abs_utility_error':float(np.quantile(np.abs(d),.95)),'max_abs_utility_error':float(np.abs(d).max()),
          'action_agreement_8_vs_32':float((low_choice==high_choice).mean()),
          'mean_32_path_regret_of_8_path_action':float(regrets.mean()),'p95_32_path_regret_of_8_path_action':float(np.quantile(regrets,.95)),
          'selected_setting':meta['selected_setting'],'selected_epoch':meta['selected_epoch'],'validation_factual_mse':meta['validation_factual_mse'],
          'runtime_seconds':time.perf_counter()-start}
        by_cohort[key]=cohort;rows.append(cohort)
        np.savez_compressed(OUT/f'{key}_8path_check.npz',patient_ids=te,utility=low,one_step_prediction=one)
        np.savez_compressed(OUT/f'{key}_32path.npz',patient_ids=te,utility=high)
        # Add validated 8-path output to the main run so it can resume without recomputing these cohorts.
        mainpath=ct.OUT/f'{key}.npz'
        np.savez_compressed(mainpath,patient_ids=te,utility=low,one_step_prediction=one)
        print('VALIDATED_PATHS',key,'action_agreement',round(cohort['action_agreement_8_vs_32'],4),'mae',round(cohort['mean_abs_utility_error'],6),flush=True)
    ct.PATHS=8
    rng=np.random.default_rng(1942026);a=np.array([r['action_agreement_8_vs_32'] for r in rows]);mae=np.array([r['mean_abs_utility_error'] for r in rows]);reg=np.array([r['mean_32_path_regret_of_8_path_action'] for r in rows])
    boots=np.array([rng.integers(len(rows),size=len(rows)) for _ in range(10000)])
    report={'protocol':{'low_budget_paths':8,'validation_paths':32,'cohorts':[r['cohort'] for r in rows],
      'selection':'Each CT fit used the factual-only grid and validation MSE selection protocol. The same fitted CT and same scrambled Sobol seed were used for both budgets.',
      'comparison':'32-point Sobol estimates contain the corresponding 8-point design as a prefix. No oracle outcomes were used.',
      'metrics':'Per-food five-step expected-burden error, action argmin agreement, and regret under 32-path estimates.'},
      'per_cohort':by_cohort,'aggregate':{'mean_abs_utility_error':float(mae.mean()),'mean_cohort_p95_abs_utility_error':float(np.mean([r['p95_abs_utility_error'] for r in rows])),
       'max_abs_utility_error':float(max(r['max_abs_utility_error'] for r in rows)),'action_agreement_8_vs_32':float(a.mean()),
       'mean_32_path_regret_of_8_path_action':float(reg.mean()),'mean_cohort_p95_32_path_regret_of_8_path_action':float(np.mean([r['p95_32_path_regret_of_8_path_action'] for r in rows]))},
      'cohort_bootstrap_95ci':{'action_agreement_8_vs_32':np.quantile(np.array([a[ix].mean() for ix in boots]),[.025,.975]).tolist(),
       'mean_abs_utility_error':np.quantile(np.array([mae[ix].mean() for ix in boots]),[.025,.975]).tolist(),
       'mean_32_path_regret_of_8_path_action':np.quantile(np.array([reg[ix].mean() for ix in boots]),[.025,.975]).tolist()}}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'cohort_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    fig,axs=plt.subplots(1,3,figsize=(14,4.5));labels=[r['cohort'].replace('_','\n') for r in rows]
    for ax,key,title in ((axs[0],'action_agreement_8_vs_32','Action agreement'),(axs[1],'mean_abs_utility_error','Mean absolute food-utility error'),(axs[2],'mean_32_path_regret_of_8_path_action','Regret of 8-path action under 32 paths')):
      ax.bar(range(len(rows)),[r[key] for r in rows],color=['#4c78a8' if 'no_predictive' in r['cohort'] else '#f58518' if 'weak' in r['cohort'] else '#54a24b' for r in rows])
      ax.set_xticks(range(len(rows)),labels,fontsize=7);ax.set_title(title);ax.grid(axis='y',alpha=.25)
      if key=='action_agreement_8_vs_32': ax.set_ylim(.9,1.01);ax.set_ylabel('Fraction decisions with same argmin')
    fig.suptitle('CT rollout path-budget validation: 8 vs 32 paths');fig.tight_layout();fig.savefig(OUT/'path_budget_validation.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'path_budget_validation.svg',bbox_inches='tight');plt.close(fig)
    print(json.dumps(report['aggregate'],indent=2))
if __name__=='__main__':main()
