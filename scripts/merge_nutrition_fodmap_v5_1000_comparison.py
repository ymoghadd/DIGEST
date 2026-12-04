#!/usr/bin/env python3
"""Add the ablation-trimmed model to the expanded v5 cross-model report."""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_nutrition_fodmap_v5_1000_comparison as cmp
BASE=ROOT/'comparisons/food_recommendation_augmented'
DATA=BASE/'dataset_nutrition_fodmap_v5_1000_patients'
OUT=BASE/'results_nutrition_fodmap_v5_1000_patients/all_models'
TRIM=BASE/'results_nutrition_fodmap_v5_1000_patients/pruned_online_ridge_ablation_trimmed'
LABELS={"selected2d":"Pruned GBDT + online ridge (195 features)",
 "ablation_trimmed":"Pruned GBDT + online ridge (147 ablation-trimmed features)",
 "population_only":"Pruned GBDT population only","doflow":"DoFlow","g_transformer":"G-Transformer",
 "g_net":"G-Net","causal_transformer":"Causal Transformer","missing_fodmap_zero":"FODMAP zero-imputation sensitivity"}
METHODS=("selected2d","ablation_trimmed","population_only","doflow","g_transformer","g_net","causal_transformer","missing_fodmap_zero")

def write_csv(path,rows):
 with Path(path).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 report=json.loads((OUT/'report.json').read_text())
 raw_records=list(report['per_cohort']); trim_records=[]; per_seed=[]
 for sc in cmp.SCENARIOS:
  for seed in cmp.SEEDS:
   key=f'{sc}_{seed}'; folder=DATA/key
   with np.load(folder/'observed.npz') as z: raw,actions=z['raw'],z['actions']
   ids=np.asarray(json.loads((folder/'manifest.json').read_text())['splits']['test'],int)
   with np.load(folder/'oracle.npz') as z: oracle=z['means'][ids].copy()
   with np.load(TRIM/'predictions'/f'{key}.npz') as z:
    assert np.array_equal(z['patient_ids'],ids)
    pred=z['predictions']
   result=cmp.score_one(pred,oracle,raw,actions,ids)
   row={'cohort':key,'scenario':sc,'seed':seed,'method':'ablation_trimmed',
    **{name:float(v.mean()) for name,v in result.items()},'test_patients':len(ids),'test_decisions':int(result['agreement'].size)}
   trim_records.append(row)
 raw_records.extend(trim_records)
 metric_map={'top1_accuracy':'agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'shortlist_inclusion',
             'top1_regret':'top1_regret','top3_regret':'top3_regret','factual_mse':'factual_mse'}
 rng=np.random.default_rng(100013)
 def ci(v):
  v=np.asarray(v,float);b=v[rng.integers(0,len(v),size=(12000,len(v)))].mean(1);return np.quantile(b,[.025,.975])
 # Equal-weight seed clusters, averaging the three scenarios within seed.
 summary=[]; scenario_rows=[]
 for method in METHODS:
  mrows=[r for r in raw_records if r['method']==method]
  cluster={seed:np.mean([[r[k] for k in metric_map.values()] for r in mrows if r['seed']==seed],axis=0) for seed in cmp.SEEDS}
  item={'method':method,'model':LABELS[method]}
  for j,(dest,src) in enumerate(metric_map.items()):
   vals=[cluster[s][j] for s in cmp.SEEDS]; bounds=ci(vals)
   item[dest]=float(np.mean(vals));item[dest+'_ci95_low']=float(bounds[0]);item[dest+'_ci95_high']=float(bounds[1])
  summary.append(item)
  for sc in cmp.SCENARIOS:
   sr=[r for r in mrows if r['scenario']==sc]
   rec={'method':method,'model':LABELS[method],'scenario':sc}
   for dest,src in metric_map.items(): rec[dest]=float(np.mean([np.mean([r[src] for r in sr if r['seed']==seed]) for seed in cmp.SEEDS]))
   scenario_rows.append(rec)
 write_csv(OUT/'summary_metrics_all_models.csv',summary)
 write_csv(OUT/'scenario_metrics_all_models.csv',scenario_rows)
 write_csv(OUT/'cohort_metrics_all_models.csv',raw_records)
 # Performance charts: rankings and both regret endpoints.
 colors=['#4c78a8','#b279a2','#72b7b2','#f58518','#54a24b','#e45756','#9d755d','#79706e']
 fig,axs=plt.subplots(1,3,figsize=(18,5.5))
 for ax,metric,title in zip(axs,('top1_accuracy','top3_accuracy','top5_accuracy'),('Top-1 accuracy','Top-3 accuracy','Top-5 accuracy')):
  vals=[r[metric] for r in summary];los=[r[metric+'_ci95_low'] for r in summary];his=[r[metric+'_ci95_high'] for r in summary];x=np.arange(len(METHODS))
  ax.bar(x,vals,color=colors);ax.errorbar(x,vals,yerr=[np.asarray(vals)-los,np.asarray(his)-vals],fmt='none',ecolor='black',capsize=3)
  ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=55,ha='right',fontsize=8);ax.set_title(title);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.25)
 fig.tight_layout();fig.savefig(OUT/'all_models_topk_accuracy.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'all_models_topk_accuracy.svg',bbox_inches='tight');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(14,5.2))
 for ax,metric,title in zip(axs,('top1_regret','top3_regret'),('Top-1 regret','Top-3 shortlist regret')):
  vals=[r[metric] for r in summary];los=[r[metric+'_ci95_low'] for r in summary];his=[r[metric+'_ci95_high'] for r in summary];x=np.arange(len(METHODS))
  ax.bar(x,vals,color=colors);ax.errorbar(x,vals,yerr=[np.asarray(vals)-los,np.asarray(his)-vals],fmt='none',ecolor='black',capsize=3)
  ax.set_xticks(x,[LABELS[m] for m in METHODS],rotation=55,ha='right',fontsize=8);ax.set_title(title);ax.set_ylabel('Expected burden; lower is better');ax.grid(axis='y',alpha=.25)
 fig.tight_layout();fig.savefig(OUT/'all_models_regret.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'all_models_regret.svg',bbox_inches='tight');plt.close(fig)
 # Aggregate cost report, joining earlier measured trimmed GBDT costs.
 base=[]
 frozen=json.loads((OUT/'frozen_selection.json').read_text())['cohorts']
 for cohort,entry in frozen.items():
  sc,seed=cohort.rsplit('_',1); seed=int(seed)
  s2d=entry['selected2d']; alt=entry['missing_fodmap_zero']
  records=[('selected2d',s2d),('population_only',{**s2d,'seconds':0.0}),
   ('missing_fodmap_zero',alt),('doflow',entry['doflow']),
   ('g_transformer',entry['g_transformer']),('g_net',entry['g_net']),
   ('causal_transformer',entry['causal_transformer'])]
  for method,meta in records:
   base.append({'cohort':cohort,'scenario':sc,'seed':seed,'model':method,
    'wall_seconds':('' if meta.get('seconds') is None and method=='missing_fodmap_zero' else float(meta.get('seconds',0.0))),
    'model_state_bytes':int(meta.get('model_state_bytes',s2d.get('model_state_bytes',0))),
    'device':meta.get('device','cpu'),
    'gpu_peak_memory_bytes':int(meta.get('gpu_peak_memory_bytes',0))})
 tc=list(csv.DictReader((TRIM/'computational_costs_per_cohort.csv').open()))
 for r in tc: base.append({'cohort':r['cohort'],'scenario':r['scenario'],'seed':r['seed'],'model':'ablation_trimmed',
   'wall_seconds':r['wall_seconds'],'model_state_bytes':r['model_file_bytes'],'device':'cpu','gpu_peak_memory_bytes':0})
 cost_map={'selected2d':'pruned_digest_online_ridge','population_only':'pruned_digest_population_only','missing_fodmap_zero':'pruned_digest_zero_imputed_sensitivity'}
 for r in base:
  if r['model'] in cost_map.values(): r['model']=next(k for k,v in cost_map.items() if v==r['model'])
 cost_summary=[]
 for method in METHODS:
  rs=[r for r in base if r['model']==method]
  if not rs: continue
  measured=[r for r in rs if r['wall_seconds']!='']
  cost_summary.append({'method':method,'model':LABELS[method],'cohorts':len(rs),
   'mean_wall_seconds_per_cohort':(float(np.mean([float(r['wall_seconds']) for r in measured])) if measured else 'not separately timed'),
   'total_wall_seconds_across_cohorts':(float(np.sum([float(r['wall_seconds']) for r in measured])) if measured else 'not separately timed'),
   'mean_model_state_bytes':float(np.mean([float(r['model_state_bytes']) for r in rs])),
   'max_gpu_peak_memory_bytes':max(int(r['gpu_peak_memory_bytes']) for r in rs),
   'devices':','.join(sorted(set(r['device'] for r in rs)))})
 write_csv(OUT/'computational_costs_all_models.csv',base);write_csv(OUT/'computational_cost_summary_all_models.csv',cost_summary)
 fig,axs=plt.subplots(1,3,figsize=(16,4.8))
 for ax,key,title,scale in zip(axs,('mean_wall_seconds_per_cohort','mean_model_state_bytes','max_gpu_peak_memory_bytes'),('Mean runtime per cohort (s)','Mean model state size (KiB)','Peak GPU memory (MiB)'),(1,1024,1024**2)):
  rs=[r for r in cost_summary if r['method'] in METHODS and isinstance(r[key],(int,float))];x=np.arange(len(rs));ax.bar(x,[r[key]/scale for r in rs],color=[colors[METHODS.index(r['method'])] for r in rs]);ax.set_xticks(x,[LABELS[r['method']] for r in rs],rotation=55,ha='right',fontsize=8);ax.set_title(title);ax.grid(axis='y',alpha=.25)
 fig.tight_layout();fig.savefig(OUT/'all_models_computational_costs.png',dpi=180,bbox_inches='tight');plt.close(fig)
 # Add all-model tables to the result README.
 lines=['','## Cross-model metrics on the 1,000-patient cohorts','',
  'Top-1 accuracy is exact oracle-best food agreement; Top-3/Top-5 accuracy are inclusion of the oracle-best food in the model shortlist. Regret and factual MSE are lower-is-better. Intervals are 95% seed-cluster bootstrap intervals.','',
  '| Model | Top-1 | Top-3 | Top-5 | Top-1 regret | Top-3 regret | Factual MSE |','|---|---:|---:|---:|---:|---:|---:|']
 for r in summary:
  lines.append(f"| {r['model']} | {r['top1_accuracy']:.1%} | {r['top3_accuracy']:.1%} | {r['top5_accuracy']:.1%} | {r['top1_regret']:.5f} | {r['top3_regret']:.5f} | {r['factual_mse']:.5f} |")
 lines += ['', '![All models top-k accuracy](all_models_topk_accuracy.png)','', '![All models regret](all_models_regret.png)','', '![All models computational costs](all_models_computational_costs.png)','',
   'Merged CSV files: `summary_metrics_all_models.csv`, `scenario_metrics_all_models.csv`, `cohort_metrics_all_models.csv`, `computational_costs_all_models.csv`, and `computational_cost_summary_all_models.csv`. Model-state sizes are tensor storage estimates (DoFlow uses parameter count × float32 bytes); full neural checkpoints were not saved. The zero-imputation run is a sensitivity fit and was not separately timed. The population-only reference shares the population fit with online ridge, so its incremental fit time is zero. CUDA models ran on the visible NVIDIA A10G; reported GPU memory is the run process allocation peak.']
 (OUT/'README.md').write_text('# v5 expanded-cohort cross-model comparison\n\n'
  'Dataset: `comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients`. '
  'The comparison uses 45 cohorts, 1,000 patients each, with 700/150/150 train/validation/test; all 6,750 test patients and 195,750 decisions are included. '
  'Model hyperparameters are selected by factual validation MSE. Test oracle outcomes are used for scoring only. Results are synthetic and development-only.\n\n'
  +'\n'.join(lines)+'\n')
 print('WROTE',OUT)

if __name__=='__main__':main()
