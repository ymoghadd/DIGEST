#!/usr/bin/env python3
"""Create a unified, DIGEST-labeled figure and CSV bundle for v5 results."""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'comparisons/food_recommendation_augmented'
OUT=BASE/'DIGEST_Figures'
COLORS={'selected2d':'#2a78d6','ablation_trimmed':'#2a78d6','population_only':'#898780',
 'doflow':'#eb6834','g_transformer':'#1bad7a','g_net':'#eda100','causal_transformer':'#e87ba4',
 'missing_fodmap_zero':'#52514e','random':'#b5b2aa',
 'pruned_digest_online_ridge':'#2a78d6','pruned_digest_population_only':'#898780',
 'pruned_digest_zero_imputed_sensitivity':'#52514e','digest_online_ridge':'#2a78d6',
 'digest_population_only':'#898780','digest_zero_imputed_sensitivity':'#52514e'}
LABEL={'selected2d':'DIGEST','ablation_trimmed':'DIGEST + online ridge',
 'pruned_digest':'DIGEST','no_patient_personalization':'DIGEST (population only)',
 'pruned_gbdt':'DIGEST','pruned_gbdt_online_ridge':'DIGEST + online ridge',
 'pruned_gbdt_population_only':'DIGEST (population only)',
 'pruned_gbdt_zero_imputed_sensitivity':'DIGEST (FODMAP sensitivity)',
 'pruned_digest_online_ridge':'DIGEST + online ridge',
 'pruned_digest_population_only':'DIGEST (population only)',
 'pruned_digest_zero_imputed_sensitivity':'DIGEST (FODMAP sensitivity)',
 'no_food_context':'Without food-context terms','linear_food_only':'Linear food terms only',
 'no_positive_part':'Without positive-part terms','no_squared_food_terms':'Without squared terms',
 'no_pairwise_food_terms':'Without pairwise terms','no_fodmap_features':'Without FODMAP features',
 'no_baseline_drivers':'Without baseline drivers','population_only':'DIGEST (population only)',
 'doflow':'DoFlow','g_transformer':'G-Transformer','g_net':'G-Net',
 'causal_transformer':'Causal Transformer','missing_fodmap_zero':'DIGEST (FODMAP sensitivity)',
 'random':'Uniform random'}
METHOD_ORDER=['selected2d','doflow','g_transformer','g_net','causal_transformer']
METRICS=[('top1_accuracy','Top-1 accuracy'),('top3_accuracy','Top-3 accuracy'),
 ('top5_accuracy','Top-5 accuracy'),('top1_regret','Top-1 regret'),('factual_mse','Factual MSE')]

def readj(p): return json.loads(Path(p).read_text())
def writecsv(p,rows):
 if not rows: return
 with Path(p).open('w',newline='') as f:
  fields=list(dict.fromkeys(k for row in rows for k in row))
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def report_metric(report,m,key):
 aliases={'top1_accuracy':'agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'shortlist_inclusion',
          'top1_regret':'top1_regret','factual_mse':'factual_mse'}
 v=report['aggregate'][m][aliases[key]]
 return float(v['estimate']),v.get('ci95')
def derive_top5_100(top_report):
 frozen=readj(BASE/'results_nutrition_fodmap_v5/single_step_results/frozen_selection.json')['cohorts']
 dataset=BASE/'dataset_nutrition_fodmap_v5';out={m:[] for m in METHOD_ORDER}
 for cohort,entry in frozen.items():
  z=np.load(entry['prediction_path']); folder=dataset/cohort
  ids=np.asarray(z['patient_ids'],int)
  with np.load(folder/'oracle.npz') as q: truth=q['means'][ids].mean(axis=-1)
  for m in METHOD_ORDER:
   rank=np.argsort(z[m].mean(axis=-1),axis=-1)[...,:5]
   best=np.argmin(truth,axis=-1)
   out[m].append((int(cohort.rsplit('_',1)[1]),float(np.any(rank==best[...,None],axis=-1).mean())))
 rng=np.random.default_rng(605100)
 result={}
 seeds=sorted(set(s for vals in out.values() for s,_ in vals))
 for m,vals in out.items():
  clusters=[np.mean([v for s,v in vals if s==seed]) for seed in seeds]
  boot=np.asarray(clusters)[rng.integers(0,len(clusters),(10000,len(clusters)))].mean(axis=1)
  result[m]=(float(np.mean(clusters)),np.quantile(boot,[.025,.975]).tolist())
 return result
def derive_cohorts_100(report):
 frozen=readj(BASE/'results_nutrition_fodmap_v5/single_step_results/frozen_selection.json')['cohorts']
 source={}
 for r in report['per_cohort']: source.setdefault(r['cohort'],{})[r['method']]=r
 dataset=BASE/'dataset_nutrition_fodmap_v5';rows=[]
 for cohort,entry in frozen.items():
  z=np.load(entry['prediction_path']);folder=dataset/cohort;ids=np.asarray(z['patient_ids'],int)
  with np.load(folder/'oracle.npz') as q: truth=q['means'][ids].mean(axis=-1)
  best=np.argmin(truth,axis=-1);minimum=truth.min(axis=-1)
  sc,seed=cohort.rsplit('_',1)
  for method in METHOD_ORDER:
   burden=z[method].mean(axis=-1);order=np.argsort(burden,axis=-1);choice=order[...,0]
   chosen=np.take_along_axis(truth,choice[...,None],axis=-1)[...,0]
   prior=source[cohort][method]
   rows.append({'dataset':'v5_100_patients','cohort':cohort,'scenario':sc,'seed':int(seed),
    'model':LABEL[method],'method':method,'top1_accuracy':float(np.mean(chosen<=minimum+1e-8)),
    'top3_accuracy':float(np.mean(np.any(order[...,:3]==best[...,None],axis=-1))),
    'top5_accuracy':float(np.mean(np.any(order[...,:5]==best[...,None],axis=-1))),
    'top1_regret':float(np.mean(chosen-minimum)),'factual_mse':prior['factual_mse'],
    'test_patients':prior['test_patients'],'test_decisions':prior['test_decisions']})
 return rows
def derive_trimmed_margin_curve(out_dir):
 dataset=BASE/'dataset_nutrition_fodmap_v5_1000_patients_seed605'
 cohort_rows=list(csv.DictReader((Path(out_dir)/'per_cohort_metrics.csv').open()))
 all_values=[]
 for r in cohort_rows:
  key=r['cohort'];folder=dataset/key
  ids=np.asarray(json.load((folder/'manifest.json').open())['splits']['test'],int)
  with np.load(folder/'oracle.npz') as z: truth=z['means'][ids].mean(axis=-1)
  with np.load(Path(out_dir)/'predictions'/f'{key}.npz') as z: pred=z['predictions'].mean(axis=-1)
  best=np.argmin(truth,axis=-1);margin=np.sort(truth,axis=-1)[...,1]-np.sort(truth,axis=-1)[...,0]
  agree=(np.argmin(pred,axis=-1)==best).astype(float)
  all_values.append(np.c_[margin.reshape(-1),agree.reshape(-1)])
 vals=np.concatenate(all_values);curve=[]
 for ix in np.array_split(np.argsort(vals[:,0]),10):
  curve.append({'mean_oracle_margin':float(vals[ix,0].mean()),'agreement':float(vals[ix,1].mean()),'n':int(len(ix))})
 return curve
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--seed605-report',type=Path,default=BASE/'results_nutrition_fodmap_v5_1000_patients_seed605/all_models/report.json')
 ap.add_argument('--seed605-costs',type=Path,default=BASE/'results_nutrition_fodmap_v5_1000_patients_seed605/all_models/computational_costs_per_cohort.csv')
 ap.add_argument('--trimmed-report',type=Path,default=BASE/'results_nutrition_fodmap_v5_1000_patients_seed605/digest_trimmed/summary_metrics.csv')
 ap.add_argument('--trimmed-costs',type=Path,default=BASE/'results_nutrition_fodmap_v5_1000_patients_seed605/digest_trimmed/computational_costs_per_cohort.csv')
 ap.add_argument('--gpu-samples',type=Path,default=BASE/'results_nutrition_fodmap_v5_1000_patients_seed605/all_models/gpu_usage_timeseries_raw.csv')
 args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 distribution=[]
 for tag,path in [('v5_100_patients',BASE/'dataset_nutrition_fodmap_v5'),
                 ('v5_1000_patients_seed605',BASE/'dataset_nutrition_fodmap_v5_1000_patients_seed605')]:
  if (path/'dataset_manifest.json').exists():
   meta=readj(path/'dataset_manifest.json')
   distribution.extend({'dataset':tag,'scenario':sc,'cohorts':int(meta['cohorts_per_scenario']),
      'patients_per_cohort':int(meta['patients_per_cohort']),'split_counts':json.dumps(meta['split_counts'],sort_keys=True)} for sc in meta['scenarios'])
  elif path.exists():
   folders=[p for p in path.iterdir() if p.is_dir() and (p/'manifest.json').exists()]
   for sc in ('no_predictive','weak','moderate'):
    subset=[p for p in folders if p.name.startswith(sc+'_')]
    if subset:
     m=readj(subset[0]/'manifest.json')
     distribution.append({'dataset':tag,'scenario':sc,'cohorts':len(subset),'patients_per_cohort':len(m['patient_ids']),
       'split_counts':json.dumps(m['split_counts'],sort_keys=True)})
 writecsv(OUT/'cohort_distribution.csv',distribution)
 old=BASE/'results_nutrition_fodmap_v5'
 one=readj(old/'single_step_results/report.json'); top=readj(old/'single_step_results/top3_report.json')
 abl=readj(old/'gbdt_ablations/pruned_gbdt_component_ablations/report.json')
 datasets=[('v5_100_patients',one,top,None,None,None),('v5_1000_patients_seed605',None,None,None,None,None)]
 if args.seed605_report.exists():
  rep=readj(args.seed605_report)
  datasets[1]=('v5_1000_patients_seed605',rep,None,args.seed605_costs if args.seed605_costs.exists() else None,
               args.trimmed_report if args.trimmed_report.exists() else None,
               args.trimmed_costs if args.trimmed_costs.exists() else None)
 rows=[];scenario_rows=[];cost_rows=[];ab_rows=[];margin_rows=[];cohort_rows=[]
 top5_100=derive_top5_100(top)
 for tag,rep,tr,co,trpath,trcost in datasets:
  if tag=='v5_100_patients':
   cohort_rows.extend(derive_cohorts_100(one))
   for method in METHOD_ORDER:
    for name,_ in METRICS:
     overall=top['overall'][method]
     metric_key={'top1_accuracy':'top1_agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'shortlist_inclusion','top1_regret':'top1_regret','factual_mse':'factual_mse'}[name]
     if name=='top5_accuracy': v={'estimate':top5_100[method][0],'ci95':top5_100[method][1]}
     elif name=='factual_mse': v={'estimate':one['aggregate'][method]['factual_mse'],'ci95':one['seed_cluster_ci95']['aggregate'][method]['factual_mse']['ci95']}
     else: v=overall[metric_key]
     rows.append({'dataset':tag,'model':LABEL[method],'method':method,'metric':name,'estimate':v['estimate'],
       'ci95_low':v['ci95'][0],'ci95_high':v['ci95'][1]})
     for sc in ('no_predictive','weak','moderate'):
      src={'top1_accuracy':'agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'shortlist_inclusion','top1_regret':'expected_regret','factual_mse':'factual_mse'}[name]
      if src not in one['by_scenario'][method][sc]: continue
      val=one['by_scenario'][method][sc][src]
      scenario_rows.append({'dataset':tag,'model':LABEL[method],'scenario':sc,'metric':name,'estimate':(val['estimate'] if isinstance(val,dict) else val)})
   # DIGEST ablations from the frozen component study.
   for variant,stats in abl['aggregate_seed_cluster'].items():
    if variant == 'pruned_gbdt':
     variant_label='pruned_digest'
    else:
     variant_label=variant
    for metric,src in [('top1_accuracy','top1_agreement'),('top3_accuracy','top3_inclusion'),('top5_accuracy','top5_inclusion'),('top1_regret','top1_regret'),('factual_mse','factual_mse')]:
     v=stats[src];ab_rows.append({'dataset':tag,'variant':LABEL[variant_label],'method':('digest' if variant_label=='pruned_digest' else variant_label),'metric':metric,'estimate':v['mean'],'ci95_low':v['ci95'][0],'ci95_high':v['ci95'][1]})
   frozen=readj(old/'single_step_results/frozen_selection.json')['cohorts']
   for cohort,e in frozen.items():
    for method in METHOD_ORDER:
     x=e[method];cost_rows.append({'dataset':tag,'cohort':cohort,'method':method,'model':LABEL[method],
       'wall_seconds':x.get('seconds',''),'model_state_bytes':(int(x['model_state_bytes']) if 'model_state_bytes' in x else (int(x['parameter_count'])*4 if 'parameter_count' in x else '')),
       'device':x.get('device','cpu'),'gpu_peak_memory_bytes':x.get('gpu_peak_memory_bytes',0)})
  elif rep:
   all_methods=list(rep['aggregate'])
   if trpath:
    with Path(trpath).open() as f: trimrows=list(csv.DictReader(f))
    overall=next(x for x in trimrows if x['scenario']=='overall')
    seed_path=Path(trpath).with_name('per_seed_metrics.csv')
    with seed_path.open() as f: trim_seeds=list(csv.DictReader(f))
    with Path(trpath).with_name('per_cohort_metrics.csv').open() as f: trim_cohorts=list(csv.DictReader(f))
    trim_margin_curve=derive_trimmed_margin_curve(Path(trpath).parent)
    rep.setdefault('margin_curves',{})['ablation_trimmed']=trim_margin_curve
    all_methods=[m for m in all_methods if m!='selected2d']
    all_methods.append('ablation_trimmed')
   for method in all_methods:
    for name,_ in METRICS:
     if method=='ablation_trimmed':
      src={'top1_accuracy':'top1_agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'top5_inclusion','top1_regret':'top1_regret','factual_mse':'factual_mse'}[name];val=float(overall[src])
      vals=np.asarray([float(x[src]) for x in trim_seeds]);rng=np.random.default_rng(605100+len(rows));boot=vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(axis=1);ci=np.quantile(boot,[.025,.975]).tolist()
     else: val,ci=report_metric(rep,method,name)
     rows.append({'dataset':tag,'model':LABEL.get(method,method),'method':method,'metric':name,'estimate':val,
       'ci95_low':'' if not ci else ci[0],'ci95_high':'' if not ci else ci[1]})
     for sc in ('no_predictive','weak','moderate'):
      src={'top1_accuracy':'agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'shortlist_inclusion','top1_regret':'top1_regret','factual_mse':'factual_mse'}[name]
      if method=='ablation_trimmed':
       trimmed_src={'top1_accuracy':'top1_agreement','top3_accuracy':'top3_inclusion','top5_accuracy':'top5_inclusion','top1_regret':'top1_regret','factual_mse':'factual_mse'}[name]
       v=next(x for x in trimrows if x['scenario']==sc)[trimmed_src]
      else: v=rep['by_scenario'][method][sc][src]['estimate']
      scenario_rows.append({'dataset':tag,'model':LABEL.get(method,method),'scenario':sc,'metric':name,'estimate':float(v)})
   for r in rep['per_cohort']:
    if r['method']=='selected2d' and trpath: continue
    cohort_rows.append({'dataset':tag,'cohort':r['cohort'],'scenario':r['scenario'],'seed':r['seed'],
     'model':LABEL.get(r['method'],r['method']),'method':r['method'],'top1_accuracy':r['agreement'],
     'top3_accuracy':r['top3_inclusion'],'top5_accuracy':r['shortlist_inclusion'],
     'top1_regret':r['top1_regret'],'factual_mse':r['factual_mse'],
     'test_patients':r['test_patients'],'test_decisions':r['test_decisions']})
   if trpath:
    for r in trim_cohorts:
     cohort_rows.append({'dataset':tag,'cohort':r['cohort'],'scenario':r['scenario'],'seed':r['seed'],
      'model':LABEL['ablation_trimmed'],'method':'ablation_trimmed','top1_accuracy':r['top1_agreement'],
      'top3_accuracy':r['top3_inclusion'],'top5_accuracy':r['top5_inclusion'],
      'top1_regret':r['top1_regret'],'factual_mse':r['factual_mse'],
      'test_patients':r['test_patients'],'test_decisions':r['test_decisions']})
   if co:
    with Path(co).open() as f:
     for r in csv.DictReader(f):
      if r['model']=='selected2d' and trpath: continue
      if r['model'] in ('pruned_digest_online_ridge', 'pruned_gbdt_online_ridge') and trpath: continue
      method = r['model'].replace('pruned_digest','digest').replace('pruned_gbdt','digest')
      cost_rows.append({'dataset':tag,**r,'method':method,
                        'model':LABEL.get(r['model'],r['model'])})
   if trcost:
    with Path(trcost).open() as f:
     for r in csv.DictReader(f): cost_rows.append({'dataset':tag,'cohort':r['cohort'],'method':'ablation_trimmed','model':LABEL['ablation_trimmed'],
      'wall_seconds':r.get('wall_seconds',''),'model_state_bytes':r.get('model_file_bytes',''),'device':'cpu','gpu_peak_memory_bytes':0})
  source=one if tag=='v5_100_patients' else rep
  if source and source.get('margin_curves'):
   for method,curve in source['margin_curves'].items():
    if tag=='v5_1000_patients_seed605' and method=='selected2d' and trpath: continue
    for bin_id,r in enumerate(curve,1): margin_rows.append({'dataset':tag,'model':LABEL.get(method,method),'margin_bin':bin_id,**r})
 writecsv(OUT/'metrics_by_dataset.csv',rows);writecsv(OUT/'metrics_by_scenario.csv',scenario_rows);writecsv(OUT/'cohort_metrics_by_dataset.csv',cohort_rows);writecsv(OUT/'digest_ablation_metrics.csv',ab_rows);writecsv(OUT/'computational_costs_by_cohort.csv',cost_rows)
 seed_rows=[]
 for dataset in sorted({r['dataset'] for r in cohort_rows}):
  for method in sorted({r['method'] for r in cohort_rows if r['dataset']==dataset}):
   subset=[r for r in cohort_rows if r['dataset']==dataset and r['method']==method]
   for seed in sorted({r['seed'] for r in subset}):
    sr=[r for r in subset if r['seed']==seed]
    seed_rows.append({'dataset':dataset,'seed':seed,'method':method,'model':sr[0]['model'],
     **{m:float(np.mean([float(r[m]) for r in sr])) for m in ('top1_accuracy','top3_accuracy','top5_accuracy','top1_regret','factual_mse')}})
 writecsv(OUT/'seed_metrics_by_dataset.csv',seed_rows)
 writecsv(OUT/'oracle_margin_metrics.csv',margin_rows)
 cost_summary=[]
 for dataset in sorted({str(r.get('dataset','')) for r in cost_rows}):
  for model in sorted({str(r.get('model','')) for r in cost_rows if str(r.get('dataset',''))==dataset}):
   rs=[r for r in cost_rows if str(r.get('dataset',''))==dataset and str(r.get('model',''))==model]
   def numeric(key):
    vals=[]
    for z in rs:
     try: vals.append(float(z.get(key,'')))
     except (ValueError,TypeError): pass
    return vals
   secs=numeric('wall_seconds');sizes=numeric('model_state_bytes');gmem=numeric('gpu_peak_memory_bytes')
   cost_summary.append({'dataset':dataset,'model':model,'cohorts':len(rs),
    'mean_fit_seconds_per_cohort':float(np.mean(secs)) if secs else '',
    'mean_model_size_bytes':float(np.mean(sizes)) if sizes else '',
    'max_gpu_peak_memory_bytes':max(gmem) if gmem else 0,
    'devices':','.join(sorted({str(r.get('device','')) for r in rs if r.get('device')}))})
 writecsv(OUT/'computational_cost_summary.csv',cost_summary)
 # Core metric panels for both dataset sizes.
 for tag,title_suffix in [('v5_100_patients','v5 · 100 patients'),('v5_1000_patients_seed605','v5 · 1,000 patients · seed 605')]:
  rr=[r for r in rows if r['dataset']==tag]
  if not rr: continue
  methods=list(dict.fromkeys(r['method'] for r in rr));fig,axs=plt.subplots(1,5,figsize=(19,5.6))
  for ax,(metric,title) in zip(axs,METRICS):
   data=[next(r for r in rr if r['method']==m and r['metric']==metric) for m in methods]
   val=np.array([float(x['estimate']) for x in data]);lo=np.array([float(x['ci95_low']) if x['ci95_low']!='' else x['estimate'] for x in data]);hi=np.array([float(x['ci95_high']) if x['ci95_high']!='' else x['estimate'] for x in data]);x=np.arange(len(methods))
   ax.bar(x,val,color=[COLORS.get(m,'#52514e') for m in methods]);ax.errorbar(x,val,yerr=[np.maximum(0,val-lo),np.maximum(0,hi-val)],fmt='none',ecolor='#333333',capsize=3,lw=1)
   ax.set_xticks(x,[LABEL.get(m,m) for m in methods],rotation=60,ha='right',fontsize=7);ax.set_title(title);ax.grid(axis='y',alpha=.23)
   if metric.endswith('accuracy'):ax.set_ylim(0,1)
   ax.set_ylabel('Higher is better' if metric.endswith('accuracy') else 'Lower is better')
  fig.suptitle('Model comparison · '+title_suffix);save(fig,tag+'_primary_metrics')
  scen=[r for r in scenario_rows if r['dataset']==tag and r['metric']=='top1_accuracy']
  if scen:
   fig,ax=plt.subplots(figsize=(10,5.6));methods=list(dict.fromkeys(r['model'] for r in scen));scs=['no_predictive','weak','moderate'];width=.8/len(methods);x=np.arange(3)
   for i,m in enumerate(methods):
    vals=[next(float(z['estimate']) for z in scen if z['model']==m and z['scenario']==s) for s in scs]
    method=next(r['method'] for r in rows if r['dataset']==tag and r['model']==m)
    ax.bar(x+(i-(len(methods)-1)/2)*width,vals,width,label=m,color=COLORS.get(method,'#52514e'))
   ax.set_xticks(x,['No predictive','Weak','Moderate']);ax.set_ylabel('Top-1 accuracy');ax.set_ylim(0,1);ax.grid(axis='y',alpha=.23);ax.legend(fontsize=8,ncol=2);ax.set_title('Top-1 accuracy by scenario · '+title_suffix);save(fig,tag+'_by_scenario')
  source_report=one if tag=='v5_100_patients' else rep
  if source_report and source_report.get('margin_curves'):
   fig,ax=plt.subplots(figsize=(8,5.5))
   for method,curve in source_report['margin_curves'].items():
    if tag=='v5_1000_patients_seed605' and method=='selected2d' and args.trimmed_report.exists(): continue
    if not curve: continue
    x=[float(r['mean_oracle_margin']) for r in curve];y=[float(r['agreement']) for r in curve]
    ax.plot(x,y,marker='o',markersize=3,label=LABEL.get(method,method),color=COLORS.get(method,'#52514e'))
   ax.set_xlabel('Oracle top-two burden margin');ax.set_ylabel('Top-1 accuracy');ax.set_ylim(0,1);ax.grid(alpha=.23);ax.legend(fontsize=8);ax.set_title('Top-1 accuracy by oracle margin · '+title_suffix);save(fig,tag+'_oracle_margin')
 # Component ablations for 100 patients (selected based on saved ablation evidence).
 if ab_rows:
  for metric,outname,title in [('top1_accuracy','digest_ablation_ranking','Top-k accuracy'),('top1_regret','digest_ablation_regret','Top-1 regret'),('factual_mse','digest_ablation_prediction_error','Factual prediction error')]:
   dat=[r for r in ab_rows if r['metric']==metric];fig,ax=plt.subplots(figsize=(11,5.7));x=np.arange(len(dat));v=np.array([r['estimate'] for r in dat],float)
   low=np.array([float(r['ci95_low']) for r in dat]);high=np.array([float(r['ci95_high']) for r in dat]);ax.bar(x,v,color=[COLORS['selected2d'] if r['method']=='digest' else '#898780' for r in dat]);ax.errorbar(x,v,yerr=[v-low,high-v],fmt='none',ecolor='#333333',capsize=3)
   ax.set_xticks(x,[r['variant'] for r in dat],rotation=42,ha='right');ax.set_title(title+' across DIGEST ablations · v5 100 patients');ax.set_ylabel('Higher is better' if metric=='top1_accuracy' else 'Lower is better');ax.grid(axis='y',alpha=.23);save(fig,outname)
 # Cost overview for both sample sizes.
 if cost_rows:
  for tag,title in [('v5_100_patients','v5 · 100 patients'),('v5_1000_patients_seed605','v5 · 1,000 patients · seed 605')]:
   dat=[r for r in cost_rows if r.get('dataset')==tag]
   if not dat:continue
   meth=list(dict.fromkeys((r.get('method') or r.get('model')) for r in dat));fig,axs=plt.subplots(1,3,figsize=(15,5.3))
   for ax,key,heading,div in zip(axs,['wall_seconds','model_state_bytes','gpu_peak_memory_bytes'],['Mean fit time / cohort (s)','Mean model size (KiB)','Peak GPU memory (MiB)'],[1,1024,1024**2]):
    vals=[];labels=[];colors=[]
    for m in meth:
     items=[r for r in dat if (r.get('method') or r.get('model'))==m]
     vv=[]
     for z in items:
      value=z.get(key,'')
      try: vv.append(float(value))
      except (ValueError,TypeError): pass
     if vv:labels.append(LABEL.get(m,m));vals.append(float(np.mean(vv))/div);colors.append(COLORS.get(m,'#52514e'))
    ax.bar(np.arange(len(vals)),vals,color=colors);ax.set_xticks(np.arange(len(vals)),labels,rotation=55,ha='right',fontsize=7);ax.set_title(heading);ax.grid(axis='y',alpha=.23)
   fig.suptitle('Computational costs · '+title);save(fig,tag+'_computational_costs')
 if args.gpu_samples.exists():
  samples=[]
  def val(cell):
   m=re.search(r'-?[0-9]+(?:\.[0-9]+)?',str(cell));return float(m.group()) if m else np.nan
  with args.gpu_samples.open() as f:
   for i,r in enumerate(csv.DictReader(f)):
    keymap={k.strip().lower():v for k,v in r.items()}
    util=next((v for k,v in keymap.items() if 'utilization.gpu' in k),None)
    mem=next((v for k,v in keymap.items() if 'memory.used' in k),None)
    power=next((v for k,v in keymap.items() if 'power.draw' in k),None)
    if util is None: continue
    samples.append({'sample_index':i,'timestamp':keymap.get('timestamp',''),'gpu_utilization_percent':val(util),
      'gpu_memory_used_mib':val(mem),'gpu_power_watts':val(power)})
  if samples:
   writecsv(OUT/'gpu_usage_timeseries.csv',samples)
   util=np.array([r['gpu_utilization_percent'] for r in samples]);mem=np.array([r['gpu_memory_used_mib'] for r in samples]);power=np.array([r['gpu_power_watts'] for r in samples])
   writecsv(OUT/'gpu_usage_summary.csv',[{'measurement_scope':'whole-device samples during the model comparison','samples':len(samples),
    'mean_gpu_utilization_percent':float(np.nanmean(util)),'max_gpu_utilization_percent':float(np.nanmax(util)),
    'mean_gpu_memory_used_mib':float(np.nanmean(mem)),'max_gpu_memory_used_mib':float(np.nanmax(mem)),
    'mean_gpu_power_watts':float(np.nanmean(power)),'max_gpu_power_watts':float(np.nanmax(power))}])
   fig,axs=plt.subplots(2,1,figsize=(11,6),sharex=True);x=np.arange(len(samples))*5/60
   axs[0].plot(x,util,color='#2a78d6',lw=.8);axs[0].set_ylabel('GPU utilization (%)');axs[0].set_ylim(bottom=0);axs[0].grid(alpha=.2)
   axs[1].plot(x,mem,color='#eb6834',lw=.8,label='Memory (MiB)');axs[1].plot(x,power,color='#1bad7a',lw=.8,label='Power (W)');axs[1].set_xlabel('Elapsed time (minutes)');axs[1].legend();axs[1].grid(alpha=.2)
   fig.suptitle('Measured GPU use during the 1,000-patient seed-605 comparison');save(fig,'v5_1000_patients_seed605_gpu_usage')
 readme='''# DIGEST v5 figure bundle\n\nAll figures and companion CSVs in this folder use the same palette as the reference figures and the renamed model label DIGEST. Figures are exported as PNG and PDF.\n\nDatasets represented: v5 100 patients per cohort (the existing 45-cohort comparison and saved component ablations), and v5 1,000 patients per cohort for a balanced seed-605 set with 45 seeds per scenario. Top-1 accuracy is oracle-best exact agreement; Top-3 and Top-5 accuracy mean inclusion of the oracle-best food in that shortlist. Regret and factual MSE are lower-is-better.\n\nThe DIGEST setup keeps factual-prefix online ridge, FODMAP descriptors, baseline drivers, and pairwise food features, based on the saved component ablations; unhelpful food-context, positive-part, and squared-food blocks are omitted. Model costs include measured fit time, saved or parameter-based model sizes when available, and recorded peak GPU memory; blank size fields mean the earlier run did not save a model artifact or parameter count. GPU utilization, memory, and power samples are whole-device readings collected during the model run.\n\nCSV files: `cohort_distribution.csv`, `metrics_by_dataset.csv`, `metrics_by_scenario.csv`, `cohort_metrics_by_dataset.csv`, `seed_metrics_by_dataset.csv`, `oracle_margin_metrics.csv`, `digest_ablation_metrics.csv`, `computational_costs_by_cohort.csv`, `computational_cost_summary.csv`, `gpu_usage_timeseries.csv`, and `gpu_usage_summary.csv` (the last two appear with measured GPU samples).\n'''
 (OUT/'README.md').write_text(readme)
 print('WROTE',OUT,'figures=',len(list(OUT.glob('*.pdf'))))
if __name__=='__main__':main()
