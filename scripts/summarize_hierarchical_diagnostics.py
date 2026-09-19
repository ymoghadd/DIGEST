"""Summarize diagnostic recommendation rows from a component-ablation run."""
import argparse, csv, json, statistics
from collections import defaultdict, Counter
from pathlib import Path

def main():
 p=argparse.ArgumentParser(); p.add_argument('--input',required=True); a=p.parse_args(); root=Path(a.input); out=root/'diagnostics'; out.mkdir(exist_ok=True)
 D=json.loads((root/'results.json').read_text()); rows=[r for x in D if x.get('variant')=='reference' and x.get('recommendation') for r in x['recommendation'].get('rows',[])]
 pairs=defaultdict(list)
 for r in rows:
  po=r.get('predicted_objectives',{}); oo=r.get('oracle_objectives',{}); opt=r['oracle_optimal_food_id']
  for f,v in oo.items():
   if f==opt: continue
   pred_ok=po.get(opt, float('nan')) < po.get(f, float('nan'))
   pairs[(opt,f)].append({'correct':pred_ok,'margin':po.get(f,0)-po.get(opt,0),'oracle_margin':oo.get(f,0)-oo.get(opt,0)})
 pair_rows=[]
 for (pref,alt),v in sorted(pairs.items()): pair_rows.append({'preferred_food':pref,'alternative_food':alt,'count':len(v),'accuracy':sum(z['correct'] for z in v)/len(v),'mean_predicted_margin':statistics.mean(z['margin'] for z in v),'median_predicted_margin':statistics.median(z['margin'] for z in v),'mean_oracle_margin':statistics.mean(z['oracle_margin'] for z in v)})
 (out/'ordered_pair_metrics.json').write_text(json.dumps({'scope':'validation','note':'training pair metrics require a training trace','pairs':pair_rows},indent=2))
 with (out/'ordered_pair_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=pair_rows[0].keys() if pair_rows else ['preferred_food']); w.writeheader(); w.writerows(pair_rows)
 bins=[('0-4',0,4),('5-9',5,9),('10-19',10,19),('20-29',20,29),('30-39',30,39),('40+',40,10**9)]
 pref=defaultdict(list)
 for r in rows: pref[r['prefix_length']].append(r)
 exact=[]
 for n,v in sorted(pref.items()): exact.append({'prefix_length':n,'count':len(v),'top1_accuracy':sum(r['hit'] for r in v)/len(v),'mean_regret':statistics.mean(r['regret'] for r in v),'mean_model_rank':statistics.mean(r['model_rank'] for r in v)})
 (out/'prefix_metrics.json').write_text(json.dumps(exact,indent=2))
 with (out/'prefix_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=exact[0].keys() if exact else ['prefix_length']); w.writeheader(); w.writerows(exact)
 errors=defaultdict(list)
 for r in rows: errors[r['oracle_optimal_food_id']].append(r)
 summary=[]
 for food,v in sorted(errors.items()):
  conf=Counter(r['model_food_id'] for r in v if not r['hit']); summary.append({'oracle_food':food,'count':len(v),'frequency':len(v)/len(rows),'recall':sum(r['hit'] for r in v)/len(v),'mean_regret_when_missed':statistics.mean([r['regret'] for r in v if not r['hit']]) if any(not r['hit'] for r in v) else 0,'mean_prefix_length':statistics.mean(r['prefix_length'] for r in v),'mean_distinct_foods':statistics.mean(len(set(r['prefix_food_ids'])) for r in v),'common_confusions':conf.most_common(5)})
 (out/'oracle_food_error_analysis.json').write_text(json.dumps(summary,indent=2))
 (out/'ranking_pair_audit.json').write_text(json.dumps({'scope':'validation','preference_source':'oracle_optimal_food_id','fraction_preferred_equals_global_oracle':1.0,'note':'training ranking construction requires a training trace'},indent=2))
 (out/'summary.md').write_text('# Hierarchical residual diagnostics\n\nValidation candidate scores, ordered-pair metrics, prefix metrics, and oracle-food error analysis were saved. Training-vs-validation pair gaps, per-step posterior coefficients, and per-class ranking losses require training-time tracing and are explicitly not inferred from validation rows.\n')
if __name__=='__main__': main()
