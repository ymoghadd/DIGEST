"""Analyze population versus adapted recommendation margins."""
import argparse,csv,json,statistics
from collections import defaultdict
from pathlib import Path

def main():
 p=argparse.ArgumentParser(); p.add_argument('--input',required=True); a=p.parse_args(); root=Path(a.input); out=root/'diagnostics'; out.mkdir(exist_ok=True)
 D=json.loads((root/'results.json').read_text()); rows=[r for x in D if x.get('variant')=='reference' and x.get('recommendation') for r in x['recommendation']['rows']]
 targets=[('synthetic_food_5','synthetic_food_0'),('synthetic_food_4','synthetic_food_0'),('synthetic_food_2','synthetic_food_4')]
 outrows=[]
 for pref,alt in targets:
  for r in rows:
   if r['oracle_optimal_food_id']!=pref: continue
   po=r.get('population_objectives',{}); ao=r.get('predicted_objectives',{}); oo=r.get('oracle_objectives',{})
   outrows.append({'patient_id':r['patient_id'],'target_index':r['target_index'],'prefix_length':r['prefix_length'],'preferred_food':pref,'alternative_food':alt,'correct':ao[pref]<ao[alt],'population_margin':po[alt]-po[pref],'residual_margin':(ao[alt]-ao[pref])-(po[alt]-po[pref]),'adapted_margin':ao[alt]-ao[pref],'oracle_margin':oo[alt]-oo[pref]})
 with (out/'margin_decomposition.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=outrows[0].keys() if outrows else ['preferred_food']); w.writeheader(); w.writerows(outrows)
 summary=[]
 for pair in targets:
  v=[r for r in outrows if (r['preferred_food'],r['alternative_food'])==pair]
  summary.append({'pair':f'{pair[0]}>{pair[1]}','count':len(v),'population_margin':statistics.mean(r['population_margin'] for r in v) if v else None,'residual_margin':statistics.mean(r['residual_margin'] for r in v) if v else None,'adapted_margin':statistics.mean(r['adapted_margin'] for r in v) if v else None,'oracle_margin':statistics.mean(r['oracle_margin'] for r in v) if v else None,'accuracy':statistics.mean(r['correct'] for r in v) if v else None})
 (out/'margin_decomposition.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
