#!/usr/bin/env python3
"""Generate balanced 1,000-patient nutrition/FODMAP v5 seed-605 cohorts."""
from __future__ import annotations
import argparse, importlib.util, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5'
DEFAULT_OUT=ROOT/'comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients_seed605'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--seed-start',type=int,default=605101)
    ap.add_argument('--seed-end',type=int,default=605145)
    ap.add_argument('--patients',type=int,default=1000)
    args=ap.parse_args()
    if args.seed_end<args.seed_start: raise ValueError('seed-end must be >= seed-start')
    if args.patients<100: raise ValueError('patients must be >= 100')
    seeds=tuple(range(args.seed_start,args.seed_end+1))
    train=int(args.patients*.70); val=int(args.patients*.15)
    splits={'train':train,'validation':val,'test':args.patients-train-val}
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Output must be empty: {args.output}')
    args.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('generate_nutrition_fodmap_v5',ROOT/'scripts/generate_nutrition_fodmap_v5.py')
    gen=importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    gen.N_PATIENTS=args.patients; gen.SPLIT_COUNTS=splits
    catalog=json.loads(gen.CATALOG_PATH.read_text())
    shutil.copy2(gen.CATALOG_PATH,args.output/'food_catalog.json')
    all_cohorts=[]
    for scenario in gen.SCENARIO_SLOPES:
        for i,seed in enumerate(seeds):
            folder=gen.generate(seed,gen.SOURCE_SEEDS[i%len(gen.SOURCE_SEEDS)],scenario,catalog,args.output)
            all_cohorts.append(folder.name); print('GENERATED',folder.name,flush=True)
    meta={'dataset_variant':'nutrition_fodmap_v5_1000_patients_seed605','patients_per_cohort':args.patients,
      'cohort_count':len(all_cohorts),'total_patients':len(all_cohorts)*args.patients,
      'seeds':list(seeds),'scenarios':list(gen.SCENARIO_SLOPES),
      'cohorts_per_scenario':len(seeds),'split_counts':splits,
      'seed_relation':'Seed range mirrors the established v5 confirmatory seed-605 range; expanded patient population is newly simulated.'}
    (args.output/'dataset_manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    readme=SOURCE/'README.md'
    if readme.exists():
        txt=readme.read_text().replace('nutrition_fodmap_v5','nutrition_fodmap_v5_1000_patients_seed605')
        txt=txt.replace('100 patients per cohort',f'{args.patients:,} patients per cohort')
        txt=txt.replace('70 train / 15 validation / 15 test',f'{train} train / {val} validation / {args.patients-train-val} test')
        txt=txt.replace('45 cohorts',f'{len(all_cohorts)} cohorts').replace('130,500',f'{len(all_cohorts)*args.patients*29:,}')
        txt+='\n\nThis is an expanded seed-605 cohort version for the v5 benchmark. Patient count is 1,000 per cohort, with balanced scenario counts and 70/15/15 splits. It is synthetic research data.\n'
        (args.output/'README.md').write_text(txt)
    print('MANIFEST',json.dumps(meta),flush=True)

if __name__=='__main__': main()
