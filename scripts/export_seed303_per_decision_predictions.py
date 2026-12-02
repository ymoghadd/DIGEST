#!/usr/bin/env python3
"""Export frozen seed-303 all-split predictions as per-decision CSVs."""
from __future__ import annotations
import csv, gzip, json, shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'comparisons/food_recommendation_augmented'
DATA=BASE/'dataset_nutrition_fodmap_v5_1000_patients'
RUN=BASE/'results_nutrition_fodmap_v5_1000_patients_seed303_split_metrics'
SOURCE_FIGURES=BASE/'DIGEST_Figures'
OUT=BASE/'DIGEST_Figures_PerDecision_Exports'
SPLITS=('train','validation','test')
METHODS=('selected2d','missing_fodmap_zero','population_only','g_transformer','g_net','causal_transformer','doflow')
LABELS={'selected2d':'DIGEST + online ridge','missing_fodmap_zero':'DIGEST (FODMAP sensitivity)',
        'population_only':'DIGEST (population only)','g_transformer':'G-Transformer','g_net':'G-Net',
        'causal_transformer':'Causal Transformer','doflow':'DoFlow'}

def main():
    if OUT.exists():
        raise FileExistsError(f'Refusing to overwrite existing export folder: {OUT}')
    pred_dir=OUT/'per_decision_predictions'; pred_dir.mkdir(parents=True)
    figure_dir=OUT/'figures'; figure_dir.mkdir()
    shutil.copytree(SOURCE_FIGURES,figure_dir/'DIGEST_Figures')
    catalog=json.loads((DATA/'food_catalog.json').read_text())
    foods=catalog['foods']; n_foods=len(foods)
    with (pred_dir/'food_id_map.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['food_index','food_id','food_name'])
        for i,item in enumerate(foods): w.writerow([i,item['food_id'],item['name']])
    prediction_cols=[f'pred_gi_food_{i:02d}' for i in range(n_foods)]+[f'pred_mh_food_{i:02d}' for i in range(n_foods)]
    metadata_cols=['cohort','scenario','seed','split','patient_id','decision_index','method_key','model',
        'logged_food_id','predicted_top1_food_id','predicted_top1_gi','predicted_top1_mh',
        'oracle_best_food_id','top1_accuracy','top3_accuracy','top5_accuracy','top1_regret',
        'oracle_best_gi','oracle_best_mh','oracle_chosen_gi','oracle_chosen_mh',
        'observed_logged_gi','observed_logged_mh']
    header=metadata_cols+prediction_cols
    cohorts=[f'{scenario}_{seed}' for scenario in ('no_predictive','weak','moderate') for seed in range(303101,303116)]
    total=0
    for ci,cohort in enumerate(cohorts,1):
        scenario,seed_text=cohort.rsplit('_',1); seed=int(seed_text)
        folder=DATA/cohort
        manifest=json.loads((folder/'manifest.json').read_text())
        with np.load(folder/'observed.npz') as z:
            raw=np.asarray(z['raw']); actions=np.asarray(z['actions'])
        archive=np.load(RUN/'predictions_all_splits'/f'{cohort}.npz')
        path=pred_dir/f'{cohort}.csv.gz'
        with gzip.open(path,'wt',newline='',compresslevel=6) as f:
            writer=csv.writer(f); writer.writerow(header)
            for split in SPLITS:
                ids=np.asarray(manifest['splits'][split],dtype=int)
                if not np.array_equal(archive[f'{split}_patient_ids'],ids):
                    raise ValueError(f'{cohort}/{split}: prediction patient order mismatch')
                with np.load(folder/'oracle.npz') as z:
                    truth_channels=np.asarray(z['means'][ids],dtype=np.float32)
                truth=.5*(truth_channels[...,0]+truth_channels[...,1])
                oracle_best=truth.argmin(axis=-1)
                oracle_best_burden=np.take_along_axis(truth,oracle_best[...,None],axis=-1)[...,0]
                observed=raw[ids,1:,-2:]
                logged=actions[ids,1:]
                for method in METHODS:
                    pred=np.asarray(archive[f'{split}__{method}'],dtype=np.float32)
                    if pred.shape != (*truth.shape,2):
                        raise ValueError(f'{cohort}/{split}/{method}: unexpected shape {pred.shape}')
                    predicted_burden=.5*(pred[...,0]+pred[...,1])
                    order=np.argsort(predicted_burden,axis=-1)
                    chosen=order[...,0]
                    chosen_truth=np.take_along_axis(truth,chosen[...,None],axis=-1)[...,0]
                    chosen_pred=np.take_along_axis(pred,np.broadcast_to(chosen[...,None,None],(*chosen.shape,1,2)),axis=-2)[...,0,:]
                    hit=(chosen_truth<=oracle_best_burden+1e-8)
                    top3=np.any(order[...,:3]==oracle_best[...,None],axis=-1)
                    top5=np.any(order[...,:5]==oracle_best[...,None],axis=-1)
                    for pi,patient_id in enumerate(ids):
                        for t in range(truth.shape[1]):
                            gi=[f'{v:.7g}' for v in pred[pi,t,:,0]]
                            mh=[f'{v:.7g}' for v in pred[pi,t,:,1]]
                            best_id=int(oracle_best[pi,t]); choice=int(chosen[pi,t])
                            row=[cohort,scenario,seed,split,int(patient_id),t+1,method,LABELS[method],
                                int(logged[pi,t]),choice,f'{chosen_pred[pi,t,0]:.7g}',f'{chosen_pred[pi,t,1]:.7g}',
                                best_id,int(hit[pi,t]),int(top3[pi,t]),int(top5[pi,t]),
                                f'{chosen_truth[pi,t]-oracle_best_burden[pi,t]:.7g}',
                                f'{truth_channels[pi,t,best_id,0]:.7g}',f'{truth_channels[pi,t,best_id,1]:.7g}',
                                f'{truth_channels[pi,t,choice,0]:.7g}',f'{truth_channels[pi,t,choice,1]:.7g}',
                                f'{observed[pi,t,0]:.7g}',f'{observed[pi,t,1]:.7g}']+gi+mh
                            writer.writerow(row); total+=1
        archive.close()
        print(f'WROTE {ci}/{len(cohorts)} {path.name}',flush=True)
    readme_lines=['# DIGEST figures and seed-303 per-decision predictions','',
        'This export combines a copy of the DIGEST figure bundle with the complete frozen per-decision predictions for the seed-303, 1,000-patient v5 cohorts. Predictions were not refit during export.','',
        f'Figure copy: `figures/DIGEST_Figures/`.','',
        f'CSV folder: `per_decision_predictions/` ({len(cohorts)} cohort files, {total:,} patient-time-method rows total). Each `.csv.gz` is a gzip-compressed CSV with one row per patient, transition, split, and method. It includes all 36 menu foods’ predicted GI and MH outcomes in wide columns, plus predicted choice/ranking metrics, oracle-best and chosen oracle values, observed logged outcomes, and patient/cohort identifiers.','',
        '`food_id_map.csv` maps the zero-based food indices in prediction columns to food IDs and names. `decision_index` is 1–29, corresponding to the transition from raw time index t−1 to t. Predictions use the model’s 0.5/0.5 GI/MH score for selected food and ranking metrics; the original GI and MH candidate predictions are preserved separately.','',
        'The robustness figure’s uncertainty stratum is cross-method candidate-score disagreement, a proxy rather than calibrated predictive uncertainty.']
    (OUT/'README.md').write_text('\n'.join(readme_lines)+'\n')
    print(f'COMPLETE {OUT} rows={total:,}',flush=True)

if __name__=='__main__': main()
