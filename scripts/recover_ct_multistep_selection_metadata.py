#!/usr/bin/env python3
"""Recover factual-validation selection metadata for preserved CT rollouts.

Does not alter any rollout utility or read simulator oracle outcomes. It reruns
the exact fit seed/grid on cohorts whose first interrupted pass had saved the
utilities but not its selected-setting metadata, then checks test-prefix
one-step predictions against the preserved archive.
"""
import json,sys,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
import run_causal_transformer_multistep_comparison as ct
from digest.synthetic.causal_transformer import fit_predict
OUT=ct.OUT

def main():
    frozen=json.loads((OUT/'frozen_selection.json').read_text())
    needs=[k for k,v in frozen['cohorts'].items() if v.get('resumed_archive')]
    device='cuda' if torch.cuda.is_available() else 'cpu';rows={}
    for key in needs:
        sc,seed_s=key.rsplit('_',1);seed=int(seed_s);si=ct.SCENARIOS.index(sc)
        _,manifest,raw,ctx,act,_=ct.load(key);sp=manifest['splits'];tr,va,te=(np.asarray(sp[k],int) for k in ('train','validation','test'))
        with np.load(OUT/f'{key}.npz') as z:
            saved=z['one_step_prediction'].copy();ids=z['patient_ids'].copy()
        if not np.array_equal(ids,te):raise ValueError(f'test patient ordering mismatch {key}')
        start=time.perf_counter()
        pred,meta=fit_predict(raw,ctx,act,tr,va,te,ct.GRID,seed+si*100000,max_epochs=100,patience=12,batch_size=64,alpha_max=.01,ema_decay=.99,device=device)
        delta=float(np.max(np.abs(pred-saved)))
        row={'selected_setting':meta['selected_setting'],'selected_epoch':meta['selected_epoch'],'validation_factual_mse':meta['validation_factual_mse'],'parameter_count':meta['parameter_count'],'refit_one_step_max_abs_difference':delta,'prediction_match_at_1e-7':bool(delta<=1e-7),'recovery_seconds':time.perf_counter()-start}
        rows[key]=row
        frozen['cohorts'][key].update(row);frozen['cohorts'][key]['resumed_archive']=False;frozen['cohorts'][key]['selection_metadata_recovered']=True
        print('RECOVERED',key,'max_prediction_diff',delta,'setting',meta['selected_setting'],flush=True)
    (OUT/'selection_metadata_recovery.json').write_text(json.dumps({'method':'Exact factual-only refit with cohort seed, grid, validation split, epoch selection and early-stopping settings from the runner. No oracle data read.','cohorts':rows},indent=2)+'\n')
    (OUT/'frozen_selection.json').write_text(json.dumps(frozen,indent=2)+'\n')
    report=json.loads((OUT/'report.json').read_text());report['frozen_selection_sha256']=ct.digest(OUT/'frozen_selection.json');report['selection_metadata_recovery_sha256']=ct.digest(OUT/'selection_metadata_recovery.json')
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'recovered_count':len(rows),'max_prediction_difference':max((v['refit_one_step_max_abs_difference'] for v in rows.values()),default=0),'all_prediction_matches':all(v['prediction_match_at_1e-7'] for v in rows.values())},indent=2))
if __name__=='__main__':main()
