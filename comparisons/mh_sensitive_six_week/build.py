"""Build a separate evidence-anchored six-week GI/MH strategy benchmark.

No corrected_v2 source file or model artifact is modified. Trial contrasts,
transport assumptions, and utility are frozen in protocol.json.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'comparisons/New_Dataset_Files/corrected_v2'
SPLITS = ROOT / 'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/with_exposure_descriptors/dataset'
OUT = HERE / 'dataset'
SEEDS = (101, 202, 303)
ARMS = ('usual_care', 'low_fodmap_6w', 'bl_ncc3001_6w')
DAYS = np.arange(1, 43, dtype=float)
GI_WEIGHT, MH_WEIGHT = .6, .4
GI_ENDPOINT = 51.0 / 500.0
BL_HADS_ENDPOINT = 2.0 / 21.0
BL_EXCESS_RESPONSE = 7.0 / 22.0
TOL = 1e-6
GI_ITEMS = ('abdominal_pain', 'bloating', 'constipation', 'diarrhea', 'nausea')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_patients(seed):
    folder = SOURCE if seed == 101 else SOURCE / f'sensitivity/evidence_prior_{seed}'
    manifest = json.loads((SPLITS / f'seed_{seed}/manifest.json').read_text())
    ids = manifest['patient_ids']
    selected = set(ids)
    observed = json.loads((folder / 'observed.json').read_text())['primary']
    boundary = {row['patient_id']: row['observations'][0] for row in observed
                if row['patient_id'] in selected}
    mechanism = {}
    with gzip.open(folder / 'primary_observational_oracle_patient_parameters.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['patient_id'] in selected:
                mechanism[row['patient_id']] = row['mechanism']
    assert selected == set(boundary) == set(mechanism)
    return ids, manifest['splits'], boundary, mechanism


def choose(scores):
    # Arm order in ARMS is the prespecified deterministic tie break.
    return np.argmin(scores, axis=1)


def objective(outcomes, horizon):
    part = outcomes if horizon == 'cumulative_42d' else outcomes[:, :, 35:42]
    return part.mean(axis=2)


def summarize(gi, mh, direct, mediated, indices, mediation):
    g = gi[indices]
    m = mh[indices]
    d = direct[indices]
    med = mediated[indices]
    result = {}
    for horizon in ('cumulative_42d', 'final_week'):
        gb, mb = objective(g, horizon), objective(m, horizon)
        db, medb = objective(d, horizon), objective(med, horizon)
        u = GI_WEIGHT * gb + MH_WEIGHT * mb
        cgi, cmh, cj = choose(gb), choose(mb), choose(u)
        rows = np.arange(len(indices))
        gi_loss = gb[rows, cj] - gb[rows, cgi]
        mh_gain = mb[rows, cgi] - mb[rows, cj]
        changed = (cj != cgi) & (u[rows, cgi] - u[rows, cj] > TOL)
        strict = changed & (gi_loss > TOL) & (mh_gain > TOL)
        # Remove only the direct probiotic path, leaving GI and GI-mediated MH.
        m_no_direct = mb - db
        no_direct_choice = choose(GI_WEIGHT * gb + MH_WEIGHT * m_no_direct)
        # An independent direct MH path remains when mediation is zero.
        m_no_mediation = mb - medb
        no_mediation_choice = choose(GI_WEIGHT * gb + MH_WEIGHT * m_no_mediation)
        result[horizon] = {
            'decisions':len(indices), 'gi_only_choices':np.bincount(cgi,minlength=3).tolist(),
            'mh_only_choices':np.bincount(cmh,minlength=3).tolist(),
            'joint_choices':np.bincount(cj,minlength=3).tolist(),
            'mh_changes_joint_count':int(changed.sum()),
            'mh_changes_joint_pct':float(100*changed.mean()),
            'strict_gi_mh_tradeoffs_count':int(strict.sum()),
            'strict_gi_mh_tradeoffs_pct':float(100*strict.mean()),
            'joint_change_from_gi_tie_count':int((changed & (gi_loss <= TOL)).sum()),
            'changes_removed_without_direct_path':int((changed & (no_direct_choice == cgi)).sum()),
            'changes_remaining_without_mediation':int((changed & (no_mediation_choice != cgi)).sum()),
            'mean_gi_loss_on_strict_tradeoffs':float(gi_loss[strict].mean()) if strict.any() else None,
            'mean_mh_gain_on_strict_tradeoffs':float(mh_gain[strict].mean()) if strict.any() else None,
            'mean_direct_mh_benefit_bl':float(-db[:,2].mean()),
            'mean_mediated_mh_benefit_lfd':float(-medb[:,1].mean()),
            'mean_gi_benefit_lfd':float((gb[:,0]-gb[:,1]).mean()),
            'mediation_coefficient':mediation,
        }
    return result


def generate_seed(seed, protocol):
    ids, splits, boundary, mechanism = load_patients(seed)
    n = len(ids)
    rng = np.random.default_rng(770000 + seed)
    baseline_gi = np.array([np.mean([boundary[pid]['symptoms']['gi'][k] for k in GI_ITEMS]) for pid in ids])
    baseline_hads = np.clip(rng.normal(6.4, 3.5, n), 2., 14.)
    baseline_mh = baseline_hads / 21.
    sensitivity = np.array([mechanism[pid]['response_scale'] * mechanism[pid]['fodmap'] for pid in ids])
    train_mean = float(sensitivity[splits['train']].mean())
    assert train_mean > 0
    # Match the randomized trial's mean 51-point week-four GI contrast on
    # training patients after the [0,1] symptom floor is applied.
    low, high = 0., 1.
    train_ix = np.asarray(splits['train'])
    for _ in range(48):
        mid = (low + high) / 2
        achieved = np.minimum(baseline_gi[train_ix], mid * sensitivity[train_ix]).mean()
        if achieved < GI_ENDPOINT:
            low = mid
        else:
            high = mid
    gi_scale = (low + high) / 2
    assert abs(np.minimum(baseline_gi[train_ix],gi_scale*sensitivity[train_ix]).mean()-GI_ENDPOINT)<1e-10
    # The responder contrast is fixed by the pilot; its patient-level
    # realization and independence from GI response are assumptions.
    bl_responder = rng.random(n) < BL_EXCESS_RESPONSE
    gi_endpoint = gi_scale * sensitivity
    gi_onset = np.minimum(DAYS / 28., 1.)
    bl_onset = np.minimum(DAYS / 42., 1.)
    gi = np.broadcast_to(baseline_gi[:,None,None], (n,3,42)).copy()
    gi[:,1] = np.maximum(0., baseline_gi[:,None] - gi_endpoint[:,None]*gi_onset)
    direct = np.zeros_like(gi)
    direct[:,2] = -(bl_responder[:,None] * BL_HADS_ENDPOINT * bl_onset)
    assigned = rng.integers(0,3,n)
    summaries = {}
    for mediation in (0., .05, .10):
        mediated = mediation * (gi - baseline_gi[:,None,None])
        mh = np.clip(baseline_mh[:,None,None] + direct + mediated, 0., 1.)
        # Keep decomposition exact even if the synthetic HADS floor clips.
        effective_direct = mh - np.clip(baseline_mh[:,None,None] + mediated, 0., 1.)
        effective_mediated = np.clip(baseline_mh[:,None,None] + mediated, 0., 1.) - baseline_mh[:,None,None]
        by_split = {name:summarize(gi,mh,effective_direct,effective_mediated,np.array(ix),mediation)
                    for name,ix in splits.items()}
        summaries[str(mediation)] = {**by_split,
            'all':summarize(gi,mh,effective_direct,effective_mediated,np.arange(n),mediation)}
        if mediation != .05:
            continue
        folder = OUT / f'seed_{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        weekly = np.array([6,13,20,27,34,41])
        factual = np.clip(np.stack([gi[np.arange(n),assigned],mh[np.arange(n),assigned]],axis=-1)[:,weekly],0,1)
        factual[:,:,0] = np.clip(factual[:,:,0]+rng.normal(0,.02,(n,6)),0,1)
        factual[:,:,1] = np.clip(factual[:,:,1]+rng.normal(0,1.5/21,(n,6)),0,1)
        np.savez_compressed(folder/'observed.npz',patient_ids=np.array(ids),assigned_arm=assigned,
                            week=np.arange(1,7),outcomes=factual,
                            baseline_gi=baseline_gi,baseline_hads_d=baseline_hads)
        for name,ix in splits.items():
            ix=np.array(ix)
            np.savez_compressed(folder/f'{name}_oracle.npz',patient_ids=np.array(ids)[ix],
                                gi=gi[ix],mh=mh[ix],direct_mh=effective_direct[ix],
                                mediated_mh=effective_mediated[ix],
                                cumulative_utility=(GI_WEIGHT*gi[ix]+MH_WEIGHT*mh[ix]).mean(axis=2),
                                final_week_utility=(GI_WEIGHT*gi[ix,:,35:]+MH_WEIGHT*mh[ix,:,35:]).mean(axis=2))
        (folder/'manifest.json').write_text(json.dumps({
            'seed':seed,'patient_ids':ids,'splits':splits,'arms':ARMS,'days':42,
            'train_fodmap_sensitivity_mean':train_mean,
            'gi_effect_scale_fit_on_train':gi_scale,
            'source_corrected_v2_manifest_sha256':digest(SPLITS/f'seed_{seed}/manifest.json'),
            'protocol_sha256':digest(HERE/'protocol.json')},indent=2)+'\n')
    return summaries


def main():
    protocol = json.loads((HERE/'protocol.json').read_text())
    assert protocol['horizon_days']==42
    OUT.mkdir(exist_ok=True,parents=True)
    all_results = {str(seed):generate_seed(seed,protocol) for seed in SEEDS}
    (OUT/'oracle_diagnostics.json').write_text(json.dumps(all_results,indent=2)+'\n')
    for mediation in ('0.0','0.05','0.1'):
        for horizon in ('cumulative_42d','final_week'):
            total=sum(all_results[str(s)][mediation]['all'][horizon]['decisions'] for s in SEEDS)
            changed=sum(all_results[str(s)][mediation]['all'][horizon]['mh_changes_joint_count'] for s in SEEDS)
            tradeoffs=sum(all_results[str(s)][mediation]['all'][horizon]['strict_gi_mh_tradeoffs_count'] for s in SEEDS)
            print(f'mediation={mediation} {horizon}: {changed}/{total} MH changes; {tradeoffs} strict tradeoffs')


if __name__=='__main__':
    main()
