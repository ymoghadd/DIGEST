#!/usr/bin/env python3
"""Factual-only ablation study of the official Selected 2D architecture.

All ablation variants preserve the saved patient splits and use validation
factual probability MSE for selection. Test oracle outcomes are opened only
after all recommendations are frozen. The new cohort batch is independent of
the previously examined 202701--202715 seeds.
"""
from __future__ import annotations

import csv, hashlib, json, sys, time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"comparisons/food_recommendation_augmented"))
sys.path.insert(0,str(ROOT/"scripts"))
from digest.synthetic import selected2d
from digest.synthetic.serving_scaled_v4_simulator import Simulator
from generate_selected2d_confirmatory_v4 import generate, SOURCE_SEEDS
from run_g_transformer_multistep_comparison import latent_patients, vectorized_oracle_rollout, HORIZON

BASE=ROOT/"comparisons/food_recommendation_augmented"
DATA=BASE/"dataset_selected2d_ablation_v4_fresh"
OUT=BASE/"results_selected2d_ablation_v4_fresh"
TEMPLATES=ROOT/"scripts/data/selected2d_confirmatory_v4/templates"
SCENARIOS=("no_predictive","weak","moderate")
SEEDS=tuple(range(202801,202816))
RIDGE_PERSONALIZATION_GRID=(0.01,0.1,1.0,10.0,100.0)
POPULATION_RIDGES=(10.0,100.0)
PATIENT_PRIOR_MULTIPLIERS=(1.0,50.0)
FULL_TUNING_GRID=tuple((0.7,r,p) for r in POPULATION_RIDGES for p in PATIENT_PRIOR_MULTIPLIERS)
ORACLE_PATHS=256
METHODS=("full","no_ekf","no_menu_centering","no_exposure_memory","linear_food_only",
 "no_food_state_interactions","ekf_1_direction","ekf_2_directions","ekf_3_directions",
 "ridge_personalization","no_baseline_history","no_personalized_food_response")
LABELS={"full":"Selected 2D (full)","no_ekf":"No patient EKF","no_menu_centering":"No menu centering",
 "no_exposure_memory":"No exposure memory","linear_food_only":"Linear food effects",
 "no_food_state_interactions":"No food × state interactions","ekf_1_direction":"EKF: 1 direction",
 "ekf_2_directions":"EKF: 2 directions","ekf_3_directions":"EKF: 3 directions",
 "ridge_personalization":"Ridge personalization","no_baseline_history":"No baseline/history",
 "no_personalized_food_response":"No personalized food response"}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_data(key):
    folder=DATA/key; manifest=json.loads((folder/"manifest.json").read_text())
    with np.load(folder/"observed.npz") as z: raw,ctx,act=(z[k] for k in ("raw","contexts","actions"))
    return folder,manifest,raw,ctx,act

def response_basis(response,k):
    if k>=response.shape[1]: return response.copy()
    _,_,vt=np.linalg.svd(response-response.mean(0),full_matrices=False)
    return (response-response.mean(0))@vt[:k].T

def factual_mse(pred,raw,actions,ids):
    logged=actions[ids,1:pred.shape[1]+1]
    actual=raw[ids,1:pred.shape[1]+1,-2:]
    factual=pred[np.arange(len(ids))[:,None],np.arange(pred.shape[1])[None,:],logged]
    return float(np.mean((factual-actual)**2))

def predict_population(raw,ctx,actions,ids,model,doses,families,response):
    """No patient parameter filtering; use the currently observed symptom state."""
    out=np.empty((len(ids),raw.shape[1]-1,len(doses),2))
    options=model.get("design_options",{})
    for i,p in enumerate(ids):
        exposure=np.zeros(6); drivers=ctx[p,0,-20:][list(selected2d.BASELINE_DRIVER_INDICES)]
        for t in range(raw.shape[1]-1):
            mean,feat=selected2d.action_centered_catalog_transition(
                selected2d.logit(raw[p,t,-2:]),exposure,float(ctx[p,t,0]),drivers,
                model,doses,families,menu_center=not options.get("no_menu_centering",False),
                feature_ablation=options)
            var=(feat**2)@model["coefficient_variance"]
            var+=model["process_variance"]+model["observation_variance"]
            out[i,t]=selected2d.expected_sigmoid(mean,var)
            food=selected2d.transition_action(actions,p,t)
            if not options.get("no_exposure_memory",False):
                e=np.r_[raw[p,t,-2:]-0.5,doses[food]]
                exposure[:6]=model["decay"]*exposure[:6]+(1-model["decay"])*e
    return out

def predict_ridge(raw,ctx,actions,ids,model,doses,families,response,alpha):
    """Prefix-only per-patient ridge on factual logit residuals."""
    out=np.empty((len(ids),raw.shape[1]-1,len(doses),2)); options=model.get("design_options",{})
    for i,p in enumerate(ids):
        exposure=np.zeros(6); drivers=ctx[p,0,-20:][list(selected2d.BASELINE_DRIVER_INDICES)]
        pop=[]; variances=[]; logged=[]; residual=[]
        for t in range(raw.shape[1]-1):
            mean,feat=selected2d.action_centered_catalog_transition(
                selected2d.logit(raw[p,t,-2:]),exposure,float(ctx[p,t,0]),drivers,
                model,doses,families,menu_center=not options.get("no_menu_centering",False),
                feature_ablation=options)
            var=(feat**2)@model["coefficient_variance"]+model["process_variance"]+model["observation_variance"]
            pop.append(mean);variances.append(var)
            food=selected2d.transition_action(actions,p,t)
            logged.append(food)
            if not options.get("no_exposure_memory",False):
                e=np.r_[raw[p,t,-2:]-0.5,doses[food]]
                exposure[:6]=model["decay"]*exposure[:6]+(1-model["decay"])*e
            residual.append(selected2d.logit(raw[p,t+1,-2:])-mean[food])
        for t in range(len(pop)):
            if t:
                X=response[np.asarray(logged[:t])]
                R=np.asarray(residual[:t])
                gram=X.T@X+float(alpha)*np.eye(X.shape[1])
                theta=np.linalg.solve(gram,X.T@R)
            else: theta=np.zeros((response.shape[1],2))
            lin=np.asarray(pop[t])+response@theta
            out[i,t]=selected2d.expected_sigmoid(lin,np.asarray(variances[t]))
    return out

def get_spec(method):
    opt={}
    k=5
    if method=="no_menu_centering": opt["no_menu_centering"]=True
    elif method=="no_exposure_memory": opt["no_exposure_memory"]=True
    elif method=="linear_food_only": opt["linear_food_only"]=True
    elif method=="no_food_state_interactions": opt["no_food_state_interactions"]=True
    elif method=="no_baseline_history": opt["no_baseline_history"]=True
    elif method=="ekf_1_direction": k=1
    elif method=="ekf_2_directions": k=2
    elif method=="ekf_3_directions": k=3
    return opt,k

def ensure_fresh_data(catalog):
    DATA.mkdir(parents=True,exist_ok=True)
    for si,scenario in enumerate(SCENARIOS):
        for j,seed in enumerate(SEEDS):
            folder=DATA/f"{scenario}_{seed}"
            if not folder.exists():
                generate(seed,SOURCE_SEEDS[j%len(SOURCE_SEEDS)],scenario,catalog,DATA)
                print("GENERATED",scenario,seed,flush=True)

def verify_switches(catalog,doses,families,response_full):
    """Audit dimensions, menu centering, masks, and official-default parity."""
    OUT.mkdir(parents=True,exist_ok=True)
    checks={}
    freq,phase=selected2d.fixed_fourier()
    args=dict(x=np.array([.2,-.3]),exposure=np.array([.1,-.1,.2,-.2,.3,-.3]),
      context=.25,drivers=np.array([.2,.4,.6,.8]),doses=doses,families=families,
      frequency=freq,phase=phase)
    full=np.stack([selected2d.action_centered_feature(food=f,**args) for f in range(len(doses))])
    uncentered=np.stack([selected2d.action_centered_feature(food=f,menu_center=False,**args) for f in range(len(doses))])
    checks["menu_centering"]={"same_dimensions":bool(full.shape==uncentered.shape),
      "centered_menu_mean_max_abs":float(np.max(np.abs(full[:,17:].mean(0)))),
      "uncentered_matches_raw_candidate_features":bool(np.allclose(uncentered[:,17:],np.stack([
        selected2d.feature(args["x"],args["exposure"],f,args["context"],args["drivers"],doses,families,freq,phase,"structured")[17:]
        for f in range(len(doses))]))) }
    assert checks["menu_centering"]["same_dimensions"] and checks["menu_centering"]["centered_menu_mean_max_abs"]<1e-10 and checks["menu_centering"]["uncentered_matches_raw_candidate_features"]
    keep={
      "linear_food_only":selected2d._action_centered_keep_mask(109,17,6,{"linear_food_only":True}),
      "no_food_state_interactions":selected2d._action_centered_keep_mask(109,17,6,{"no_food_state_interactions":True}),
      "no_baseline_history":selected2d._action_centered_keep_mask(109,17,6,{"no_baseline_history":True})}
    checks["feature_masks"]={k:{"same_dimensions":bool(len(v)==109),"retained_columns":int(v.sum())} for k,v in keep.items()}
    assert keep["linear_food_only"].sum()==27 and keep["no_baseline_history"].sum()==93
    assert not keep["no_food_state_interactions"][17+22:17+30].any() and not keep["no_food_state_interactions"][17+76:17+88].any()
    checks["exposure_memory"]={"exposure_state_columns":list(range(7,13)),"no_memory_update":"exposure recursion is bypassed in both fitting design and filtering"}
    checks["personalization"]={"no_ekf":"prediction uses observed current state, zero patient food effect, and no posterior update",
      "no_personalized_food_response":"official EKF state filtering retained; patient response matrix set identically to zero",
      "ridge_personalization":"patient effects are ridge-fitted from transitions strictly before each scored transition"}
    checks["reduced_directions"]={str(k):int(response_basis(response_full,k).shape[1]) for k in (1,2,3,5)}
    assert checks["reduced_directions"]=={"1":1,"2":2,"3":3,"5":5}
    # Reproduce the saved official Selected 2D prediction on an examined cohort
    # without opening its oracle file; this guards the no-option code path.
    old=BASE/"dataset_serving_scaled_v4_selected2d_confirmatory"; out_old=BASE/"results_selected2d_confirmatory_v4"/"single_step_results"
    key="no_predictive_202701";manifest=json.loads((old/key/"manifest.json").read_text())
    with np.load(old/key/"observed.npz") as z: raw,ctx,actions=(z[k] for k in ("raw","contexts","actions"))
    tr=np.asarray(manifest["splits"]["train"],int);te=np.asarray(manifest["splits"]["test"],int)
    x_mem,_,_=selected2d.factual_design(raw,ctx,actions,tr[:1],.7,doses,families,freq,phase,
      use_fourier="structured_action_centered",design_options={"no_exposure_memory":True})
    x_nobase,_,_=selected2d.factual_design(raw,ctx,actions,tr[:1],.7,doses,families,freq,phase,
      use_fourier="structured_action_centered",design_options={"no_baseline_history":True})
    x_linear,_,_=selected2d.factual_design(raw,ctx,actions,tr[:1],.7,doses,families,freq,phase,
      use_fourier="structured_action_centered",design_options={"linear_food_only":True})
    x_noint,_,_=selected2d.factual_design(raw,ctx,actions,tr[:1],.7,doses,families,freq,phase,
      use_fourier="structured_action_centered",design_options={"no_food_state_interactions":True})
    assert x_mem.shape[1]==109 and np.allclose(x_mem[:,7:13],0) and np.allclose(x_mem[:,47:55],0)
    assert np.allclose(x_nobase[:,1:17],0)
    assert np.allclose(x_linear[:,17+4:17+16],0) and np.allclose(x_linear[:,17+22:],0)
    assert np.allclose(x_noint[:,17+22:17+30],0) and np.allclose(x_noint[:,17+76:17+92],0)
    checks["factual_design_component_checks"]={"same_width":109,"no_memory_columns_zero":True,
      "no_baseline_history_common_terms_zero":True,"linear_model_only_dose_and_family_terms_nonzero":True,
      "food_state_interaction_blocks_zero":True}
    frozen=json.loads((out_old/"frozen_selection.json").read_text())["selected_by_cohort"][key]["selected2d"]
    model=selected2d.fit(raw,ctx,actions,tr,frozen["decay"],frozen["ridge"],doses,families,response_full,
      use_fourier="structured_action_centered",rolling_history_window=0)
    model["patient_prior_variance"]*=frozen["patient_prior_multiplier"]
    pred,_=selected2d.predict(raw,ctx,actions,te,model,doses,families,response_full)
    with np.load(out_old/key/"test_predictions_unscored.npz") as z: saved=z["selected2d"]
    maxdiff=float(np.max(np.abs(pred-saved)))
    checks["official_default_prediction_parity"]={"cohort":key,"max_abs_difference":maxdiff,"oracle_read":False}
    if maxdiff>1e-10: raise AssertionError(f"Official Selected 2D default changed: max diff {maxdiff}")
    (OUT/"ablation_switch_audit.json").write_text(json.dumps(checks,indent=2)+"\n")

def fit_one_cohort(scenario,seed,doses,families,response_full,cohort_set):
    key=f"{scenario}_{seed}"; _,manifest,raw,ctx,actions=load_data(key)
    if sha(DATA/key/"observed.npz")!=manifest["observed_sha256"]: raise ValueError(f"Data hash mismatch: {key}")
    cached_pred=OUT/f"{key}_predictions_unscored.npz";cached_fit=OUT/f"{key}_fit.json"
    if cached_pred.exists() and cached_fit.exists():
      cached=json.loads(cached_fit.read_text())
      if cached.get("observed_sha256")==manifest["observed_sha256"] and cached.get("prediction_sha256")==sha(cached_pred):
        return key,cached["selected_by_method"]
    tr=np.asarray(manifest["splits"]["train"],int);va=np.asarray(manifest["splits"]["validation"],int);te=np.asarray(manifest["splits"]["test"],int)
    rows_by_method={}
    if cohort_set=="exploratory":
      oldfreeze=json.loads((BASE/"results_selected2d_confirmatory_v4/single_step_results/frozen_selection.json").read_text())
      full_cfg=oldfreeze["selected_by_cohort"][key]["selected2d"]
      with np.load(BASE/"results_selected2d_confirmatory_v4"/"single_step_results"/key/"test_predictions_unscored.npz") as z: rows_by_method["full"]=z["selected2d"]
      full_val_loss=float(full_cfg["validation_factual_mse"]);full_grid=[full_cfg]
    else:
      full_candidates=[]
      for decay,ridge,prior_mult in FULL_TUNING_GRID:
        m=selected2d.fit(raw,ctx,actions,tr,decay,ridge,doses,families,response_full,
          use_fourier="structured_action_centered",rolling_history_window=0)
        m["patient_prior_variance"]*=prior_mult
        vp,_=selected2d.predict(raw,ctx,actions,va,m,doses,families,response_full)
        full_candidates.append((factual_mse(vp,raw,actions,va),decay,ridge,prior_mult,m))
      full_val_loss,decay,ridge,prior_mult,full_model=min(full_candidates,key=lambda x:x[0])
      full_cfg={"decay":decay,"ridge":ridge,"patient_prior_multiplier":prior_mult,"validation_factual_mse":full_val_loss}
      full_grid=[{"decay":d,"ridge":r,"patient_prior_multiplier":p,"validation_factual_mse":v} for v,d,r,p,_ in full_candidates]
      fp,_=selected2d.predict(raw,ctx,actions,te,full_model,doses,families,response_full);rows_by_method["full"]=fp
    base_decay=float(full_cfg["decay"]);base_ridge=float(full_cfg["ridge"]);base_prior=float(full_cfg["patient_prior_multiplier"])
    result={"full":{"selected":full_cfg,"validation_grid":full_grid,"validation_mse":full_val_loss,
      "direction_count":5,"design_options":{},"population_coefficients":218}}
    for method in METHODS:
      if method=="full":continue
      design_opt,k=get_spec(method);resp=response_basis(response_full,k)
      model=selected2d.fit(raw,ctx,actions,tr,base_decay,base_ridge,doses,families,resp,
        use_fourier="structured_action_centered",rolling_history_window=0,design_options=design_opt)
      model["patient_prior_variance"]*=base_prior
      extra={}
      if method=="no_ekf":
        vp=predict_population(raw,ctx,actions,va,model,doses,families,resp)
        test_pred=predict_population(raw,ctx,actions,te,model,doses,families,resp)
      elif method=="ridge_personalization":
        candidates=[]
        for alpha in RIDGE_PERSONALIZATION_GRID:
          pp=predict_ridge(raw,ctx,actions,va,model,doses,families,resp,alpha)
          candidates.append((factual_mse(pp,raw,actions,va),alpha,pp))
        loss,alpha,vp=min(candidates,key=lambda q:q[0]);extra={"ridge_alpha":alpha,
          "alpha_grid_mse":[{"alpha":a,"validation_factual_mse":v} for v,a,_ in candidates]}
        test_pred=predict_ridge(raw,ctx,actions,te,model,doses,families,resp,alpha)
      else:
        p_response=np.zeros_like(resp) if method=="no_personalized_food_response" else resp
        vp,_=selected2d.predict(raw,ctx,actions,va,model,doses,families,p_response)
        test_pred,_=selected2d.predict(raw,ctx,actions,te,model,doses,families,p_response)
      loss=factual_mse(vp,raw,actions,va)
      rows_by_method[method]=test_pred
      result[method]={"selected":{"decay":base_decay,"ridge":base_ridge,"patient_prior_multiplier":base_prior,**extra},
        "validation_mse":loss,"inherited_full_validation_setting":True,
        "direction_count":resp.shape[1],"design_options":design_opt,"population_coefficients":int(model["weights"].size)}
    archive=OUT/f"{key}_predictions_unscored.npz"
    np.savez_compressed(archive,patient_ids=te,**rows_by_method)
    metadata={"selected_by_method":result,"prediction_sha256":sha(archive),"observed_sha256":manifest["observed_sha256"],"test_oracle_scored":False}
    (OUT/f"{key}_fit.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return key,result

def main():
    global DATA,OUT,SEEDS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-set",choices=("exploratory","fresh"),default="fresh",
      help="Use the already examined 202701-202715 cohorts, or the independent 202801-202815 batch.")
    args=parser.parse_args()
    if args.cohort_set=="exploratory":
      DATA=BASE/"dataset_serving_scaled_v4_selected2d_confirmatory"
      OUT=BASE/"results_selected2d_ablation_v4_exploratory"
      SEEDS=tuple(range(202701,202716))
    else:
      DATA=BASE/"dataset_selected2d_ablation_v4_fresh"
      OUT=BASE/"results_selected2d_ablation_v4_fresh"
      SEEDS=tuple(range(202801,202816))
    OUT.mkdir(parents=True,exist_ok=True)
    catalog=json.loads((ROOT/"scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    doses,families,response_full=selected2d.catalog_features(catalog)
    verify_switches(catalog,doses,families,response_full)
    if args.cohort_set=="fresh": ensure_fresh_data(catalog)
    protocol={"benchmark":"Serving-scaled v4 Selected 2D ablation",
      "cohort_set":args.cohort_set,
      "evidence_status":"Exploratory: previously examined cohorts." if args.cohort_set=="exploratory" else "Independent confirmation: fresh seeds not used by earlier model comparisons.",
      "seeds":list(SEEDS),"scenarios":list(SCENARIOS),"source_template_seed_by_cohort_seed":{str(s):SOURCE_SEEDS[i%3] for i,s in enumerate(SEEDS)},
      "split":"Manifest-defined 70/15/15 patient-disjoint split; identical patient IDs for every ablation in a cohort.",
      "full_model":"The official digest.synthetic.selected2d Selected 2D action-centered transition with exposure memory and five patient-response directions; no separate innovation AR(1) correction.",
      "selection":"For each cohort, the full model's decay/ridge/prior setting is selected using factual validation MSE only (reused from the frozen official run in the exploratory batch; selected from the declared compact grid in the fresh batch). Each ablation changes one component and inherits those validation-selected settings, controlling regularization. Ridge alpha is selected by factual validation MSE. No oracle outcome is accessed before predictions are frozen.",
      "tuning_grid":"Full model grid: decay fixed at 0.7 (previously selected in all 45 development cohorts), ridge precision in {10,100}, patient-prior multiplier in {1,50}. Ablations inherit the full-model setting. Ridge-personalization alpha in {0.01,0.1,1,10,100}.",
      "patient_directions":"Reduced variants use the top k PCA directions of the fixed standardized five-column food-response catalog; population food features are unchanged.",
      "one_step":"Choose the food minimizing the predicted mean joint GI/MH next-state burden; score against simulator one-step expected outcomes.",
      "five_step":"Score the same first-food recommendation against the shared candidate-now / four-step uniform-random continuation simulator utility. The ablation model is not trained on or tuned to oracle five-step utilities.",
      "oracle":"All test predictions for all ablations are saved and hashed before any test oracle file is opened.",
      "intervals":"Paired bootstrap over simulator seed blocks (three scenarios combined within seed); scenario-specific descriptive scores; prefix-length curves use transitions grouped by factual prefix count.",
      "interpretation":"202701-202715 are exploratory because prior comparisons have already accessed them. The 202801-202815 batch is reserved for independent confirmation after the ablation specification is frozen.",
      "oracle_paths":ORACLE_PATHS}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    selection={}
    # Fit independent cohorts in separate processes. The worker writes each
    # cohort's unscored predictions and fit metadata atomically enough to resume.
    jobs=[(scenario,seed,doses,families,response_full,args.cohort_set)
          for scenario in SCENARIOS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as pool:
      futures=[pool.submit(fit_one_cohort,*job) for job in jobs]
      for future in as_completed(futures):
        key,result=future.result()
        selection[key]=result
        print("FROZEN_ABLATIONS",key,flush=True)
    freeze={"test_oracle_scored":False,"protocol_sha256":sha(OUT/"protocol.json"),"selected_by_cohort":selection,
      "observed_sha256":{f"{s}_{seed}":json.loads((DATA/f"{s}_{seed}"/"manifest.json").read_text())["observed_sha256"] for s in SCENARIOS for seed in SEEDS},
      "prediction_sha256":{p.stem.replace("_predictions_unscored",""):sha(p) for p in OUT.glob("*_predictions_unscored.npz")}}
    (OUT/"frozen_selection.json").write_text(json.dumps(freeze,indent=2)+"\n")
    # From this point onward test oracle data are read only for scoring.
    scores={m:{} for m in METHODS}; prefix_records=[]; cohort_records=[]; oracle_precision=[]
    cat_sim=json.loads((ROOT/"scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    for scenario in SCENARIOS:
      for j,seed in enumerate(SEEDS):
        key=f"{scenario}_{seed}";folder=DATA/key
        _,manifest,raw,ctx,actions=load_data(key)
        with np.load(OUT/f"{key}_predictions_unscored.npz") as _pred_file:
          te=_pred_file["patient_ids"]
        scored_utility_path=OUT/f"{key}_oracle_utilities_scored.npz"
        if scored_utility_path.exists():
          with np.load(scored_utility_path) as z:
            one_burden=z["one_step"];multi=z["five_step"]
        else:
          with np.load(folder/"oracle.npz") as z: one_oracle=z["means"][te]; memories=z["memories"]
          multi=np.zeros((len(te),raw.shape[1]-1,len(doses)),dtype=np.float32)
          patients,_=latent_patients(seed,scenario,json.loads((folder/"manifest.json").read_text())["source_seed"],cat_sim)
          sim=Simulator(seed,cat_sim,alignment=0.0)
          for pi,p in enumerate(te):
            for t in range(raw.shape[1]-1):
              rng=np.random.default_rng(seed*2000003+int(p)*2017+t*53+91)
              multi[pi,t]=vectorized_oracle_rollout(sim,patients[int(p)],raw[p,t,-2:],ctx[p,t,0],memories[p,t],rng,ORACLE_PATHS)
          one_burden=one_oracle.mean(-1)
        one_best=one_burden.argmin(-1);multi_best=multi.argmin(-1);multi_min=multi.min(-1)
        with np.load(OUT/f"{key}_predictions_unscored.npz") as archive:
          frozen_predictions={method:archive[method] for method in METHODS}
        for method in METHODS:
          pred=frozen_predictions[method]; risk=pred.mean(-1);choice=risk.argmin(-1)
          h1=choice==one_best; r1=np.take_along_axis(one_burden,choice[...,None],-1)[...,0]-one_burden.min(-1)
          h5=choice==multi_best;r5=np.take_along_axis(multi,choice[...,None],-1)[...,0]-multi_min
          logged=actions[te,1:pred.shape[1]+1]
          actual=raw[te,1:pred.shape[1]+1,-2:]
          factual=pred[np.arange(len(te))[:,None],np.arange(pred.shape[1])[None,:],logged]
          mse=((factual-actual)**2).mean(axis=(1,2))
          scores[method][key]=np.c_[h1.mean(1),r1.mean(1),h5.mean(1),r5.mean(1),mse]
          for t in range(pred.shape[1]):
            prefix_records.append({"cohort":key,"scenario":scenario,"method":method,"prefix_transitions":t,
              "one_step_agreement":float(h1[:,t].mean()),"one_step_regret":float(r1[:,t].mean()),
              "five_step_agreement":float(h5[:,t].mean()),"five_step_regret":float(r5[:,t].mean()),
              "factual_mse":float(np.mean((factual[:,t]-actual[:,t])**2))})
          cohort_records.append({"cohort":key,"scenario":scenario,"method":method,
            "one_step_agreement":float(h1.mean()),"one_step_regret":float(r1.mean()),
            "five_step_agreement":float(h5.mean()),"five_step_regret":float(r5.mean()),"factual_mse":float(((factual-actual)**2).mean())})
        if not scored_utility_path.exists():
          np.savez_compressed(scored_utility_path,patient_ids=te,one_step=one_burden,five_step=multi)
        print("SCORED_ABLATIONS",key,flush=True)
    report=build_report(scores,cohort_records,prefix_records,freeze)
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    for filename,rows in (("cohort_metrics.csv",cohort_records),("prefix_metrics.csv",prefix_records)):
      with (OUT/filename).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    make_charts(report,OUT)
    freeze["test_oracle_scored"]=True;(OUT/"frozen_selection.json").write_text(json.dumps(freeze,indent=2)+"\n")
    report["frozen_selection_sha256"]=sha(OUT/"frozen_selection.json")
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    (OUT/"scoring_complete.json").write_text(json.dumps({"cohorts_scored":len(cohort_records)//len(METHODS),"methods":list(METHODS),"frozen_selection_sha256":report["frozen_selection_sha256"]},indent=2)+"\n")
    print(json.dumps(report["aggregate"],indent=2),flush=True)

def build_report(scores,cohort_records,prefix_records,freeze):
    rng=np.random.default_rng(20261019);metrics=("one_step_agreement","one_step_regret","five_step_agreement","five_step_regret","factual_mse")
    report={"protocol":json.loads((OUT/"protocol.json").read_text()),"frozen_selection_sha256":sha(OUT/"frozen_selection.json"),
      "aggregate":{},"by_scenario":{},"paired_seed_cluster_vs_full":{},"prefix_by_length":{},"prefix_records":prefix_records,"per_cohort":cohort_records}
    for m in METHODS:
      a=np.concatenate(list(scores[m].values())); report["aggregate"][m]={k:float(a[:,i].mean()) for i,k in enumerate(metrics)}
      report["by_scenario"][m]={}
      for sc in SCENARIOS:
        rows=[scores[m][f"{sc}_{s}"] for s in SEEDS];q=np.concatenate(rows)
        report["by_scenario"][m][sc]={k:float(q[:,i].mean()) for i,k in enumerate(metrics)}
    for m in METHODS:
      report["prefix_by_length"][m]={}
      for label,lo,hi in (("0",0,1),("1-2",1,3),("3-5",3,6),("6-10",6,11),("11-20",11,21),("21+",21,99)):
        rows=[r for r in prefix_records if r["method"]==m and lo<=r["prefix_transitions"]<hi]
        report["prefix_by_length"][m][label]={k:float(np.mean([r[k] for r in rows])) for k in metrics}
    for m in METHODS:
      if m=="full":continue
      diff=[]
      for seed in SEEDS:
        rows=[]
        for sc in SCENARIOS:
          rows.append(scores[m][f"{sc}_{seed}"]-scores["full"][f"{sc}_{seed}"])
        diff.append(np.concatenate(rows,axis=0).mean(axis=0))
      d=np.asarray(diff);boot=np.asarray([d[rng.integers(len(d),size=len(d))].mean(0) for _ in range(20000)])
      report["paired_seed_cluster_vs_full"][m]={}
      for i,k in enumerate(metrics):report["paired_seed_cluster_vs_full"][m][k]={"mean_difference":float(d[:,i].mean()),"ci95":np.quantile(boot[:,i],[.025,.975]).tolist(),"per_seed":dict(zip(map(str,SEEDS),d[:,i].tolist()))}
    return report

def make_charts(report,out):
    methods=METHODS; x=np.arange(len(methods));
    fig,axs=plt.subplots(1,2,figsize=(17,6))
    for ax,metric,title in ((axs[0],"one_step_agreement","One-step Top-1 agreement"),(axs[1],"five_step_agreement","Five-step Top-1 agreement")):
      vals=[report["aggregate"][m][metric]*100 for m in methods]
      ax.bar(x,vals,color=["#4c78a8" if m=="full" else "#9ecae1" for m in methods]);ax.set_xticks(x,[LABELS[m] for m in methods],rotation=45,ha="right");ax.set_ylabel("Agreement (%)");ax.set_title(title);ax.grid(axis="y",alpha=.25)
    fig.tight_layout();fig.savefig(out/"ablation_agreement.png",dpi=180);fig.savefig(out/"ablation_agreement.svg");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(17,6))
    for ax,metric,title in ((axs[0],"one_step_regret","One-step expected regret"),(axs[1],"five_step_regret","Five-step expected regret")):
      vals=[report["aggregate"][m][metric] for m in methods];ax.bar(x,vals,color=["#4c78a8" if m=="full" else "#f2b6b6" for m in methods]);ax.set_xticks(x,[LABELS[m] for m in methods],rotation=45,ha="right");ax.set_title(title);ax.grid(axis="y",alpha=.25)
    fig.tight_layout();fig.savefig(out/"ablation_regret.png",dpi=180);fig.savefig(out/"ablation_regret.svg");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    for m in METHODS:
      bins=report["prefix_by_length"][m];labels=list(bins);axs[0].plot(labels,[100*bins[k]["one_step_agreement"] for k in labels],marker="o",label=LABELS[m]);axs[1].plot(labels,[bins[k]["factual_mse"] for k in labels],marker="o",label=LABELS[m])
    axs[0].set(ylabel="One-step agreement (%)",xlabel="Factual prefix transitions",title="Adaptation sample efficiency");axs[1].set(ylabel="Factual MSE",xlabel="Factual prefix transitions",title="Forecast error by prefix length")
    for ax in axs:ax.grid(alpha=.25);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/"ablation_prefix_curves.png",dpi=180);fig.savefig(out/"ablation_prefix_curves.svg");plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(17,11));
    scenario_labels=("No Predictive","Weak","Moderate")
    for ax,metric,title in ((axs[0,0],"one_step_agreement","One-step agreement"),
                            (axs[0,1],"five_step_agreement","Five-step agreement"),
                            (axs[1,0],"one_step_regret","One-step expected regret"),
                            (axs[1,1],"five_step_regret","Five-step expected regret")):
      for sc in SCENARIOS:
        scale=100 if "agreement" in metric else 1
        ax.plot([report["by_scenario"][m][sc][metric]*scale for m in methods],marker="o",label=sc.replace("_"," ").title())
      ax.set_xticks(x,[LABELS[m] for m in methods],rotation=45,ha="right")
      ax.set_title(title);ax.grid(alpha=.25)
      if "agreement" in metric:ax.set_ylabel("Agreement (%)")
      else:ax.set_ylabel("Expected burden regret")
      ax.legend(fontsize=8)
    fig.suptitle("Selected 2D ablations by scenario",y=1.01);fig.tight_layout();fig.savefig(out/"ablation_scenarios.png",dpi=180,bbox_inches="tight");fig.savefig(out/"ablation_scenarios.svg",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6));
    vals=[100*report["aggregate"][m]["factual_mse"] for m in methods]
    ax.bar(x,vals,color=["#4c78a8" if m=="full" else "#9ecae1" for m in methods]);
    ax.set_xticks(x,[LABELS[m] for m in methods],rotation=45,ha="right");ax.set_ylabel("Factual MSE × 100");ax.set_title("Held-out factual prediction error");ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(out/"ablation_factual_mse.png",dpi=180);fig.savefig(out/"ablation_factual_mse.svg");plt.close(fig)
    ablations=[m for m in methods if m!="full"]
    fig,axs=plt.subplots(1,2,figsize=(15,7))
    for ax,metric,title,scale in ((axs[0],"one_step_agreement","Paired one-step agreement difference (pp)",100),
                                  (axs[1],"five_step_agreement","Paired five-step agreement difference (pp)",100)):
      means=[];los=[];his=[]
      for m in ablations:
        q=report["paired_seed_cluster_vs_full"][m][metric]
        means.append(scale*q["mean_difference"]);los.append(scale*q["ci95"][0]);his.append(scale*q["ci95"][1])
      y=np.arange(len(ablations));ax.errorbar(means,y,xerr=[np.asarray(means)-los,np.asarray(his)-means],fmt="o",capsize=3,color="#355f8a")
      ax.axvline(0,color="black",ls="--",lw=1);ax.set_yticks(y,[LABELS[m] for m in ablations]);ax.set_xlabel(title);ax.grid(axis="x",alpha=.25)
    fig.suptitle("Paired seed-cluster differences versus full Selected 2D");fig.tight_layout();fig.savefig(out/"ablation_paired_agreement.png",dpi=180);fig.savefig(out/"ablation_paired_agreement.svg");plt.close(fig)

if __name__=="__main__":main()
