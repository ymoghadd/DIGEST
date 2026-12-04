#!/usr/bin/env python3
"""Multi-step g-computation adaptation of G-Transformer on saved v4 cohorts.

At each test decision, compare the 12 policies: choose food f now, then follow
the benchmark's uniform-random food policy for four further transitions. The
Transformer estimates the transition distribution and Monte Carlo rolls it
forward. Selected 2D and DoFlow retain their frozen one-step recommendation;
all three first-action choices are scored against the same five-step simulator
utility. This is a benchmark adaptation, not a reproduction of the paper.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import qmc, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "comparisons" / "food_recommendation_augmented"))
from digest.synthetic.g_transformer import fit_predict, GTransformerOneStep
from digest.synthetic.serving_scaled_v4_simulator import Simulator, sigmoid

DATA = ROOT / "comparisons/food_recommendation_augmented/dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS = ROOT / "comparisons/food_recommendation_augmented/results_selected2d_confirmatory_v4/single_step_results"
TEMPLATES = ROOT / "scripts/data/selected2d_confirmatory_v4/templates"
OUT = RESULTS.parent / "multi_step_results" / "g_transformer_multistep"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))
HORIZON, MODEL_PATHS, ORACLE_PATHS = 5, 32, 256
GRID = ({"hidden_dim": 32, "layers": 1, "dropout": 0.1},
        {"hidden_dim": 64, "layers": 2, "dropout": 0.1})


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = (z[k] for k in ("raw", "contexts", "actions"))
    with np.load(folder / "oracle.npz") as z:
        memories = z["memories"]
    return folder, manifest, raw, contexts, actions, memories


def logistic_normal_draw(model, encoded, food, normal_draws):
    loc, log_sd = model.distribution(encoded[:, -1:, :])
    ix = torch.as_tensor(food, dtype=torch.long, device=encoded.device)
    b = torch.arange(len(food), device=encoded.device)
    loc = loc[b, 0, ix]
    sd = log_sd[b, 0, ix].clamp(-4, 1).exp()
    eps = torch.as_tensor(normal_draws, dtype=loc.dtype,
                          device=loc.device)
    return torch.sigmoid(loc + sd * eps).detach().cpu().numpy()


def gcomp_values(model, mean, scale, raw, contexts, actions, patient, test_t,
                 evidence, rng):
    """Expected horizon-average burden for each first action."""
    device = next(model.parameters()).device
    n_foods = evidence.shape[0]
    # Each first-action arm has MODEL_PATHS Monte Carlo trajectories.
    first = np.repeat(np.arange(n_foods), MODEL_PATHS)
    n = len(first)
    history_len = test_t + 1
    state = np.broadcast_to(raw[patient, :history_len, -2:],
                            (n, history_len, 2)).copy()
    ctx = np.broadcast_to(contexts[patient, :history_len],
                          (n, history_len, contexts.shape[-1])).copy()
    incoming = np.broadcast_to(actions[patient, :history_len], (n, history_len)).copy()
    incoming[:, 0] = n_foods
    total = np.zeros(n)
    if MODEL_PATHS & (MODEL_PATHS-1):
        raise ValueError("Randomized Sobol model path count must be a power of two")
    model_sobol = qmc.Sobol(d=4*HORIZON, scramble=True,
                            seed=int(rng.integers(0,2**32-1)))
    uniforms = np.clip(model_sobol.random_base2(int(np.log2(MODEL_PATHS))),1e-8,1-1e-8)
    for h in range(HORIZON):
        # The first intervention is candidate-specific; later foods follow
        # the uniform randomized behavior policy used by the generator.
        u = uniforms[:,4*h:4*h+4]
        food = first.copy() if h == 0 else np.tile(np.minimum((u[:,0]*n_foods).astype(int),n_foods-1),n_foods)
        state_logits = np.log(np.clip(state, 1e-5, 1-1e-5)) - np.log1p(-np.clip(state, 1e-5, 1-1e-5))
        feat = np.concatenate([state_logits, ctx], axis=-1).astype(np.float32)
        feat = (feat - mean) / scale
        x = torch.as_tensor(feat, device=device)
        a = torch.as_tensor(incoming, dtype=torch.long, device=device)
        with torch.no_grad():
            encoded = model.encode(x, a)
        normals = np.tile(norm.ppf(u[:,2:4]), (n_foods,1))
        next_state = logistic_normal_draw(model, encoded, food, normals)
        total += next_state.mean(axis=1)
        # Exogenous future context and food evidence are drawn from their
        # known data-collection laws; phenotype/baseline features persist.
        future_ctx = np.zeros((n, contexts.shape[-1]), dtype=np.float32)
        future_ctx[:, 0] = np.tile(norm.ppf(u[:,1])*.6, n_foods)
        future_ctx[:, 1:1+evidence.shape[1]] = evidence[food]
        future_ctx[:, 1+evidence.shape[1]:] = contexts[patient, test_t, 1+evidence.shape[1]:]
        state = np.concatenate([state, next_state[:, None, :]], axis=1)
        ctx = np.concatenate([ctx, future_ctx[:, None, :]], axis=1)
        incoming = np.concatenate([incoming, food[:, None]], axis=1)
    return total.reshape(n_foods, MODEL_PATHS).mean(axis=1) / HORIZON


def latent_patients(seed, scenario, source_seed, catalog):
    """Recreate hidden patient draws from the public cohort generator RNG."""
    template = np.load(TEMPLATES / f"{scenario}_{source_seed}.npz")
    train_ix = template["train_indices"].astype(int)
    phenotype_all = template["phenotype"]
    gi_all, mh_all = template["baseline_gi"], template["baseline_mh"]
    names = template["feature_names"].tolist()
    rng = np.random.default_rng(seed + 90000)
    sampled = rng.choice(train_ix, 100, replace=True)
    row = {int(ix): j for j, ix in enumerate(train_ix)}
    phenotype = phenotype_all[[row[int(i)] for i in sampled]]
    gi, mh = gi_all[[row[int(i)] for i in sampled]], mh_all[[row[int(i)] for i in sampled]]
    perm = rng.permutation(100)
    idx = {name: i for i, name in enumerate(names)}
    slope = {"no_predictive": 0.0, "weak": 0.35, "moderate": 0.9}[scenario]
    sim = Simulator(seed, catalog, alignment=0.0)
    patients = []
    for p in range(100):
        gl = sum(phenotype[p, idx[n]] - 0.5 for n in ("gi_abdominal_pain", "gi_bloating"))
        ml = sum(phenotype[p, idx[n]] - 0.5 for n in ("mh_depressed_mood", "mh_stress_level"))
        profile = np.ones(len(sim.family_names)); profile[-1] = 0
        patient = {
            "baseline": .25 * np.array([
                np.log(np.clip(gi[p],1e-6,1-1e-6)/(1-np.clip(gi[p],1e-6,1-1e-6))),
                np.log(np.clip(mh[p],1e-6,1-1e-6)/(1-np.clip(mh[p],1e-6,1-1e-6)))
            ]) + rng.normal(0, .15, 2),
            "sensitivity": rng.normal(0, .35, 2) + slope * np.array([gl, ml]),
            "coupling": float(rng.uniform(-.6, .6)),
            "fodmap_sensitivity": float(max(0, .5 + slope*(phenotype[p, idx["gi_abdominal_pain"]]-.5) + rng.normal(0, .45))),
            "fodmap_profile": profile,
        }
        patients.append(patient)
        # Advance the generation RNG exactly as the 30-step simulation does;
        # values need not be computed to recover later patients' latent draws.
        for t in range(30):
            rng.normal(0, .6)
            if t < 29:
                rng.integers(len(sim.doses))
                rng.normal(0, sim.noise)
                rng.normal(0, sim.noise)
    return patients, perm


def vectorized_oracle_rollout(sim, patient, y0, context0, memory0, rng,
                             path_count=ORACLE_PATHS):
    foods_n = len(sim.doses)
    arm_food = np.repeat(np.arange(foods_n), path_count)
    n = len(arm_food)
    previous = np.broadcast_to(y0, (n, 2)).copy()
    memory = np.broadcast_to(memory0, (n, 2)).copy()
    total = np.zeros(n)
    context = np.full(n, context0, dtype=float)
    if path_count & (path_count-1):
        raise ValueError("Randomized Sobol rollout path count must be a power of two")
    sobol_seed = int(rng.integers(0, 2**32-1))
    uniforms = qmc.Sobol(d=4*HORIZON, scramble=True, seed=sobol_seed).random_base2(
        int(np.log2(path_count)))
    for h in range(HORIZON):
        u = np.clip(uniforms[:,4*h:4*h+4],1e-8,1-1e-8)
        food = arm_food if h == 0 else np.tile(np.minimum((u[:,0]*foods_n).astype(int),foods_n-1),foods_n)
        feature = np.c_[sim.doses[food], previous, context, memory]
        angle = np.einsum("hkd,bd->bhk", sim.frequency, feature) + sim.phase[None, :, :]
        nonlinear = (np.sin(angle) * sim.output[None, :, :]).sum(axis=-1)
        dose = sim.doses[food] @ sim.dose_projection.T
        response = np.tanh(nonlinear + patient["sensitivity"][None, :] * dose)
        base = patient["baseline"][None, :] + .55 * (
            np.log(np.clip(previous, .01, .99)) - np.log1p(-np.clip(previous, .01, .99)))
        base += .30 * np.tanh(memory) + .25 * context[:, None] * np.array([1., -1.])[None, :]
        base += response
        base[:, 0] += patient["fodmap_sensitivity"] * (sim.fodmap_vectors[food] @ patient["fodmap_profile"])
        logits = np.clip(base, -5, 5)
        gi_noise = np.tile(norm.ppf(u[:,2])*sim.noise, foods_n)
        mh_noise = np.tile(norm.ppf(u[:,3])*sim.noise, foods_n)
        gi = sigmoid(logits[:, 0] + gi_noise)
        mh = sigmoid(logits[:, 1] + patient["coupling"] * np.tanh(2*(gi-.5)) + mh_noise)
        nxt = np.c_[gi, mh]
        total += nxt.mean(axis=1)
        memory = .65*memory + .35*(previous-.5) + .15*np.tanh(dose)
        previous = nxt
        context = np.tile(norm.ppf(u[:,1])*.6,foods_n)
    return total.reshape(foods_n, path_count).mean(axis=1) / HORIZON


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((ROOT / "scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    evidence = np.asarray(catalog["evidence_features"], dtype=np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frozen = {"test_oracle_scored": False, "cohorts": {}, "protocol": {
        "paper": "Xiong et al., G-Transformer, MLHC/PMLR 2024",
        "adaptation": "Outcome-only conditional transition model plus Monte Carlo g-computation rollout.",
        "decision_estimand": f"Choose one food for the first transition; follow the benchmark's uniform random food policy for the next {HORIZON-1}; minimize mean joint GI/MH burden over {HORIZON} transitions.",
        "predictor_selection": "Training by one-step Gaussian transition likelihood; grid and stopping epoch selected using factual validation probability MSE only.",
        "cohorts": "Same saved patient-disjoint 70/15/15 splits, seeds 202701-202715, all three scenarios.",
        "model_rollout_paths": MODEL_PATHS, "oracle_rollout_paths": ORACLE_PATHS,
        "monte_carlo_variance_reduction": "Randomized Sobol quasi-Monte Carlo; future foods, context draws, and outcome noise are shared across candidate first foods within each rollout replicate.",
        "forecast_covariates": "Future scalar context sampled from the generator Normal(0, 0.6); future randomized food actions sampled uniformly; baseline phenotype held fixed.",
        "comparator_policy": "Frozen Selected 2D and DoFlow one-step recommendations evaluated as first-action policies under the same five-transition oracle estimand; not horizon-trained comparators.",
        "oracle_access": "Simulator-aware diagnostic only; all model recommendations frozen and hashed before test latent parameters or rollout outcomes are reconstructed.",
        "reuse": "Previously examined cohorts reused at the user's request; retrospective, not independent final-test evidence.",
        "limitations": "The published method models a richer time-varying covariate distribution and supports user-specified dynamic regimes. This outcome-only adaptation models two symptom outcomes, uses an independent Gaussian logit head, and evaluates a first-action intervention with randomized continuation. It is not an exact paper reproduction."}}
    (OUT / "protocol.json").write_text(json.dumps(frozen["protocol"], indent=2) + "\n")

    # Train/validate each cohort and freeze its entire multi-step utility array.
    model_predictions = {}
    for si, scenario in enumerate(SCENARIOS):
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions, _ = load(key)
            train = np.asarray(manifest["splits"]["train"], int)
            validation = np.asarray(manifest["splits"]["validation"], int)
            test = np.asarray(manifest["splits"]["test"], int)
            if (len(train), len(validation), len(test)) != (70, 15, 15):
                raise ValueError(f"Unexpected split sizes for {key}")
            start = time.perf_counter()
            factual_prediction, selection = fit_predict(
                raw, contexts, actions, train, validation, test, GRID,
                seed + si * 100000, max_epochs=100, patience=12, batch_size=32,
                learning_rate=1e-3, weight_decay=1e-4, device=device)
            setting = selection["selected_setting"]
            model = GTransformerOneStep(
                input_dim=2+contexts.shape[-1], n_foods=12,
                hidden_dim=setting["hidden_dim"], layers=setting["layers"],
                heads=4, dropout=setting["dropout"], max_steps=raw.shape[1]+HORIZON).to(device)
            model.load_state_dict(selection["state_dict"])
            model.eval()
            mean = np.asarray(selection["input_mean"], dtype=np.float32).reshape(1, 1, -1)
            scale = np.asarray(selection["input_scale"], dtype=np.float32).reshape(1, 1, -1)
            utility = np.zeros((len(test), raw.shape[1]-1, 12), dtype=np.float32)
            for pi, patient in enumerate(test):
                for t in range(raw.shape[1]-1):
                    rng = np.random.default_rng(seed * 1000003 + int(patient)*1009 + t*37 + 17)
                    utility[pi, t] = gcomp_values(
                        model, mean, scale, raw, contexts, actions, int(patient), t,
                        evidence, rng)
            path = OUT / f"{key}.npz"
            np.savez_compressed(path, patient_ids=test, utility=utility,
                                one_step_prediction=factual_prediction)
            frozen["cohorts"][key] = {
                "prediction_path": str(path.relative_to(ROOT)),
                "sha256": digest(path),
                "selected_setting": setting,
                "selected_epoch": selection["selected_epoch"],
                "validation_factual_probability_mse": selection["validation_factual_probability_mse"],
                "parameter_count": selection["parameter_count"],
                "fit_and_rollout_seconds": time.perf_counter()-start,
            }
            model_predictions[key] = (utility, test, raw, contexts, actions)
            print("FROZEN_MULTI", key, "val_mse", round(selection["validation_factual_probability_mse"], 6), flush=True)
    frozen_path = OUT / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen, indent=2) + "\n")

    # Only after every prediction is frozen do we reconstruct the simulator's
    # latent test patients and score the five-step counterfactual estimand.
    scores = {m: {} for m in ("selected2d", "doflow", "g_transformer")}
    records = []
    margins_all = {m: [] for m in scores}
    catalog_sim = json.loads((ROOT / "scripts/data/selected2d_confirmatory_v4/food_catalog.json").read_text())
    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions, memories = load(key)
            utility_model, test, *_ = model_predictions[key]
            cohort_utilities = np.zeros((len(test), raw.shape[1]-1, 12), dtype=np.float32)
            sim = Simulator(seed, catalog_sim, alignment=0.0)
            patient_latents, split_perm = latent_patients(seed, scenario, manifest["source_seed"], catalog_sim)
            if not np.array_equal(split_perm, np.asarray(manifest["splits"]["train"] + manifest["splits"]["validation"] + manifest["splits"]["test"])):
                # Original split arrays preserve their groups, not permutation order;
                # validate membership instead of assuming concatenation order.
                split_union = set(manifest["splits"]["train"] + manifest["splits"]["validation"] + manifest["splits"]["test"])
                if split_union != set(range(100)):
                    raise ValueError(f"Invalid patient split for {key}")
            for i, p in enumerate(test):
                for t in range(raw.shape[1]-1):
                    rng = np.random.default_rng(seed * 2000003 + int(p)*2017 + t*53 + 91)
                    cohort_utilities[i, t] = vectorized_oracle_rollout(
                        sim, patient_latents[int(p)], raw[p, t, -2:], contexts[p, t, 0],
                        memories[p, t], rng)
            with np.load(RESULTS / key / "test_predictions_unscored.npz") as z:
                if not np.array_equal(z["patient_ids"], test):
                    raise ValueError(f"Baseline ordering mismatch in {key}")
                baseline_choices = {
                    "selected2d": z["selected2d"].mean(axis=-1).argmin(axis=-1),
                    "doflow": z["doflow"].mean(axis=-1).argmin(axis=-1),
                }
            choices = {**baseline_choices, "g_transformer": utility_model.argmin(axis=-1)}
            oracle_choice = cohort_utilities.argmin(axis=-1)
            oracle_min = cohort_utilities.min(axis=-1)
            margin = np.partition(cohort_utilities, 1, axis=-1)[..., 1] - oracle_min
            for method, choice in choices.items():
                selected_utility = np.take_along_axis(cohort_utilities, choice[..., None], axis=-1)[..., 0]
                hit = choice == oracle_choice
                per_patient = np.c_[hit.mean(axis=1), (selected_utility-oracle_min).mean(axis=1)]
                scores[method][key] = per_patient
                margins_all[method].extend(zip(margin.ravel(), hit.ravel().astype(float)))
                records.append({"cohort": key, "method": method,
                                "agreement": float(hit.mean()),
                                "cumulative_burden_regret": float((selected_utility-oracle_min).mean()),
                                "n_patients": int(len(test)), "n_decisions": int(hit.size)})
            oracle_path = OUT / f"{key}_oracle_scored.npz"
            np.savez_compressed(oracle_path, patient_ids=test, utility=cohort_utilities)
            print("SCORED_MULTI", key, flush=True)

    rng = np.random.default_rng(78192026)
    report = {"protocol": frozen["protocol"], "frozen_selection_sha256": digest(frozen_path),
              "aggregate": {}, "patient_bootstrap": {}, "seed_cluster_bootstrap": {},
              "paired_seed_differences": {}, "per_cohort": records, "margin_curves": {},
              "runtime": {"mean_fit_and_rollout_seconds": float(np.mean([v["fit_and_rollout_seconds"] for v in frozen["cohorts"].values()]))}}
    for method in scores:
        all_rows = np.concatenate([scores[method][k] for k in scores[method]])
        report["aggregate"][method] = {"agreement": float(all_rows[:,0].mean()), "cumulative_burden_regret": float(all_rows[:,1].mean())}
        boot = np.asarray([all_rows[rng.integers(len(all_rows),size=len(all_rows))].mean(axis=0) for _ in range(10000)])
        report["patient_bootstrap"][method] = {"agreement_ci95": np.quantile(boot[:,0],[.025,.975]).tolist(), "regret_ci95": np.quantile(boot[:,1],[.025,.975]).tolist()}
        pts=[]
        for scenario in SCENARIOS:
            ar=np.concatenate([scores[method][f"{scenario}_{seed}"] for seed in SEEDS])
            pts.append({"scenario":scenario,"agreement":float(ar[:,0].mean()),"cumulative_burden_regret":float(ar[:,1].mean())})
        report.setdefault("by_scenario",{})[method]=pts
    for baseline in ("selected2d","doflow"):
        patient_diff=[]; patient_regret_diff=[]
        seed_diff=[]; seed_regret_diff=[]
        for scenario in SCENARIOS:
            patient_diff.extend([scores["g_transformer"][f"{scenario}_{s}"][:,0]-scores[baseline][f"{scenario}_{s}"][:,0] for s in SEEDS])
            patient_regret_diff.extend([scores["g_transformer"][f"{scenario}_{s}"][:,1]-scores[baseline][f"{scenario}_{s}"][:,1] for s in SEEDS])
        diff=np.concatenate(patient_diff)
        report["paired_patient_difference"]=report.get("paired_patient_difference",{})
        draws=np.asarray([diff[rng.integers(len(diff),size=len(diff))].mean() for _ in range(10000)])
        regret_diff=np.concatenate(patient_regret_diff)
        regret_draws=np.asarray([regret_diff[rng.integers(len(regret_diff),size=len(regret_diff))].mean() for _ in range(10000)])
        report["paired_patient_difference"][f"g_transformer_minus_{baseline}"]={
            "mean_agreement_difference":float(diff.mean()),"agreement_ci95":np.quantile(draws,[.025,.975]).tolist(),
            "mean_cumulative_regret_difference":float(regret_diff.mean()),"regret_ci95":np.quantile(regret_draws,[.025,.975]).tolist()}
        for s in SEEDS:
            vals=[]
            for scenario in SCENARIOS:
                key=f"{scenario}_{s}"
                vals.extend(scores["g_transformer"][key][:,0]-scores[baseline][key][:,0])
            seed_diff.append(float(np.mean(vals)))
            vals=[]
            for scenario in SCENARIOS:
                key=f"{scenario}_{s}"
                vals.extend(scores["g_transformer"][key][:,1]-scores[baseline][key][:,1])
            seed_regret_diff.append(float(np.mean(vals)))
        boot=np.asarray([np.mean(rng.choice(seed_diff,size=len(seed_diff),replace=True)) for _ in range(10000)])
        regret_boot=np.asarray([np.mean(rng.choice(seed_regret_diff,size=len(seed_regret_diff),replace=True)) for _ in range(10000)])
        report["seed_cluster_bootstrap"][f"g_transformer_minus_{baseline}"]={
            "mean_agreement_difference":float(np.mean(seed_diff)),"agreement_ci95":np.quantile(boot,[.025,.975]).tolist(),
            "mean_cumulative_regret_difference":float(np.mean(seed_regret_diff)),"regret_ci95":np.quantile(regret_boot,[.025,.975]).tolist(),
            "per_seed_agreement_difference":dict(zip(map(str,SEEDS),seed_diff)),
            "per_seed_regret_difference":dict(zip(map(str,SEEDS),seed_regret_diff))}
    for method, pairs in margins_all.items():
        vals=np.asarray(pairs,float); order=np.argsort(vals[:,0]); chunks=np.array_split(order,10)
        report["margin_curves"][method]=[{"mean_margin":float(vals[ix,0].mean()),"agreement":float(vals[ix,1].mean()),"n":int(len(ix))} for ix in chunks if len(ix)]
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"cohort_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    make_charts(report)
    frozen["test_oracle_scored"] = True
    (OUT/"scoring_complete.json").write_text(json.dumps({
        "test_oracle_scored": True,
        "frozen_selection_sha256": digest(frozen_path),
        "report_sha256": digest(OUT/"report.json"),
        "scoring_note": "Written after all test predictions were frozen and scored."
    },indent=2)+"\n")
    print(json.dumps({"aggregate":report["aggregate"],"paired":report["seed_cluster_bootstrap"]},indent=2))


def make_charts(report):
    names=("selected2d","doflow","g_transformer")
    labels=("Selected 2D","DoFlow","G-Transformer multi-step")
    colors=("#4c78a8","#f58518","#54a24b")
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for ax,metric,title in ((axes[0],"agreement","Five-step optimal-action agreement"),(axes[1],"cumulative_burden_regret","Five-step horizon-average burden regret")):
        vals=[report["aggregate"][n][metric] for n in names]
        ax.bar(labels,vals,color=colors)
        ax.set_title(title);ax.tick_params(axis="x",rotation=12);ax.grid(axis="y",alpha=.25)
        if metric=="agreement":
            lo=[report["patient_bootstrap"][n]["agreement_ci95"][0] for n in names]
            hi=[report["patient_bootstrap"][n]["agreement_ci95"][1] for n in names]
        else:
            lo=[report["patient_bootstrap"][n]["regret_ci95"][0] for n in names]
            hi=[report["patient_bootstrap"][n]["regret_ci95"][1] for n in names]
        ax.errorbar(range(3),vals,yerr=[np.asarray(vals)-lo,np.asarray(hi)-vals],fmt="none",ecolor="black",capsize=4)
    fig.suptitle("Five-transition intervention: candidate now, randomized continuation")
    fig.tight_layout();fig.savefig(OUT/"multistep_comparison.png",dpi=180);fig.savefig(OUT/"multistep_comparison.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    for method,label,color in zip(names,labels,colors):
        pts=report["margin_curves"][method]
        ax.plot([p["mean_margin"] for p in pts],[100*p["agreement"] for p in pts],marker="o",label=label,color=color)
    ax.set_xlabel("Oracle five-step top-two burden margin");ax.set_ylabel("Five-step optimal-action agreement (%)")
    ax.set_title("Agreement by multi-step oracle margin");ax.grid(alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(OUT/"multistep_margin_curve.png",dpi=180);fig.savefig(OUT/"multistep_margin_curve.svg");plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    comps=("g_transformer_minus_selected2d","g_transformer_minus_doflow")
    comp_labels=("G-Transformer − Selected 2D","G-Transformer − DoFlow")
    yy=np.arange(len(comps))
    for i,(key,label) in enumerate(zip(comps,comp_labels)):
        row=report["seed_cluster_bootstrap"][key]; lo,hi=row["agreement_ci95"]
        ax.errorbar(100*row["mean_agreement_difference"],i,
                    xerr=[[100*(row["mean_agreement_difference"]-lo)],
                          [100*(hi-row["mean_agreement_difference"])]],
                    fmt="o",color="#4c78a8",capsize=5)
        vals=np.asarray(list(row["per_seed_agreement_difference"].values()))*100
        jitter=np.linspace(-.08,.08,len(vals))
        ax.scatter(vals, i+jitter, s=18, alpha=.45, color="#555555")
    ax.axvline(0,color="black",linewidth=1,linestyle="--")
    ax.set_yticks(yy,comp_labels);ax.set_xlabel("Agreement difference (percentage points)")
    ax.set_title("Paired seed-cluster differences; dots are seed blocks")
    ax.grid(axis="x",alpha=.25);fig.tight_layout()
    fig.savefig(OUT/"multistep_paired_seed_differences.png",dpi=180)
    fig.savefig(OUT/"multistep_paired_seed_differences.svg");plt.close(fig)


if __name__ == "__main__":
    main()

