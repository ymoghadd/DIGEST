"""Audit the factual-only Bayes ceiling and oracle noise for synthetic v4.

The true-model policy knows the simulator equations and population parameter
distributions, but estimates each held-out patient's nuisance parameters from
that patient's factual prefix with a sequential particle filter.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from digest.synthetic import SimulatorConfig, generate_dataset
from digest.synthetic.config import Coupling
from digest.synthetic.foods import food_library, food_graph
from digest.synthetic.oracle import _structural_logits, oracle_recommendation_label
from digest.synthetic.simulator import load_observed


def particle_filter(config, trajectory, transitions, *, n_particles, rng):
    """Return sequential posterior particles; outcome likelihood is factual-only."""
    names = ("baseline_gi", "baseline_mh", "gi_persistence", "mh_persistence",
             "food_sensitivity", "noise_scale", "context_sensitivity")
    particles = np.column_stack([rng.uniform(*getattr(config, name), n_particles) for name in names])
    log_weights = np.full(n_particles, -np.log(n_particles))
    history = {}
    for record in transitions:
        obs = trajectory.observations[record.target_index]
        food = obs.food
        p = food_graph().pathway_activations(food)
        p1, p2 = p["synthetic_p1"], p["synthetic_p2"]
        bgi, bmh, pg, pm, sens, sigma, cs = particles.T
        c = config.coupling
        gi = (bgi + pg * record.previous_gi + sens * (config.food_effect_gi[0]*p1 + config.food_effect_gi[1]*p2)
              + cs*record.context + c.mh_to_gi_direct*record.previous_mh
              + c.mh_to_gi_mediated*record.previous_mh*p1)
        mh = (bmh + pm * record.previous_mh + sens * (config.food_effect_mh[0]*p1 + config.food_effect_mh[1]*p2)
              + cs*record.context + c.gi_to_mh_direct*record.previous_gi
              + c.gi_to_mh_mediated*record.previous_gi*p2)
        ygi = np.log(obs.symptoms.gi["abdominal_pain"] / (1-obs.symptoms.gi["abdominal_pain"]))
        ymh = np.log(obs.symptoms.mh["fatigue"] / (1-obs.symptoms.mh["fatigue"]))
        sigma = np.maximum(sigma, 1e-6)
        ll = -np.log(sigma) - .5*((ygi-gi)/sigma)**2 - np.log(sigma) - .5*((ymh-mh)/sigma)**2
        log_weights += ll
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights); weights /= weights.sum()
        # Systematic resampling controls variance while preserving prefix order.
        positions = (rng.random() + np.arange(n_particles)) / n_particles
        indexes = np.searchsorted(np.cumsum(weights), positions)
        particles = particles[indexes]
        log_weights.fill(-np.log(n_particles))
        history[record.target_index] = particles.copy()
    return history


def expected_scores(config, particles, record, foods):
    """Posterior mean conditional expected joint burden for each action."""
    scores = np.zeros((len(particles), len(foods)))
    for j, food in enumerate(foods):
        p = food_graph().pathway_activations(food); p1, p2 = p["synthetic_p1"], p["synthetic_p2"]
        bgi, bmh, pg, pm, sens, sigma, cs = particles.T; c = config.coupling
        gi = bgi + pg*record.previous_gi + sens*(config.food_effect_gi[0]*p1+config.food_effect_gi[1]*p2) + cs*record.context + c.mh_to_gi_direct*record.previous_mh + c.mh_to_gi_mediated*record.previous_mh*p1
        mh = bmh + pm*record.previous_mh + sens*(config.food_effect_mh[0]*p1+config.food_effect_mh[1]*p2) + cs*record.context + c.gi_to_mh_direct*record.previous_gi + c.gi_to_mh_mediated*record.previous_gi*p2
        # Fixed Gauss-Hermite integration, vectorized over particles.
        nodes, weights = np.polynomial.hermite.hermgauss(24); weights /= np.sqrt(np.pi)
        eg = (1/(1+np.exp(-np.clip(gi[:, None]+np.sqrt(2)*sigma[:, None]*nodes, -40, 40)))) @ weights
        em = (1/(1+np.exp(-np.clip(mh[:, None]+np.sqrt(2)*sigma[:, None]*nodes, -40, 40)))) @ weights
        scores[:, j] = .5*(eg+em)
    return scores.mean(axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("artifacts/synthetic-benchmark-hierarchical-v4"))
    ap.add_argument("--recommendations", type=Path, default=Path("artifacts/synthetic-recommendation-v4"))
    ap.add_argument("--output", type=Path, default=Path("artifacts/synthetic-oracle-ceiling-v4"))
    ap.add_argument("--particles", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=818)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    foods = food_library(); ids = [f.food_id for f in foods]; rng = np.random.default_rng(args.seed)
    report = {"dataset_version": "synthetic-v4", "particles": args.particles, "scenarios": {}}
    for scenario_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
        scenario = scenario_dir.name
        cfg = json.loads((scenario_dir/"simulator_config.json").read_text()); cfg["coupling"] = Coupling(**cfg["coupling"])
        config = SimulatorConfig(**cfg); data = generate_dataset(config)
        if data.observed != load_observed(scenario_dir/"observed.json"):
            raise ValueError(f"Saved observations do not regenerate for {scenario}")
        split = json.loads((scenario_dir/"split_manifest.json").read_text())
        test_ids = set(split["test"]); records = []
        for trajectory in data.observed:
            if trajectory.patient_id not in test_ids: continue
            trans = data.transitions[trajectory.patient_id]
            post = particle_filter(config, trajectory, trans, n_particles=args.particles, rng=rng)
            patient = data.patients[trajectory.patient_id]
            for rec in trans:
                if rec.target_index not in post: continue
                # At target k, filter includes only outcomes through k-1.
                prefix_particles = post[rec.target_index-1] if rec.target_index > 1 else np.column_stack([rng.uniform(*getattr(config, n), args.particles) for n in ("baseline_gi", "baseline_mh", "gi_persistence", "mh_persistence", "food_sensitivity", "noise_scale", "context_sensitivity")])
                estimates = expected_scores(config, prefix_particles, rec, foods)
                best = int(np.argmin(estimates))
                truth = oracle_recommendation_label(config, patient, rec, foods)
                truth_values = np.array([truth["candidate_objectives"][i] for i in ids])
                ordered = np.sort(truth_values); gap = ordered[1]-ordered[0]
                # Use this transition's shared exogenous shock for every candidate,
                # matching the simulator's paired counterfactual semantics.
                noisy = []
                for food in foods:
                    logits = _structural_logits(config, patient, rec, food)
                    draws = np.array(logits) + np.array([rec.noise_gi, rec.noise_mh])
                    outcome = 1/(1+np.exp(-np.clip(draws, -40, 40))); noisy.append(outcome.mean())
                noisy_best = int(np.argmin(noisy))
                records.append({"patient_id": trajectory.patient_id, "target_index": rec.target_index,
                                "true_model_hit": ids[best] == truth["optimal_food_id"], "oracle_gap": float(gap),
                                "true_model_choice": ids[best], "oracle_choice": truth["optimal_food_id"],
                                "noisy_oracle_agreement": noisy_best == int(np.argmin(truth_values))})
        gaps = np.array([r["oracle_gap"] for r in records]); ceiling = float(np.mean([r["true_model_hit"] for r in records]))
        clean_noise = float(np.mean([r["noisy_oracle_agreement"] for r in records]))
        curves = {}
        # Equal-count margin bins make the approach to 100% interpretable.
        edges = np.unique(np.quantile(gaps, np.linspace(0, 1, 11)))
        model_hits = {"true_model": [r["true_model_hit"] for r in records],
                      "noisy_oracle": [r["noisy_oracle_agreement"] for r in records]}
        path = args.recommendations/scenario/"recommendations.json"
        if path.exists():
            payload = json.loads(path.read_text())
            for model_name in ("population", "adapted"):
                rows = payload["evaluation"].get("test", {}).get(model_name, {}).get("rows", [])
                lookup = {(r["patient_id"], r["target_index"]): r for r in rows}
                model_hits[model_name] = [lookup[(r["patient_id"], r["target_index"])]["hit"]
                                          for r in records if (r["patient_id"], r["target_index"]) in lookup]
        for model_name, hits in model_hits.items():
            points = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                indexes = [i for i, r in enumerate(records) if lo <= r["oracle_gap"] <= hi]
                if model_name in ("population", "adapted") and len(hits) != len(records):
                    indexes = [i for i in indexes if (records[i]["patient_id"], records[i]["target_index"])
                               in {(r["patient_id"], r["target_index"]) for r in payload["evaluation"]["test"][model_name]["rows"]}]
                if indexes:
                    points.append({"mean_margin": float(np.mean(gaps[indexes])), "count": len(indexes),
                                   "accuracy": float(np.mean(np.asarray(hits)[indexes]))})
            curves[model_name] = points
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for name, points in curves.items():
            if points:
                ax.plot([p["mean_margin"] for p in points], [p["accuracy"] for p in points], marker="o", label=name)
        ax.set(xlabel="True expected-burden oracle margin (top-two gap)", ylabel="Agreement with clean oracle",
               ylim=(0, 1.02), title=f"{scenario}: recommendation agreement by oracle margin")
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(args.output/f"{scenario}_margin_curve.png", dpi=160); plt.close(fig)
        report["scenarios"][scenario] = {"n_decisions": len(records), "true_model_policy_accuracy": ceiling,
            "noisy_oracle_clean_agreement": clean_noise, "margin_curves": curves, "rows": records}
        print(scenario, "true-model", f"{ceiling:.3%}", "noise-only", f"{clean_noise:.3%}", "n", len(records), flush=True)
    output = args.output/"audit.json"; output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Wrote {output}")


if __name__ == "__main__": main()
