"""Storage-light, retrained component screen; never evaluates the reserved test set."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from random import Random
import shutil
from statistics import mean
import time

import numpy as np

from digest.data_sources import load_flaredown_population_dataset
from digest.evaluation import _predict_transition_risk
from digest.knowledge_graph import MechanisticKnowledgeGraph
from digest.model import (ModelComponentConfig, PatientParameters, JointSymptomRiskModel,
                        _prepare_population_transitions)


def variants():
    base = ModelComponentConfig.longitudinal(use_patient_warmup=False)
    result = {"reference": (base, {})}
    for name, field in {
        "no_compounds": "use_compound_features", "no_families": "use_family_features",
        "no_pathways": "use_pathway_features", "no_state": "use_latent_patient_state",
        "no_lags": "use_distributed_lag_features", "no_recurrence": "use_temporal_recurrence",
        "no_context": "use_context_variables", "no_history_bundle": "use_symptom_history",
    }.items():
        result[name] = (replace(base, **{field: False}), {})
    result["no_temporal_bundle"] = (replace(base, use_symptom_history=False,
                                            use_temporal_recurrence=False), {})
    result["no_latent_state"] = (replace(base, use_latent_patient_state=False), {})
    result["no_temporal_proxy"] = (replace(base, use_temporal_proxy=False), {})
    result["temporal_proxy_only"] = (replace(base, use_temporal_proxy=True,
                                               use_symptom_history=False,
                                               use_temporal_recurrence=False,
                                               use_latent_patient_state=False,
                                               use_distributed_lag_features=False), {})
    result["history_recurrence_only"] = (replace(base, use_compound_features=False,
                                                   use_family_features=False,
                                                   use_pathway_features=False,
                                                   use_context_variables=False,
                                                   use_latent_patient_state=False,
                                                   use_distributed_lag_features=False), {})
    result["no_lags_no_state"] = (replace(base, use_distributed_lag_features=False,
                                            use_latent_patient_state=False), {})
    result["no_history_no_recurrence"] = (replace(base, use_symptom_history=False,
                                                    use_temporal_recurrence=False), {})
    result["patient_intercepts"] = (replace(base, use_patient_effects=True), {})
    for direction in ("gi_to_mh", "mh_to_gi", "both", "adaptive"):
        result[f"coupling_{direction}"] = (replace(base, use_cross_domain_coupling=True,
                                                   cross_domain_direction=direction), {})
    result["coupling_both_no_aux"] = (result["coupling_both"][0],
                                     {"direct_coupling_weight": 0.0,
                                      "conditional_mh_coupling_weight": 0.0})
    return result


def score_patients(trajectories, model):
    """Mean squared error against observed soft severity, excluding missing domains.

    Average labels within transition, then transitions within patient. Unlike the
    existing helper, do not turn absent domains into zero-error observations.
    """
    result = {}
    for trajectory in trajectories:
        errors = defaultdict(list)
        ordered = sorted(trajectory.observations, key=lambda x: x.time_index)
        for index in range(1, len(ordered)):
            previous, target = ordered[index - 1:index + 1]
            risk = (_predict_transition_risk(model, previous, target, ordered[:index],
                                            patient_id=trajectory.patient_id)
                    if model is not None else previous.symptoms)
            for domain in ("gi", "mh"):
                labels = getattr(target.symptoms, domain)
                predicted = getattr(risk, domain)
                if labels:
                    errors[domain].append(mean((predicted.get(k, 0.0) - y) ** 2
                                               for k, y in labels.items()))
        result[trajectory.patient_id] = {domain: mean(values) for domain, values in errors.items()}
    return result


def aggregate(rows):
    return {domain: mean(row[domain] for row in rows.values() if domain in row)
            for domain in ("gi", "mh") if any(domain in row for row in rows.values())}


def paired_summary(runs):
    output = {}
    for variant in sorted({r["variant"] for r in runs} - {"reference"}):
        comparisons = {}
        for domain in ("gi", "mh"):
            patient_deltas = defaultdict(list)
            split_deltas = []
            for row in [r for r in runs if r["variant"] == variant]:
                ref = next(r for r in runs if r["variant"] == "reference" and r["seed"] == row["seed"])
                delta = []
                for pid, values in row["patients"].items():
                    if domain in values and domain in ref["patients"][pid]:
                        value = values[domain] - ref["patients"][pid][domain]
                        delta.append(value)
                        patient_deltas[pid].append(value)
                if delta:
                    split_deltas.append(mean(delta))
            if not patient_deltas:
                continue
            values = np.array([mean(v) for v in patient_deltas.values()])
            rng = np.random.default_rng(947)
            bootstrap = np.array([rng.choice(values, len(values)).mean() for _ in range(2000)])
            comparisons[domain] = {
                "delta_mse": float(values.mean()), "ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
                "split_deltas": split_deltas, "wins": sum(x < 0 for x in split_deltas),
                "unique_validation_patients": len(values),
            }
        output[variant] = comparisons
    return output


def check_space(root):
    if shutil.disk_usage(root).free < 3 * 1024 ** 3:
        raise RuntimeError("Stopping to preserve at least 3 GiB free disk space")


def _write_ranking_margin_trace(root, seed, split, recommendation):
    import csv
    rows = []
    for row in (recommendation or {}).get("rows", []):
        predicted = row.get("predicted_objectives", {})
        population = row.get("population_objectives", {})
        oracle = row.get("oracle_objectives", {})
        preferred = row["oracle_optimal_food_id"]
        for alternative in sorted(set(predicted) - {preferred}):
            if preferred not in predicted or alternative not in oracle:
                continue
            rows.append({"split": split, "seed": seed, "patient_id": row["patient_id"],
                         "target_index": row["target_index"], "prefix_length": row.get("prefix_length"),
                         "preferred_food": preferred, "alternative_food": alternative,
                         "global_oracle_food": preferred, "preferred_is_global_oracle": True,
                         "oracle_preferred_objective": oracle[preferred],
                         "oracle_alternative_objective": oracle[alternative],
                         "oracle_margin": oracle[alternative] - oracle[preferred],
                         "population_preferred_objective": population.get(preferred),
                         "population_alternative_objective": population.get(alternative),
                         "population_margin": population.get(alternative, 0.0) - population.get(preferred, 0.0),
                         "adapted_preferred_objective": predicted[preferred],
                         "adapted_alternative_objective": predicted[alternative],
                         "adapted_margin": predicted[alternative] - predicted[preferred],
                         "residual_margin": (predicted[alternative] - predicted[preferred]) -
                                            (population.get(alternative, 0.0) - population.get(preferred, 0.0)),
                         "correct_ordering": predicted[preferred] < predicted[alternative]})
    if not rows:
        return
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"ranking_margin_trace_{split}_seed{seed}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def evaluate_recommendations(dataset, train, validation, model, policy="population", ranking_weight=0.0, ranking_mode="balanced", state_compound_interactions=False, trace_root=None, trace_seed=None, residual_calibration_mode="none", lambda_gate=0.01, candidate_calibration_mode="none", lambda_calibration=0.1, candidate_residual_scales=False, candidate_scale_regularization=0.01, margin_tau=0.01, margin_cap=0.01, hinge_weight=0.1, learn_alpha=False, alpha_regularization=0.1, learn_coupling_gates=False, coupling_gate_regularization=0.1, counterfactual_heads=False):
    """Evaluate recommendation policies over the identical validation split."""
    from digest.synthetic.evaluation import evaluate_existing_recommender
    if {t.patient_id for t in train} & {t.patient_id for t in validation}:
        raise ValueError("Recommendation prior training and validation patients must be disjoint")
    population = evaluate_existing_recommender(dataset, validation, model, alpha=0.5, oracle_alpha=0.5)
    if policy == "population":
        return population, None, None
    if policy in ("coefficients", "hierarchical_residual"):
        if policy == "coefficients":
            from digest.synthetic.adaptation import fit_prior
            config = model.component_config
            prior = fit_prior(model, train, use_food_features=any((config.use_compound_features, config.use_family_features, config.use_pathway_features)))
        else:
            from digest.synthetic.hierarchical_residual import fit_prior
            prior = fit_prior(model, train, dataset=dataset, ranking_weight=ranking_weight, ranking_mode=ranking_mode, state_compound_interactions=state_compound_interactions, margin_tau=margin_tau, margin_cap=margin_cap, hinge_weight=hinge_weight)
        scoring_model = model
        if counterfactual_heads:
            from digest.synthetic.counterfactual_heads import fit_counterfactual_heads
            scoring_model = fit_counterfactual_heads(dataset, train, model)
        if learn_coupling_gates:
            from digest.synthetic.coupling_gates import fit_global_gates
            scoring_model = fit_global_gates(dataset, train, model, regularization=coupling_gate_regularization)
            prior = dict(prior)
            prior["coupling_gates"] = {"gi_to_mh": scoring_model.gi_to_mh,
                                          "mh_to_gi": scoring_model.mh_to_gi}
        alpha = 0.5
        if learn_alpha:
            from digest.synthetic.alpha_calibration import fit_global_alpha
            alpha = fit_global_alpha(dataset, train, model, prior, regularization=alpha_regularization, oracle_alpha=0.5)
            prior = dict(prior)
            prior["recommendation_alpha"] = alpha
        gate = None
        if residual_calibration_mode in ("global_gate", "context_gate"):
            from digest.synthetic.residual_calibration import fit_global_gate, train_examples
            gate = fit_global_gate(train_examples(dataset, train, model, prior), regularization=lambda_gate, lower=(0.5 if residual_calibration_mode == "context_gate" else 0.75), upper=(1.5 if residual_calibration_mode == "context_gate" else 1.25))
            prior = dict(prior)
            prior["residual_calibration"] = gate.to_dict()
        calibrator = None
        if candidate_calibration_mode == "global_linear":
            from digest.synthetic.candidate_calibration import fit_from_training
            calibrator = fit_from_training(dataset, train, model, prior, regularization=lambda_calibration)
            prior = dict(prior)
            prior["candidate_calibration"] = calibrator.to_dict()
        candidate_scaler = None
        if candidate_residual_scales:
            from digest.synthetic.candidate_calibration import fit_scales_from_training
            candidate_scaler = fit_scales_from_training(dataset, train, model, prior, regularization=candidate_scale_regularization)
            prior = dict(prior)
            prior["candidate_residual_scales"] = candidate_scaler.to_dict()
        adapted = evaluate_existing_recommender(dataset, validation, scoring_model, alpha=alpha, adapt_patients=True,
                                                 patient_adaptation=policy, coefficient_prior=prior,
                                                 diagnostic=(trace_root is not None), residual_gate=gate,
                                                 candidate_calibrator=calibrator, candidate_scaler=candidate_scaler)
        if trace_root is not None:
            training_trace = evaluate_existing_recommender(dataset, train, model, adapt_patients=True,
                                                           patient_adaptation=policy, coefficient_prior=prior, diagnostic=True)
            _write_ranking_margin_trace(trace_root, trace_seed, "train", training_trace)
            _write_ranking_margin_trace(trace_root, trace_seed, "validation", adapted)
        return adapted, population, prior
    from digest.personalization import FittedPersonalizer, PersonalizationConfig
    if policy not in ("native", "ridge_residual"):
        raise ValueError("Unknown recommendation policy")
    fitted = FittedPersonalizer.fit(model, train, PersonalizationConfig(method=policy))
    adapted = evaluate_existing_recommender(dataset, validation, model, adapt_patients=True,
                                             patient_adaptation=policy, personalizer=fitted)
    return adapted, population, fitted.prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", choices=("flaredown", "synthetic"), default="flaredown")
    parser.add_argument("--scenario", default="combined")
    parser.add_argument("--patients", type=int, default=120)
    parser.add_argument("--observations", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--recommendation-policy", choices=("population", "native", "ridge_residual", "hierarchical_residual"),
                        default="population", help="Recommendation personalization variant.")
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0,
                        help="Train-only synthetic oracle pairwise ranking-loss weight for hierarchical residual adaptation.")
    parser.add_argument("--ranking-mode", choices=("balanced", "class_conditioned", "residual_margin", "hard_top1", "hard_top2", "soft_boundary"), default="balanced")
    parser.add_argument("--margin-tau", type=float, default=0.01, help="Tau for soft near-boundary ranking weights.")
    parser.add_argument("--margin-cap", type=float, default=0.01, help="Safety target floor cap for hard ranking loss.")
    parser.add_argument("--hinge-weight", type=float, default=0.1, help="Hinge safety-loss weight for hard ranking modes.")
    parser.add_argument("--state-compound-interactions", action="store_true",
                        help="Add Transformer-state by compound interactions to the residual adapter.")
    parser.add_argument("--residual-calibration", choices=("none", "global_gate", "context_gate"), default="none",
                        help="Optional global post-adapter residual calibration gate.")
    parser.add_argument("--lambda-gate", type=float, default=0.1,
                        help="Gate regularization toward one.")
    parser.add_argument("--candidate-calibration", choices=("none", "global_linear"), default="none",
                        help="Optional global additive candidate/state calibration.")
    parser.add_argument("--lambda-calibration", type=float, default=0.1,
                        help="L2 regularization for additive candidate calibration.")
    parser.add_argument("--candidate-residual-scales", action="store_true", help="Fit one bounded train-only residual scale per candidate food.")
    parser.add_argument("--candidate-scale-regularization", type=float, default=0.01, help="Regularization toward candidate residual scale one.")
    parser.add_argument("--learn-alpha", action="store_true",
                        help="Fit one global GI/MH objective weight on training patients; off keeps alpha=0.5.")
    parser.add_argument("--alpha-regularization", type=float, default=0.1,
                        help="Regularization toward alpha=0.5 for the optional global alpha fit.")
    parser.add_argument("--learn-coupling-gates", action="store_true",
                        help="Fit bounded global GI->MH and MH->GI gates; off preserves the current bidirectional model.")
    parser.add_argument("--coupling-gate-regularization", type=float, default=0.1,
                        help="Regularization toward one for global coupling gates.")
    parser.add_argument("--counterfactual-heads", action="store_true",
                        help="Use train-only all-food low-rank counterfactual response heads.")
    parser.add_argument("--trace-ranking-margins", action="store_true",
                        help="Save diagnostic train/validation ranking-margin traces without changing training.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--variants", nargs="+", choices=list(variants()), default=list(variants()))
    args = parser.parse_args()
    if args.patients < 20 or args.observations < 30 or args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Require >=20 patients, >=30 observations, positive epochs and learning rate")
    if "reference" not in args.variants or len(set(args.seeds)) != len(args.seeds):
        parser.error("Include reference and use unique seeds")
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        parser.error("Use a new output directory; existing study will not be overwritten")
    check_space(root)
    print("Loading data", flush=True)
    if args.dataset == "flaredown":
        data = load_flaredown_population_dataset(min_observations=10)
        graph = MechanisticKnowledgeGraph.from_foodb_compounds(
            "/home/ubuntu/data/foodb_2020_04_07_json", compound_limit=5000,
            foodatlas_root="/home/ubuntu/data/foodatlas")
    else:
        from digest.synthetic import SCENARIOS, SimulatorConfig, generate_dataset
        from digest.synthetic.foods import food_graph
        synthetic_dataset = generate_dataset(SimulatorConfig(seed=2026, patients=args.patients, observations=args.observations, coupling=SCENARIOS[args.scenario]))
        data = synthetic_dataset.observed
        graph = food_graph()
    if args.dataset == "flaredown":
        synthetic_dataset = None
    data = sorted(data, key=lambda t: t.patient_id)
    Random(2026).shuffle(data)
    data = [replace(t, observations=sorted(t.observations, key=lambda o: o.time_index)[:args.observations])
            for t in data[:args.patients]]
    if len(data) < 20:
        raise ValueError("Too few eligible patients")
    test_size = max(1, len(data) // 5)
    reserved, development = data[:test_size], data[test_size:]
    manifest = {"args": vars(args), "eligible_selected_patients": len(data),
                "test_reserved_never_evaluated": [t.patient_id for t in reserved],
                "splits": {}, "components": {k: [asdict(v[0]), v[1]] for k, v in variants().items()},
                "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [Path(__file__), *Path("src/digest").rglob("*.py")]},
                "recommendation_policy": args.recommendation_policy if synthetic_dataset is not None else None,
                "recommendation_scope": "Separate decision layer: prior fit on train patients only, adaptation on observed validation prefixes only; base-model MSE ablations unchanged",
                "metric": "patient-averaged observed soft-severity MSE; missing domains excluded",
                "selection": "Fixed final epoch, equal optimizer budget; no test evaluation",
                "uncertainty": "Exploratory patient-cluster bootstrap after averaging repeated patient deltas; overlapping training sets; unadjusted for multiple comparisons"}
    runs = []
    for seed in args.seeds:
        shuffled = list(development)
        Random(seed).shuffle(shuffled)
        nval = max(1, len(shuffled) // 4)
        validation, train = shuffled[:nval], shuffled[nval:]
        manifest["splits"][str(seed)] = {"train": [t.patient_id for t in train],
                                        "validation": [t.patient_id for t in validation],
                                        "train_transitions": sum(len(t.observations)-1 for t in train),
                                        "validation_transitions": sum(len(t.observations)-1 for t in validation)}
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        transitions = _prepare_population_transitions(train)
        for name in [*args.variants, "persistence"]:
            check_space(root)
            start = time.monotonic()
            model = None
            if name != "persistence":
                config, overrides = variants()[name]
                parameters = PatientParameters.from_population(train, graph)
                priors = parameters.clone()
                for epoch in range(args.epochs):
                    parameters.train_epoch(transitions, graph, priors,
                        learning_rate=args.learning_rate, prior_strength=.02,
                        l1_cross_domain=.001, component_config=config, **overrides)
                    if config.use_patient_effects:
                        parameters.update_hierarchical_patient_scales(transitions,
                            initial_scale=config.patient_effect_prior_scale)
                model = JointSymptomRiskModel(graph, parameters, component_config=config)
            scores = score_patients(validation, model)
            recommendation = None
            population_recommendation = None
            recommendation_prior = None
            if synthetic_dataset is not None and model is not None:
                recommendation, population_recommendation, recommendation_prior = evaluate_recommendations(
                    synthetic_dataset, train, validation, model, args.recommendation_policy,
                    ranking_weight=args.ranking_loss_weight, ranking_mode=args.ranking_mode,
                    state_compound_interactions=args.state_compound_interactions,
                    residual_calibration_mode=args.residual_calibration, lambda_gate=args.lambda_gate,
                    candidate_calibration_mode=args.candidate_calibration, lambda_calibration=args.lambda_calibration,
                    candidate_residual_scales=args.candidate_residual_scales, candidate_scale_regularization=args.candidate_scale_regularization,
                    margin_tau=args.margin_tau, margin_cap=args.margin_cap, hinge_weight=args.hinge_weight,
                    learn_alpha=args.learn_alpha, alpha_regularization=args.alpha_regularization,
                    learn_coupling_gates=args.learn_coupling_gates,
                    coupling_gate_regularization=args.coupling_gate_regularization,
                    counterfactual_heads=args.counterfactual_heads,
                    trace_root=(root / "diagnostics") if args.trace_ranking_margins else None,
                    trace_seed=seed)
            row = {"seed": seed, "variant": name, "patients": scores,
                   "metrics": aggregate(scores), "recommendation": recommendation,
                   "population_recommendation": population_recommendation,
                   "recommendation_prior": recommendation_prior, "seconds": time.monotonic() - start}
            runs.append(row)
            (root / "results.json").write_text(json.dumps(runs, indent=2) + "\n")
            print(json.dumps({"seed": seed, "variant": name, "metrics": row["metrics"],
                              "seconds": row["seconds"], "recommendation": {
                                  k: v for k, v in (recommendation or {}).items() if k != "rows"}}), flush=True)
    summary = paired_summary(runs)
    (root / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Retrained component screen", "", "Negative delta MSE improves on reference. Validation only; exploratory 95% patient-cluster intervals.", "",
             "| Variant | GI delta [95% CI] | GI wins | MH delta [95% CI] | MH wins |", "|---|---:|---:|---:|---:|"]
    for name, values in summary.items():
        cells = []
        for domain in ("gi", "mh"):
            v = values.get(domain)
            cells.extend([f"{v['delta_mse']:+.5f} [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]", f"{v['wins']}/{len(v['split_deltas'])}"] if v else ["N/A", "N/A"])
        lines.append("| " + " | ".join([name, *cells]) + " |")
    if synthetic_dataset is not None:
        lines.extend(["", "## Recommendations", "",
                      "Train-only prior and prefix-only patient adaptation are a separate decision layer; the MSE table above evaluates the population model. Tied choices follow candidate order.", "",
                      "| Variant | Seed | Policy | Top-1 | Mean regret | Foods chosen | Tied best |",
                      "|---|---:|---|---:|---:|---:|---:|"])
        for row in runs:
            for label, key in ((args.recommendation_policy, "recommendation"),
                               ("population", "population_recommendation")):
                values = row.get(key)
                if values is not None:
                    choices = sum(count > 0 for count in values["choice_counts"].values())
                    lines.append(f"| {row['variant']} | {row['seed']} | {label} | {values['top1_accuracy']:.3f} | {values['mean_regret']:.5f} | {choices} | {values['tied_best_fraction']:.3f} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
