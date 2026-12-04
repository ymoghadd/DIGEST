"""Population fitting, coupling evaluation and separately fitted recommendation heads."""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from statistics import mean, pvariance
import hashlib
import platform

from ..evaluation import (_explicit_coupling_pair_metrics, _explicit_coupling_ablated_model,
                          _predict_transition_risk, _spearman)
from ..model import (ModelComponentConfig, PatientParameters, JointSymptomRiskModel,
                     _prepare_population_transitions, _coupling_transition_weight,
                     _history_family_feature_values, _latent_patient_state_values,
                     COUPLING_INFORMATIVE_DELTA_THRESHOLD, COUPLING_BACKGROUND_WEIGHT,
                     GI_BURDEN_LOSS_WEIGHT, MH_BURDEN_LOSS_WEIGHT, MH_LOSS_WEIGHT,
                     CROSS_DOMAIN_BURDEN_AUX_WEIGHT)
from .config import Coupling
from .foods import food_graph, food_library
from .oracle import structural_outcome
from ..schemas import FoodItem, PatientTrajectory
from ..recommender import DigestRecommender
from .oracle import oracle_recommendation_label, RECOMMENDATION_LABEL_VERSION
from .simulator import assert_observed
from .llm import FrozenLocalHFRecommendationClient
from . import adaptation as patient_adaptation_model
from . import hierarchical as hierarchical_adaptation_model
from . import temporal_hierarchical as temporal_adaptation_model
from . import hierarchical_residual as residual_adaptation_model
from . import residual_calibration


def benchmark_components():
    return ModelComponentConfig(
        use_compound_features=True, use_family_features=True, use_pathway_features=True,
        use_symptom_history=True, use_context_variables=True, use_temporal_recurrence=True,
        use_cross_domain_coupling=True, cross_domain_direction="both", use_cohort_offsets=False,
        use_temporal_proxy=False, use_patient_warmup=False, use_meta_coupling_policy=False,
        use_latent_patient_state=True, use_distributed_lag_features=True,
        use_patient_effects=False, patient_effect_prior_scale=0.5,
        fixed_coupling_coefficient=None, constrain_positive_coupling=False,
        adaptive_coupling_loss_weight=0.01,
    )


@dataclass(frozen=True, slots=True)
class FitConfig:
    epochs: int = 40
    learning_rate: float = 0.001
    prior_strength: float = 0.02
    l1_cross_domain: float = 0.0005
    pathway_prior_strength: float = 0.1
    pathway_lr_scale: float = 0.25
    # Preserve the known vocabulary map; no architecture change is required.
    compound_weight_lr_scale: float = 0.0
    direct_coupling_weight: float = 0.5
    conditional_mh_coupling_weight: float = 0.35
    coupling_target_mode: str = "one_step_delta"
    coupling_horizon: int = 1
    coupling_deadzone: float = 0.05
    coupling_baseline_mode: str = "current"
    coupling_direction_scale: float = 8.0
    coupling_aux_reg_weight: float = 0.0

    def __post_init__(self):
        if self.epochs < 1 or self.learning_rate <= 0:
            raise ValueError("Require positive epochs and learning rate")


FOOD_RESPONSE_SCALES = {
    "positive": (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
    "signed": tuple(i / 5 for i in range(-8, 9)),
}


def _food_response_candidates(mode):
    if mode not in FOOD_RESPONSE_SCALES:
        raise ValueError(f"Unknown food response mode: {mode}")
    return FOOD_RESPONSE_SCALES[mode]


class _PatientFoodResponseModel:
    """Frozen population model with one prefix-estimated food-response scale."""

    def __init__(self, base_model, food_response_scale: float):
        self._base_model = base_model
        self.food_response_scale = food_response_scale

    def __getattr__(self, name):
        return getattr(self._base_model, name)

    def _scaled_food(self, food):
        # Signed effective exposures represent response direction, not physical doses.
        return replace(food, compounds={
            compound: dose * self.food_response_scale
            for compound, dose in food.compounds.items()
        })

    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
        return self._base_model.rollout_do_risk(
            [self._scaled_food(food) for food in foods],
            previous_symptoms, context, history=history)

    def estimate_family_contributions(self, food, previous_symptoms, context=None, history=None):
        return self._base_model.estimate_family_contributions(
            self._scaled_food(food), previous_symptoms, context, history=history)


ADAPTATION_VERSION = "recommendation_joint_burden_v4"
ADAPTATION_WINDOW = 12
ADAPTATION_PRIOR_STRENGTHS = (0.0, 0.0001, 0.001, 0.01, 0.05)


def _food_response_loss_trace(model, trajectory, candidates, start=1):
    """Per-transition observed prediction errors; predictions see only past history."""
    models = [_PatientFoodResponseModel(model, scale) for scale in candidates]
    trace = []
    for index in range(start, len(trajectory.observations)):
        previous, target = trajectory.observations[index - 1:index + 1]
        history = trajectory.observations[:index]
        losses = []
        for adapted in models:
            predicted = adapted.rollout_do_risk(
                [target.food], previous.symptoms, previous.context, history=history)[0]
            losses.append(sum(
                (getattr(predicted, domain)[symptom] - observed) ** 2
                for domain in ("gi", "mh")
                for symptom, observed in getattr(target.symptoms, domain).items()))
        trace.append(losses)
    return trace


def _select_food_response_scale(trace, candidates, prior_mean, prior_variance, prior_strength):
    if prior_strength < 0:
        raise ValueError("Food response prior strength must be nonnegative")
    if not trace:
        return min(candidates, key=lambda scale: abs(scale - prior_mean))
    losses = [sum(row[i] for row in trace[-ADAPTATION_WINDOW:])
              + prior_strength * (scale - prior_mean) ** 2 / max(prior_variance, 1e-6)
              for i, scale in enumerate(candidates)]
    # An uninformative food effect must not select the negative grid endpoint
    # merely because it appears first. Break exact ties toward the prior.
    return candidates[min(range(len(candidates)),
                          key=lambda i: (losses[i], abs(candidates[i] - prior_mean)))]


def _estimate_patient_food_response_scale(model, prefix: PatientTrajectory,
                                          prior_mean: float = 1.0,
                                          prior_variance: float = 0.25,
                                          food_response_mode: str = "signed",
                                          prior_strength: float = 0.0) -> float:
    """Fit only observed prefix outcomes, with optional train-calibrated shrinkage."""
    candidates = _food_response_candidates(food_response_mode)
    trace = _food_response_loss_trace(
        model, prefix, candidates, start=max(1, len(prefix.observations) - ADAPTATION_WINDOW))
    return _select_food_response_scale(trace, candidates, prior_mean, prior_variance, prior_strength)


def _response_prior_moments(scales):
    if not scales:
        return 1.0, 0.25
    return mean(scales), max(pvariance(scales) if len(scales) > 1 else 0.25, 0.05)


def _estimate_population_food_response_prior(model, trajectories, food_response_mode="signed"):
    """Calibrate shrinkage using chronological predictions on training patients only.

    Estimate the scale distribution WITHOUT shrinkage, avoiding the circular
    narrow-prior estimate from already-shrunk patient scales. Tune its strength
    on later training observations, always selecting each scale from the prefix.
    Validation/test patients and simulator oracle values never enter this fit.
    """
    candidates = _food_response_candidates(food_response_mode)
    traces = [_food_response_loss_trace(model, t, candidates) for t in trajectories]
    cuts = [max(1, len(trace) // 2) for trace in traces]
    early_scales = [_select_food_response_scale(trace[:cut], candidates, 1.0, 0.25, 0.0)
                    for trace, cut in zip(traces, cuts) if trace]
    early_mean, early_variance = _response_prior_moments(early_scales)
    scores = {strength: 0.0 for strength in ADAPTATION_PRIOR_STRENGTHS}
    count = 0
    for trace, cut in zip(traces, cuts):
        for index in range(cut, len(trace)):
            for strength in scores:
                scale = _select_food_response_scale(
                    trace[max(0, index - ADAPTATION_WINDOW):index], candidates,
                    early_mean, early_variance, strength)
                scores[strength] += trace[index][candidates.index(scale)]
            count += 1
    strength = min(scores, key=lambda value: (scores[value], -value)) if count else 0.0
    scales = [_select_food_response_scale(trace, candidates, 1.0, 0.25, 0.0)
              for trace in traces if trace]
    prior_mean, prior_variance = _response_prior_moments(scales)
    return {"mean": prior_mean, "variance": prior_variance, "n_patients": len(scales),
            "prior_strength": strength, "adaptation_version": ADAPTATION_VERSION,
            "calibration_transition_count": count,
            "calibration_mean_squared_error_sum": {
                str(weight): loss / count if count else None for weight, loss in scores.items()},
            "unregularized_scale_counts": {
                str(scale): scales.count(scale) for scale in candidates if scale in scales}}


def fit_observed(train, fit_config=FitConfig(), progress=None):
    """Accept only native observed trajectories; no oracle argument is available."""
    assert_observed(train)
    graph, components = food_graph(), benchmark_components()
    parameters = PatientParameters.from_population(train, graph)
    priors = parameters.clone()
    transitions = _prepare_population_transitions(
        train, coupling_horizon=fit_config.coupling_horizon,
        coupling_deadzone=fit_config.coupling_deadzone,
        coupling_baseline_mode=fit_config.coupling_baseline_mode)
    options = asdict(fit_config)
    for name in ("epochs", "coupling_horizon", "coupling_deadzone", "coupling_baseline_mode"):
        options.pop(name)
    for epoch in range(fit_config.epochs):
        parameters.train_epoch(transitions, graph, priors, component_config=components, **options)
        if progress:
            progress(f"epoch {epoch + 1}/{fit_config.epochs}")
    return JointSymptomRiskModel(graph, parameters, component_config=components)


def transition_diagnostics(trajectories):
    lengths = [len(t.observations) for t in trajectories]
    pairs = [(a, b) for t in trajectories for a, b in zip(t.observations, t.observations[1:])]
    full = sum(_coupling_transition_weight(a.symptoms, b.symptoms) == 1 for a, b in pairs)
    delta = [abs(b.symptoms.gi["abdominal_pain"] - a.symptoms.gi["abdominal_pain"]) for a, b in pairs]
    burden_condition = [max(a.symptoms.gi["abdominal_pain"], b.symptoms.gi["abdominal_pain"])
                        >= COUPLING_INFORMATIVE_DELTA_THRESHOLD for a, b in pairs]
    observations = [o for t in trajectories for o in t.observations]
    mature = sum(max(n - 15, 0) for n in lengths)
    result = {"patients": len(lengths), "mean_trajectory_length": mean(lengths),
              "min_trajectory_length": min(lengths), "max_trajectory_length": max(lengths),
              "total_transitions": len(pairs), "usable_after_history_warmup": mature,
              "full_14_day_history_fraction": mature / len(pairs),
              "full_weight_transitions": full, "downweighted_transitions": len(pairs) - full,
              "fraction_full_weight": full / len(pairs), "mean_absolute_gi_change": mean(delta),
              "fraction_delta_ge_threshold": mean(x >= COUPLING_INFORMATIVE_DELTA_THRESHOLD for x in delta),
              "fraction_max_gi_burden_ge_threshold": mean(burden_condition),
              "weight_threshold": COUPLING_INFORMATIVE_DELTA_THRESHOLD,
              "background_weight": COUPLING_BACKGROUND_WEIGHT,
              "coupling_evaluation_forward_eligible": sum(a.symptoms.gi["abdominal_pain"] > 1e-12 for a, _ in pairs),
              "coupling_evaluation_reverse_eligible": sum(a.symptoms.mh["fatigue"] > 1e-12 for a, _ in pairs)}
    for domain, symptom in (("gi", "abdominal_pain"), ("mh", "fatigue")):
        values = [getattr(o.symptoms, domain)[symptom] for o in observations]
        result[f"mean_{domain}_burden"] = mean(values)
        result[f"{domain}_outcomes"] = {"symptom": symptom, "min": min(values), "max": max(values),
                                         "mean_severity": mean(values),
                                         "fraction_ge_0.38": mean(v >= 0.38 for v in values),
                                         "fraction_ge_0.5": mean(v >= 0.5 for v in values)}
    # Verify actual existing feature builders on every fully warmed transition.
    graph = food_graph()
    params = PatientParameters(["abdominal_pain"], ["fatigue"],
                               compound_family_weights=graph.compound_to_family)
    checked, nonzero_lag, nonzero_volatility = 0, 0, 0
    for trajectory in trajectories:
        for index in range(15, len(trajectory.observations)):
            history = trajectory.observations[:index]
            assert history[-1].time_index - history[0].time_index >= 14
            features = _history_family_feature_values(history, params, graph)
            state = _latent_patient_state_values(history)
            assert "lag_family::synthetic_g1::mean_14d" in features
            assert "lag_pathway::synthetic_p2::mean_14d" in features
            nonzero_lag += any(v != 0 for k, v in features.items() if k.endswith("mean_14d"))
            nonzero_volatility += state["latent_state::gi_volatility"] > 0
            checked += 1
    result.update(history_checked_transitions=checked, nonzero_14_day_exposure_transitions=nonzero_lag,
                  nonzero_latent_volatility_transitions=nonzero_volatility)
    warm_pairs = [(t.observations[i - 1], t.observations[i])
                  for t in trajectories for i in range(15, len(t.observations))]
    warm_full = sum(_coupling_transition_weight(a.symptoms, b.symptoms) == 1 for a, b in warm_pairs)
    result["after_history_warmup"] = {
        "total_transitions": len(warm_pairs), "full_weight_transitions": warm_full,
        "downweighted_transitions": len(warm_pairs) - warm_full,
        "fraction_full_weight": warm_full / len(warm_pairs),
    }
    return result


MODES = {"combined": ("gi_to_mh", "combined"), "direct_only": ("gi_to_mh", "direct"),
         "mediated_only": ("gi_to_mh", "mediated"), "reverse": ("mh_to_gi", "combined"),
         "reverse_direct_only": ("mh_to_gi", "direct"), "reverse_mediated_only": ("mh_to_gi", "mediated")}


def existing_metrics(trajectories, model):
    result = {}
    for name, (direction, mode) in MODES.items():
        slope, spearman, total, used = _explicit_coupling_pair_metrics(
            trajectories, model, adapt_patients=False, direction=direction, mode=mode)
        result[name] = {"coupling_slope": slope, "coupling_spearman": spearman,
                        "transition_count": total, "usable_transition_count": used}
    return result


def evaluate_existing_recommender(dataset, trajectories, model, alpha=0.5, llm_client=None, diagnostic=False,
                                   adapt_patients=False, food_response_prior=None,
                                   food_response_mode="signed", patient_adaptation="scale", coefficient_prior=None, personalizer=None,
                                   residual_gate=None, candidate_calibrator=None, candidate_scaler=None, oracle_alpha=0.5):
    """Evaluate recommendations with optional prefix-only patient adaptation."""
    _food_response_candidates(food_response_mode)
    if patient_adaptation not in ("scale", "coefficients", "native", "population", "ridge_residual", "hierarchical", "hierarchical_temporal", "hierarchical_residual"):
        raise ValueError("Unknown patient adaptation method")
    if personalizer is None and adapt_patients and patient_adaptation in ("coefficients", "hierarchical", "hierarchical_temporal", "hierarchical_residual") and coefficient_prior is None:
        raise ValueError("Coefficient adaptation requires a training-only prior")
    foods = food_library()
    rows = []
    squared_error = {"gi": 0.0, "mh": 0.0}
    value_counts = {"gi": 0, "mh": 0}
    constant_food_regret = {food.food_id: 0.0 for food in foods}
    for trajectory in trajectories:
        for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
            previous, target = trajectory.observations[index - 1:index + 1]
            prefix = PatientTrajectory(patient_id=trajectory.patient_id,
                                       observations=trajectory.observations[:index])
            counterfactual_head = model if getattr(model, "version", None) == "counterfactual_heads_v1" else None
            adaptation_source = counterfactual_head.base_model if counterfactual_head is not None else model
            working_model = (personalizer.for_patient(prefix)
                             if personalizer is not None else
                             residual_adaptation_model.adapt(adaptation_source, prefix, coefficient_prior, diagnostic=diagnostic)
                             if adapt_patients and patient_adaptation == "hierarchical_residual" else
                             temporal_adaptation_model.adapt(model, prefix, coefficient_prior)
                             if adapt_patients and patient_adaptation == "hierarchical_temporal" else
                             hierarchical_adaptation_model.adapt(model, prefix, coefficient_prior)
                             if adapt_patients and patient_adaptation == "hierarchical" else
                             patient_adaptation_model.adapt(model, prefix, coefficient_prior)
                             if adapt_patients and patient_adaptation == "coefficients" else
                             _PatientFoodResponseModel(
                model, _estimate_patient_food_response_scale(
                    model, prefix,
                    (food_response_prior or {}).get("mean", 1.0),
                    (food_response_prior or {}).get("variance", 0.25),
                    food_response_mode=food_response_mode,
                    prior_strength=(food_response_prior or {}).get("prior_strength", 0.0)))
                             if adapt_patients else model)
            if counterfactual_head is not None and adapt_patients and patient_adaptation == "hierarchical_residual":
                from .counterfactual_heads import CounterfactualHeadModel
                working_model = CounterfactualHeadModel(
                    working_model, counterfactual_head.shared, counterfactual_head.interaction,
                    counterfactual_head.embedding, counterfactual_head.feature_mean,
                    counterfactual_head.feature_scale)
            # Match weighted joint burden without an additional anchor penalty.
            # History still informs prediction and prefix adaptation.
            recommender = DigestRecommender(model=working_model, alpha=alpha, rollout_horizon=1,
                                         llm_top_k=len(foods), use_anchor_delta_objective=False)
            recommendation = recommender.recommend(foods, previous.symptoms, previous.context,
                                                   history=trajectory.observations[:index], llm_client=llm_client)
            predicted_objectives = {score.food.food_id: score.objective
                                    for score in recommendation.ranked_candidates}
            population_recommender = DigestRecommender(model=model, alpha=alpha, rollout_horizon=1,
                                                     llm_top_k=len(foods), use_anchor_delta_objective=False)
            population_scores = population_recommender.recommend(
                foods, previous.symptoms, previous.context,
                history=trajectory.observations[:index], llm_client=None)
            population_objectives = {score.food.food_id: score.objective
                                     for score in population_scores.ranked_candidates}
            gate_values = {}
            calibration_corrections = {}
            if residual_gate is not None:
                calibrated = {}
                for food_id, adapted_value in predicted_objectives.items():
                    features = residual_calibration.feature_vector(
                        food_id, previous, index, population_objectives[food_id],
                        adapted_value - population_objectives[food_id])
                    gate_values[food_id] = residual_gate.gate(features)
                    calibrated[food_id] = residual_gate.calibrated(
                        population_objectives[food_id], adapted_value, features)
                predicted_objectives = calibrated
            if candidate_calibrator is not None:
                calibrated = {}
                for food_id, base_value in predicted_objectives.items():
                    features = residual_calibration.feature_vector(
                        food_id, previous, index, population_objectives[food_id],
                        base_value - population_objectives[food_id])
                    calibration_corrections[food_id] = candidate_calibrator.correction(features)
                    calibrated[food_id] = base_value + calibration_corrections[food_id]
                predicted_objectives = calibrated
            candidate_scales = {}
            if candidate_scaler is not None:
                calibrated = {}
                for food_id, adapted_value in predicted_objectives.items():
                    scale = candidate_scaler.scale(food_id)
                    candidate_scales[food_id] = scale
                    calibrated[food_id] = population_objectives[food_id] + scale * (adapted_value - population_objectives[food_id])
                predicted_objectives = calibrated
            best_predicted = min(predicted_objectives.values())
            tied_best = sum(int(abs(value - best_predicted) <= 1e-12)
                            for value in predicted_objectives.values())
            factual_model = working_model
            if getattr(working_model, "version", None) == "counterfactual_heads_v1":
                factual_model = working_model.base_model
            predicted = factual_model.rollout_do_risk(
                [target.food], previous.symptoms, previous.context, history=prefix.observations)[0]
            for domain in ("gi", "mh"):
                for symptom, value in getattr(target.symptoms, domain).items():
                    squared_error[domain] += (getattr(predicted, domain)[symptom] - value) ** 2
                    value_counts[domain] += 1
            if llm_client is not None and recommendation.selection_source != "llm":
                raise RuntimeError("Requested LLM did not select a food; refusing model-only fallback")
            chosen = min(predicted_objectives, key=lambda food_id: (predicted_objectives[food_id], food_id))
            # Consult oracle outcomes only after making the recommendation.
            label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, foods, oracle_alpha)
            realized = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id],
                                                   record, foods, oracle_alpha, noise_mode="realized")
            objectives = label["candidate_objectives"]
            optimal = float(label["optimal_objective"])
            for food_id, value in objectives.items():
                constant_food_regret[food_id] += max(0.0, value - optimal)
            rows.append({"patient_id": trajectory.patient_id, "target_index": index,
                         "predicted_objective": predicted_objectives[chosen],
                         "predicted_objectives": predicted_objectives,
                         "population_objectives": population_objectives,
                         "residual_objectives": {food_id: predicted_objectives[food_id] - population_objectives[food_id]
                                                  for food_id in predicted_objectives},
                         "gate_values": gate_values if residual_gate is not None else None,
                         "calibration_corrections": calibration_corrections if candidate_calibrator is not None else None,
                         "candidate_scales": candidate_scales if candidate_scaler is not None else None,
                         "oracle_objectives": objectives,
                         "oracle_label_version": label["label_version"],
                         "realized_oracle_optimal_food_id": realized["optimal_food_id"],
                         "realized_hit": chosen == realized["optimal_food_id"],
                         "realized_regret": max(0.0, realized["candidate_objectives"][chosen] - realized["optimal_objective"]),
                         "prefix_length": index,
                         "prefix_food_ids": [o.food.food_id for o in prefix.observations],
                         "prefix_c1_exposure": sum(o.food.compounds.get("synthetic_c1", 0.0) for o in prefix.observations),
                         "prefix_c2_exposure": sum(o.food.compounds.get("synthetic_c2", 0.0) for o in prefix.observations),
                         "tied_best_count": tied_best,
                         "oracle_optimal_food_id": label["optimal_food_id"],
                         "model_food_id": chosen, "hit": chosen == label["optimal_food_id"],
                         "model_objective": objectives[chosen], "oracle_optimal_objective": optimal,
                         "regret": max(0.0, objectives[chosen] - optimal),
                         "observed_food_id": target.food.food_id,
                         "selection_source": recommendation.selection_source,
                         "llm_rationale": recommendation.llm_rationale,
                         "food_response_scale": (working_model.food_response_scale
                                                 if adapt_patients and patient_adaptation == "scale" else None),
                         "patient_coefficients": (working_model.coefficients.tolist()
                                                  if (personalizer is not None or (adapt_patients and patient_adaptation in ("coefficients", "hierarchical", "hierarchical_temporal", "hierarchical_residual"))) and hasattr(working_model, "coefficients") else None),
                         "posterior_diagnostics": getattr(working_model, "posterior_diagnostics", None),
                         "model_rank": 1 + sorted(objectives, key=lambda food_id: (objectives[food_id], food_id)).index(chosen)})
    if not rows:
        return {"oracle_label_version": RECOMMENDATION_LABEL_VERSION, "count": 0, "top1_accuracy": 0.0, "mean_regret": 0.0, "observed_action_optimal_fraction": 0.0}
    return {"oracle_label_version": RECOMMENDATION_LABEL_VERSION,
            "realized_top1_accuracy": mean(row["realized_hit"] for row in rows),
            "realized_mean_regret": mean(row["realized_regret"] for row in rows),
            "count": len(rows), "top1_accuracy": sum(row["hit"] for row in rows) / len(rows),
            "mean_regret": mean(row["regret"] for row in rows),
            "observed_action_optimal_fraction": mean(row["observed_food_id"] == row["oracle_optimal_food_id"] for row in rows),
            "mean_model_rank": mean(row["model_rank"] for row in rows),
            "choice_counts": {food.food_id: sum(row["model_food_id"] == food.food_id for row in rows)
                              for food in foods},
            "tied_best_fraction": mean(float(row["tied_best_count"] > 1) for row in rows),
            "constant_food_mean_regret": {food_id: total / len(rows)
                                          for food_id, total in constant_food_regret.items()},
            "adapt_patients": adapt_patients,
            "patient_adaptation": patient_adaptation,
            "recommendation_objective": "weighted_joint_burden",
            "recommendation_version": ADAPTATION_VERSION,
            "recommendation_model": ("longitudinal_population_plus_" + personalizer.config.method if personalizer is not None
                                     else "hierarchical_temporal_observed_dynamics" if adapt_patients and patient_adaptation == "hierarchical_temporal"
                                     else "hierarchical_observed_dynamics" if adapt_patients and patient_adaptation == "hierarchical"
                                     else "population_with_" + patient_adaptation if adapt_patients else "population"),
            "prediction_rmse": {domain: (squared_error[domain] / max(value_counts[domain], 1)) ** 0.5
                                for domain in ("gi", "mh")},
            "food_response_mode": food_response_mode,
            "selection_source_counts": {source: sum(row.get("selection_source") == source for row in rows)
                                        for source in ("model", "llm")}, "rows": rows}


def oracle_response_comparison(dataset, trajectories, model):
    """Supplement existing metrics with like-for-like mechanism-removal responses.

    Oracle responses keep factual states and noise fixed; they are controlled
    one-step removals, not a resimulation of the trajectory under another SCM.
    """
    result = {}
    foods = {food.food_id: food for food in food_library()}
    for name, (direction, mode) in MODES.items():
        coefficients = asdict(dataset.config.coupling)
        for mechanism in ("direct", "mediated"):
            if mode in ("combined", mechanism):
                coefficients[f"{direction}_{mechanism}"] = 0.0
        ablated_config = replace(dataset.config, coupling=Coupling(**coefficients))
        ablated_model = _explicit_coupling_ablated_model(model, direction=direction, mode=mode)
        oracle_effects, fitted_effects, mature_oracle, mature_fitted = [], [], [], []
        for trajectory in trajectories:
            for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
                previous, target = trajectory.observations[index - 1:index + 1]
                history = trajectory.observations[:index]
                args = (dataset.patients[trajectory.patient_id], record, foods[record.action_id])
                factual = structural_outcome(dataset.config, *args)
                removed = structural_outcome(ablated_config, *args)
                full = _predict_transition_risk(model, previous, target, history, trajectory.patient_id)
                ablated = _predict_transition_risk(ablated_model, previous, target, history, trajectory.patient_id)
                if direction == "gi_to_mh":
                    truth = factual.mh["fatigue"] - removed.mh["fatigue"]
                    effect = full.mh_burden - ablated.mh_burden
                else:
                    truth = factual.gi["abdominal_pain"] - removed.gi["abdominal_pain"]
                    effect = mean(full.gi.values()) - mean(ablated.gi.values())
                oracle_effects.append(truth)
                fitted_effects.append(effect)
                if index >= 15:
                    mature_oracle.append(truth)
                    mature_fitted.append(effect)
        def summarize(truth, fitted):
            return {"count": len(truth), "oracle_mean_response": mean(truth),
                    "model_mean_response": mean(fitted), "model_mean_absolute_response": mean(map(abs, fitted)),
                    "response_mae": mean(abs(a - b) for a, b in zip(truth, fitted)),
                    "response_spearman": _spearman(truth, fitted),
                    "model_response_variance": pvariance(fitted),
                    "model_positive_fraction": mean(v > 1e-12 for v in fitted),
                    "oracle_nonzero_fraction": mean(abs(v) > 1e-12 for v in truth)}
        result[name] = {"all_transitions": summarize(oracle_effects, fitted_effects),
                        "full_history_transitions": summarize(mature_oracle, mature_fitted)}
    return result


ESTIMAND_NOTE = (
    "Structural coefficients multiply burden or burden times pathway support on the simulator logit scale. "
    "Existing coupling_slope is Cov(model ablation response, observed signed destination change) / "
    "Var(model ablation response), without transition weights. It is neither a structural coefficient "
    "nor a causal effect estimate; its sign need not match a positive structural coefficient, and a near-zero "
    "response variance can give unstable slopes (or the repository's zero sentinel). Spearman is also "
    "against observed change. Use oracle response comparisons for null/sign/direction/separation assessment; "
    "these retain factual history and noise. Combined responses need not equal direct plus mediated "
    "responses because of the sigmoid. Latent history, correlated features, nuisance heterogeneity, "
    "class weighting, population initialization and auxiliary delta losses can prevent exact recovery. "
    "No coefficient-recovery or causal-identification claim is made."
)


def run_benchmark(dataset, directory, fit_config=FitConfig(), progress=None, llm_models=None,
                  food_response_mode="signed", llm_adapt_patients=True, patient_adaptation="hierarchical"):
    if patient_adaptation not in ("scale", "coefficients", "hierarchical", "hierarchical_temporal"):
        raise ValueError("Unknown patient adaptation method")
    _food_response_candidates(food_response_mode)
    llm_clients = {path: FrozenLocalHFRecommendationClient(path) for path in (llm_models or [])}
    for path, client in llm_clients.items():
        if progress:
            progress(f"checking LLM {path}")
        if not client.available():
            raise RuntimeError(f"Requested LLM could not load: {path}: {client.error}")
    root = Path(directory)
    dataset.save(root)
    train, validation, test = dataset.splits()
    config = {"components": asdict(benchmark_components()), "fitting": asdict(fit_config),
              "adaptation_version": ADAPTATION_VERSION,
              "patient_adaptation": patient_adaptation,
              "recommendation_objective": "weighted_joint_burden",
              "recommendation_version": ADAPTATION_VERSION,
              "food_response_mode": food_response_mode, "llm_adapt_patients": llm_adapt_patients,
              "llm_models": list(llm_models or []),
              "adapt_patients": False, "coupling_warmup_epochs": 0, "checkpoint": "fixed_final_epoch",
              "initialization": "PatientParameters.from_population(train); no oracle initialization",
              "shuffle": False, "split_seed": dataset.config.seed,
              "cohort_handling": "no real cohort flags; neutral nhanes fallback; offsets and proxy disabled",
              "loss_constants": {"gi_burden": GI_BURDEN_LOSS_WEIGHT, "mh_burden": MH_BURDEN_LOSS_WEIGHT,
                                 "mh": MH_LOSS_WEIGHT, "cross_domain_burden_aux": CROSS_DOMAIN_BURDEN_AUX_WEIGHT}}
    source_root = Path(__file__).resolve().parents[1]
    config["python_version"] = platform.python_version()
    config["source_sha256"] = {str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [source_root / "model.py", source_root / "evaluation.py",
                                            source_root / "schemas.py", source_root / "knowledge_graph.py",
                                            *sorted((source_root / "synthetic").glob("*.py"))]}
    (root / "model_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    model = fit_observed(train, fit_config, progress)
    assert asdict(model.component_config) == config["components"]
    food_response_prior = (_estimate_population_food_response_prior(model, train, food_response_mode)
                           if patient_adaptation == "scale" else None)
    coefficient_prior = (temporal_adaptation_model.fit_prior(model, train)
                         if patient_adaptation == "hierarchical_temporal" else
                         hierarchical_adaptation_model.fit_prior(model, train)
                         if patient_adaptation == "hierarchical" else
                         patient_adaptation_model.fit_prior(model, train)
                         if patient_adaptation == "coefficients" else None)
    config["coefficient_prior"] = coefficient_prior
    config["food_response_prior"] = food_response_prior
    (root / "model_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    model.save(root / "model.json")
    # The trainer uses a fixed epoch budget rather than validation-based
    # early stopping; expose this final checkpoint under an explicit name.
    model.save(root / "best_model.json")
    result = {"ground_truth": asdict(dataset.config.coupling), "estimand_note": ESTIMAND_NOTE,
              "diagnostics": {"all": transition_diagnostics(dataset.observed)}, "evaluation": {}}
    for name, group in (("train", train), ("validation", validation), ("test", test)):
        result["diagnostics"][name] = transition_diagnostics(group)
    for name, group in (("validation", validation), ("test", test)):
        if progress:
            progress(f"evaluating {name}")
        result["evaluation"][name] = {"existing_ablation_metrics": existing_metrics(group, model),
                                       "oracle_response_comparison": oracle_response_comparison(dataset, group, model),
                                       "existing_recommender": evaluate_existing_recommender(dataset, group, model),
                                       "existing_recommender_adapted": evaluate_existing_recommender(
                                           dataset, group, model, adapt_patients=True,
                                           food_response_prior=food_response_prior, food_response_mode=food_response_mode,
                                           patient_adaptation=patient_adaptation, coefficient_prior=coefficient_prior)}
        for path, client in llm_clients.items():
            key = f"frozen_hf_llm::{path}"
            if client.available():
                result["evaluation"][name][key] = evaluate_existing_recommender(
                    dataset, group, model, llm_client=client, adapt_patients=llm_adapt_patients,
                    food_response_prior=food_response_prior, food_response_mode=food_response_mode,
                    patient_adaptation=patient_adaptation, coefficient_prior=coefficient_prior)
            else:
                result["evaluation"][name][key] = {"available": False, "error": client.error}
    result["secondary_raw_parameters"] = {name: getattr(model.parameters, name) for name in
        ("rho", "rho_mh_burden", "omega_mh", "omega_mh_burden", "psi", "psi_gi_burden", "omega_gi", "omega_gi_burden")}
    (root / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result
