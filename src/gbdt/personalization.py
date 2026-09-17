"""Personalization of a fixed graph-informed longitudinal population backbone.

Residual policies correct every symptom and burden logit. No standalone outcome
predictor is fitted here. All calibration uses training patients; patient updates
use completed observed transitions only. Simulated rollout outcomes never update
the posterior. State/coefficients-at-step hooks permit future dynamic extensions
without treating the current observed summaries as learned latent states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from typing import Protocol

import numpy as np

from .model import JointSymptomRiskModel, _logit, _sigmoid, _symptom_burden, _mh_burden
from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, RiskVector, SymptomState

VERSION = "longitudinal_residual_v1"
METHODS = ("population", "native", "ridge_residual", "hierarchical_residual")


class LongitudinalPredictor(Protocol):
    """Shared surface used by forecasting and food recommendation."""
    def predict_next_risk(self, food, previous_symptoms, context=None, history=None, **kwargs) -> RiskVector: ...
    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None) -> list[RiskVector]: ...


@dataclass(frozen=True)
class PersonalizationConfig:
    method: str = "hierarchical_residual"
    ridge_strength: float = 1.0
    em_iterations: int = 30
    native_epochs: int = 8
    native_learning_rate: float = 0.01
    native_prior_strength: float = 0.5

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown personalization method: {self.method}")
        if not np.isfinite(self.ridge_strength) or self.ridge_strength <= 0:
            raise ValueError("ridge_strength must be finite and positive")
        if self.em_iterations < 1 or self.native_epochs < 1:
            raise ValueError("Personalization iteration budgets must be positive")


@dataclass(frozen=True)
class PredictionContext:
    """Information available at one observed or simulated decision point."""
    food: FoodItem
    previous_symptoms: SymptomState
    context: ContextFeatures
    history: tuple[PatientObservation, ...]


def _validate_trajectory(trajectory):
    if any(b.time_index < a.time_index for a, b in zip(trajectory.observations, trajectory.observations[1:])):
        raise ValueError("Patient observations must be chronologically ordered")


def _signature(model):
    payload = {"parameters": model.parameters.to_dict(), "components": model.component_config.to_dict(),
               "graph": asdict(model.knowledge_graph)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _layout(model, train):
    config = model.component_config
    heads = [{"domain": domain, "kind": "symptom", "name": name}
             for domain, names in (("gi", model.parameters.gi_symptoms), ("mh", model.parameters.mh_symptoms))
             for name in names]
    heads += [{"domain": domain, "kind": "burden", "name": domain + "_burden"} for domain in ("gi", "mh")]
    # The backbone retains all graph blocks. Use one nonredundant food basis for
    # the small correction head, respecting food-feature ablations.
    foods = [o.food for t in train for o in t.observations]
    if config.use_compound_features:
        kind, names = "compound", sorted({name for food in foods for name in food.compounds})
    elif config.use_family_features:
        kind = "family"
        names = sorted({name for food in foods for name in model.parameters.family_exposures(food, model.knowledge_graph)})
    elif config.use_pathway_features:
        kind = "pathway"
        names = sorted({name for food in foods for name in model.knowledge_graph.pathway_activations(food)})
    else:
        kind, names = "compound", []
    features = [{"kind": "intercept"}] + [{"kind": kind, "name": name} for name in names]
    food_features = list(features[1:])
    states = []
    if config.use_temporal_recurrence or config.gi_to_mh_enabled() or config.mh_to_gi_enabled():
        states = [{"kind": "state", "source_domain": head["domain"], "name": head["name"]}
                  for head in heads if head["kind"] == "symptom"]
        features += states
    if config.use_context_variables:
        contexts = sorted({name for t in train for o in t.observations for name in o.context.values
                           if config.use_time_features or ("time_gap" not in name and "time_index" not in name)})
        features += [{"kind": "context", "name": name} for name in contexts]
    features += [{"kind": "interaction", "source_domain": state["source_domain"],
                  "name": state["name"], "food": food} for state in states for food in food_features]
    mask = np.ones((len(features), len(heads)))
    for j, feature in enumerate(features):
        source = feature.get("source_domain")
        if source is None:
            continue
        for k, head in enumerate(heads):
            allowed = (config.use_temporal_recurrence if source == head["domain"] else
                       config.gi_to_mh_enabled() if source == "gi" else config.mh_to_gi_enabled())
            mask[j, k] = float(allowed)
    return heads, features, mask


def _features(model, point, prior):
    families = model.parameters.family_exposures(point.food, model.knowledge_graph)
    pathways = model.knowledge_graph.pathway_activations_from_families(families)

    def value(feature):
        kind = feature["kind"]
        if kind == "intercept": return 1.0
        if kind == "compound": return point.food.compounds.get(feature["name"], 0.0)
        if kind == "family": return families.get(feature["name"], 0.0)
        if kind == "pathway": return pathways.get(feature["name"], 0.0)
        if kind == "context": return point.context.values.get(feature["name"], 0.0)
        state = getattr(point.previous_symptoms, feature["source_domain"]).get(feature["name"], 0.0)
        return state * value(feature["food"]) if kind == "interaction" else state

    return np.asarray([value(feature) for feature in prior["features"]], dtype=float)


def _flatten_logits(logits, heads):
    gi, mh, gi_burden, mh_burden = logits
    return np.array([(gi if h["domain"] == "gi" else mh)[h["name"]] if h["kind"] == "symptom"
                     else gi_burden if h["domain"] == "gi" else mh_burden for h in heads])


def _observed_system(model, trajectory, prior):
    """Masked residual likelihood; absent symptom/domain labels are not zeros."""
    _validate_trajectory(trajectory)
    heads = prior["heads"]
    width = len(prior["features"]) * len(heads)
    mask = np.asarray(prior["coefficient_mask"]).ravel()
    matrices, targets = [], []
    for index in range(1, len(trajectory.observations)):
        previous, target = trajectory.observations[index - 1:index + 1]
        point = PredictionContext(target.food, previous.symptoms, previous.context,
                                  tuple(trajectory.observations[:index]))
        population = _flatten_logits(model.predict_next_logits(
            target.food, previous.symptoms, previous.context, history=point.history), heads)
        observed = []
        for head in heads:
            labels = getattr(target.symptoms, head["domain"])
            value = (labels.get(head["name"]) if head["kind"] == "symptom" else
                     (_symptom_burden(labels) if head["domain"] == "gi" else _mh_burden(labels)) if labels else None)
            observed.append(np.nan if value is None else _logit(value))
        observed = np.asarray(observed)
        available = np.isfinite(observed)
        matrix = np.kron(_features(model, point, prior)[None, :], np.eye(len(heads))) * mask
        matrices.append(matrix[available])
        targets.append((observed - population)[available])
    return (np.concatenate(matrices) if matrices else np.empty((0, width)),
            np.concatenate(targets) if targets else np.empty(0))


def _posterior(gram, rhs, mean, covariance, noise):
    precision = np.linalg.solve(covariance, np.eye(len(mean)))
    variance = np.linalg.solve(precision + gram / noise, np.eye(len(mean)))
    return variance @ (precision @ mean + rhs / noise), (variance + variance.T) / 2


def fit_residual_prior(model, train, config):
    if config.method not in ("ridge_residual", "hierarchical_residual"):
        raise ValueError("A residual method is required")
    heads, features, mask = _layout(model, train)
    prior = {"version": VERSION, "method": config.method, "heads": heads, "features": features,
             "coefficient_mask": mask.tolist(), "population_signature": _signature(model),
             "training_patient_ids": [t.patient_id for t in train], "n_patients": len(train),
             "population_components": model.component_config.to_dict()}
    data = [_observed_system(model, t, prior) for t in train]
    data = [(a, y) for a, y in data if len(y)]
    if not data:
        raise ValueError("Residual calibration requires observed training labels")
    size = len(heads) * len(features)
    grams = [a.T @ a for a, y in data]
    rhs = [a.T @ y for a, y in data]
    count = sum(len(y) for _, y in data)
    if config.method == "ridge_residual":
        mean = np.linalg.solve(sum(grams) + config.ridge_strength * np.eye(size), sum(rhs))
        covariance, noise = np.eye(size) / config.ridge_strength, 1.0
    else:
        mean, covariance, noise = np.zeros(size), np.eye(size), 0.15
        for _ in range(config.em_iterations):
            fitted = [_posterior(g, r, mean, covariance, noise) for g, r in zip(grams, rhs)]
            mean = np.mean([b for b, _ in fitted], axis=0)
            covariance = sum(v + np.outer(b - mean, b - mean) for b, v in fitted) / len(fitted)
            covariance = (covariance + covariance.T) / 2 + 1e-6 * np.eye(size)
            noise = max(sum(float(np.sum((y - a @ b) ** 2)) + float(np.trace(g @ v))
                            for (a, y), (b, v), g in zip(data, fitted, grams)) / count, 1e-6)
    prior.update(coefficients=mean.reshape(len(features), len(heads)).tolist(),
                 coefficient_covariance=covariance.tolist(), noise_variance=noise,
                 training_value_count=count, calibration=asdict(config))
    return prior


class ResidualPersonalizedModel:
    """A population predictor plus corrections; coefficients stay fixed in rollouts."""
    def __init__(self, population_model, prior, coefficients, covariance=None):
        self.population_model = population_model
        self.prior = prior
        self.coefficients = np.asarray(coefficients)
        self.coefficient_covariance = covariance

    def __getattr__(self, name):
        return getattr(self.population_model, name)

    def patient_state_at(self, point: PredictionContext):
        """Extension point for a future evolving state. No learned state today."""
        return None

    def coefficients_at(self, point: PredictionContext, patient_state):
        """Extension point for future B_i,t; currently a static posterior mean."""
        return self.coefficients

    def predict_next_logits(self, food, previous_symptoms, context=None, history=None, remove_families=None):
        point = PredictionContext(food, previous_symptoms, context or ContextFeatures(), tuple(history or ()))
        # Use the same ablated exposure for the backbone and residual food basis.
        if remove_families:
            point = replace(point, food=replace(food, compounds={c: dose for c, dose in food.compounds.items()
                if not (set(self.knowledge_graph.prior_family_weights(c)) & set(remove_families))}))
        base = self.population_model.predict_next_logits(
            point.food, previous_symptoms, context, history=point.history)
        coefficients = self.coefficients_at(point, self.patient_state_at(point))
        delta = _features(self.population_model, point, self.prior) @ (
            coefficients * np.asarray(self.prior["coefficient_mask"]))
        gi, mh, gb, mb = base
        gi, mh = dict(gi), dict(mh)
        for head, value in zip(self.prior["heads"], delta):
            if head["kind"] == "symptom":
                (gi if head["domain"] == "gi" else mh)[head["name"]] += float(value)
            elif head["domain"] == "gi": gb += float(value)
            else: mb += float(value)
        return gi, mh, gb, mb

    def predict_next_risk(self, food, previous_symptoms, context=None, history=None, remove_families=None):
        gi, mh, gb, mb = self.predict_next_logits(food, previous_symptoms, context, history, remove_families)
        return RiskVector({k: _sigmoid(v) for k, v in gi.items()}, {k: _sigmoid(v) for k, v in mh.items()},
                          _sigmoid(gb), _sigmoid(mb))

    predict = predict_next_risk
    estimate_do_risk = predict_next_risk

    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
        running = list(history or ())
        output = []
        for food in foods:
            risk = self.predict_next_risk(food, previous_symptoms, context, history=running)
            output.append(risk)
            previous_symptoms = SymptomState(dict(risk.gi), dict(risk.mh))
            running.append(PatientObservation(running[-1].time_index + 1 if running else 1,
                                             food, previous_symptoms, context or ContextFeatures()))
        return output

    def estimate_family_contributions(self, food, previous_symptoms, context=None, history=None):
        base = self.predict_next_risk(food, previous_symptoms, context, history).aggregate()
        result = {}
        for family in self.knowledge_graph.family_exposures(food):
            other = self.predict_next_risk(food, previous_symptoms, context, history,
                                          remove_families={family}).aggregate()
            result[family] = tuple(a - b for a, b in zip(base, other))
        return result


@dataclass
class FittedPersonalizer:
    population_model: JointSymptomRiskModel
    config: PersonalizationConfig
    prior: dict | None = None

    def __post_init__(self):
        if self.config.method in ("ridge_residual", "hierarchical_residual"):
            if (not self.prior or self.prior.get("version") != VERSION
                    or self.prior.get("method") != self.config.method
                    or self.prior.get("population_signature") != _signature(self.population_model)):
                raise ValueError("Personalization requires a matching trained prior and population backbone")

    @classmethod
    def fit(cls, model, train, config=PersonalizationConfig()):
        if len({t.patient_id for t in train}) != len(train):
            raise ValueError("Training patient IDs must be unique")
        prior = (fit_residual_prior(model, train, config)
                 if config.method in ("ridge_residual", "hierarchical_residual") else None)
        return cls(model, config, prior)

    def for_patient(self, prefix: PatientTrajectory) -> LongitudinalPredictor:
        _validate_trajectory(prefix)
        if self.config.method == "population":
            return self.population_model
        if self.config.method == "native":
            if len(prefix.observations) < 2:
                return self.population_model
            return self.population_model.adapt_to_patient(
                prefix, epochs=self.config.native_epochs, learning_rate=self.config.native_learning_rate,
                prior_strength=self.config.native_prior_strength)
        a, y = _observed_system(self.population_model, prefix, self.prior)
        mean = np.asarray(self.prior["coefficients"]).ravel()
        covariance = np.asarray(self.prior["coefficient_covariance"])
        if len(y):
            mean, covariance = _posterior(a.T @ a, a.T @ y, mean, covariance, self.prior["noise_variance"])
        return ResidualPersonalizedModel(self.population_model, self.prior,
                                        mean.reshape(-1, len(self.prior["heads"])), covariance)
