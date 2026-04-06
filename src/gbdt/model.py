from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from math import exp, log
from pathlib import Path

from .knowledge_graph import MechanisticKnowledgeGraph
from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, RiskVector, SymptomState

SHORT_HORIZON_MH_ITEMS = (
    "sleep_disturbance",
    "fatigue",
    "appetite_change",
    "concentration_difficulty",
)

MH_LOSS_WEIGHT = 1.0


@dataclass(slots=True, frozen=True)
class StructuralEquation:
    node: str
    parents: tuple[str, ...]
    noise: str
    link: str = "sigmoid"


@dataclass(slots=True, frozen=True)
class AbductionResult:
    symptom_noise: dict[str, float]
    food_noise: float | None = None


@dataclass(slots=True)
class TreatmentAssignmentModel:
    weights: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def _pair_features(
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None,
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> dict[str, float]:
        previous_food = history[-1].food if history else None
        previous_families = knowledge_graph.family_exposures(previous_food) if previous_food is not None else {}
        families = knowledge_graph.family_exposures(food)
        pathways = knowledge_graph.pathway_activations(food)
        gi_burden = _symptom_burden(previous_symptoms.gi)
        mh_burden = _symptom_burden(previous_symptoms.mh)
        joint_burden = gi_burden + mh_burden
        similarity = _cosine_similarity(families, previous_families) if previous_families else 0.0
        features: dict[str, float] = {
            "bias": 1.0,
            "food_similarity": similarity,
            "prev_gi_burden": gi_burden,
            "prev_mh_burden": mh_burden,
            "prev_joint_burden": joint_burden,
        }
        for family, value in families.items():
            features[f"fam::{family}"] = value
            features[f"fam::{family}__x_prev_gi"] = value * gi_burden
            features[f"fam::{family}__x_prev_mh"] = value * mh_burden
            features[f"fam::{family}__x_prev_joint"] = value * joint_burden
        for pathway, value in pathways.items():
            features[f"path::{pathway}"] = value
            features[f"path::{pathway}__x_prev_joint"] = value * joint_burden
        for name, value in (context.values if context is not None else {}).items():
            features[f"ctx::{name}"] = value
            for family, exposure in families.items():
                features[f"fam::{family}__x_ctx::{name}"] = exposure * value
        return _stabilize_dict(features)

    def utility(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None,
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> float:
        features = self._pair_features(food, previous_symptoms, context, history, knowledge_graph)
        return sum(self.weights.get(name, 0.0) * value for name, value in features.items())

    def distribution(
        self,
        candidate_foods: list[FoodItem],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None,
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> dict[str, float]:
        if not candidate_foods:
            return {}
        logits = {
            food.food_id: self.utility(food, previous_symptoms, context, history, knowledge_graph)
            for food in candidate_foods
        }
        shift = max(logits.values())
        weights = {food_id: exp(value - shift) for food_id, value in logits.items()}
        total = sum(weights.values())
        return {food_id: weight / max(total, 1e-12) for food_id, weight in weights.items()}

    @classmethod
    def fit(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
        *,
        candidate_foods: list[FoodItem] | None = None,
        epochs: int = 80,
        learning_rate: float = 0.05,
        negatives_per_observation: int = 8,
        l2_strength: float = 0.001,
    ) -> "TreatmentAssignmentModel":
        available_foods = list(candidate_foods or [])
        if not available_foods:
            deduped: dict[str, FoodItem] = {}
            for trajectory in trajectories:
                for observation in trajectory.observations:
                    deduped.setdefault(observation.food.food_id, observation.food)
            available_foods = list(deduped.values())
        rows: list[tuple[dict[str, float], float]] = []
        for previous, current, history in _iter_population_transition_targets(trajectories):
            negatives = [
                food
                for food in available_foods
                if food.food_id != current.food.food_id
            ][:negatives_per_observation]
            rows.append(
                (cls._pair_features(current.food, previous.symptoms, previous.context, history, knowledge_graph), 1.0)
            )
            for food in negatives:
                rows.append(
                    (cls._pair_features(food, previous.symptoms, previous.context, history, knowledge_graph), 0.0)
                )
        weights: dict[str, float] = {}
        if not rows:
            return cls(weights=weights)
        for _ in range(epochs):
            gradient: dict[str, float] = {}
            for features, label in rows:
                linear = sum(weights.get(name, 0.0) * value for name, value in features.items())
                prediction = _sigmoid(linear)
                error = prediction - label
                for name, value in features.items():
                    gradient[name] = gradient.get(name, 0.0) + error * value
            scale = 1.0 / len(rows)
            for name, value in gradient.items():
                weights[name] = weights.get(name, 0.0) - learning_rate * (
                    scale * value + l2_strength * weights.get(name, 0.0)
                )
        return cls(weights=weights)

    def to_dict(self) -> dict[str, object]:
        return {"weights": self.weights}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "TreatmentAssignmentModel":
        return cls(weights={str(k): float(v) for k, v in dict(payload.get("weights", {})).items()})


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + exp(-value))
    positive = exp(value)
    return positive / (1.0 + positive)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    return sum(left[key] * right[key] for key in set(left).intersection(right))


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    overlap = set(left).intersection(right)
    if not overlap:
        return 0.0
    dot = sum(left[key] * right[key] for key in overlap)
    left_norm = sum(value * value for value in left.values()) ** 0.5
    right_norm = sum(value * value for value in right.values()) ** 0.5
    return dot / max(left_norm * right_norm, 1e-9)


def _copy_nested_dict(value: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {key: dict(inner) for key, inner in value.items()}


def _log_loss(label: float, prediction: float) -> float:
    bounded = min(max(prediction, 1e-9), 1.0 - 1e-9)
    return -(label * log(bounded) + (1.0 - label) * log(1.0 - bounded))


def _logit(probability: float) -> float:
    bounded = min(max(probability, 1e-6), 1.0 - 1e-6)
    return log(bounded / (1.0 - bounded))


def _stabilize_value(value: float) -> float:
    if -1.0 <= value <= 1.0:
        return value
    return (1.0 if value >= 0 else -1.0) * log(1.0 + abs(value))


def _stabilize_dict(values: dict[str, float]) -> dict[str, float]:
    return {key: _stabilize_value(value) for key, value in values.items()}


def _bounded_prior_update(
    current: float,
    prior: float,
    step: float,
    *,
    min_value: float = 0.0,
) -> float:
    updated = current - step
    allowed_deviation = max(0.1, 0.5 * abs(prior))
    lower = max(min_value, prior - allowed_deviation)
    upper = prior + allowed_deviation
    if updated < lower:
        return lower
    if updated > upper:
        return upper
    return updated


def _compute_positive_class_weights(
    trajectories: list[PatientTrajectory],
    domain: str,
) -> dict[str, float]:
    positives: dict[str, float] = {}
    totals: dict[str, float] = {}
    for _previous, observation, _history in _iter_population_transition_targets(trajectories):
        symptoms = observation.symptoms.gi if domain == "gi" else observation.symptoms.mh
        for name, value in symptoms.items():
            totals[name] = totals.get(name, 0.0) + 1.0
            positives[name] = positives.get(name, 0.0) + value
    for trajectory in trajectories:
        if any(total > 0.0 for total in totals.values()):
            break
        for observation in trajectory.observations:
            symptoms = observation.symptoms.gi if domain == "gi" else observation.symptoms.mh
            for name, value in symptoms.items():
                totals[name] = totals.get(name, 0.0) + 1.0
                positives[name] = positives.get(name, 0.0) + value
    weights: dict[str, float] = {}
    for name, total in totals.items():
        positive = positives.get(name, 0.0)
        negative = max(total - positive, 0.0)
        if positive <= 0:
            weights[name] = 1.0
        else:
            weights[name] = min(5.0, max(1.0, negative / positive))
    return weights


def _symptom_burden(values: dict[str, float]) -> float:
    return _mean(list(values.values()))


def _select_short_horizon_mh(values: dict[str, float]) -> dict[str, float]:
    selected = {name: values[name] for name in SHORT_HORIZON_MH_ITEMS if name in values}
    return selected or dict(values)


def _mh_burden(values: dict[str, float]) -> float:
    return _symptom_burden(_select_short_horizon_mh(values))


def _history_feature_values(history: list[PatientObservation]) -> dict[str, float]:
    if not history:
        return {
            "hist_len": 0.0,
            "hist_gi_mean": 0.0,
            "hist_mh_mean": 0.0,
            "hist_joint_mean": 0.0,
            "hist_gi_last": 0.0,
            "hist_mh_last": 0.0,
            "hist_joint_last": 0.0,
            "hist_gi_trend": 0.0,
            "hist_mh_trend": 0.0,
            "hist_joint_trend": 0.0,
        }
    gi_burdens = [_symptom_burden(observation.symptoms.gi) for observation in history]
    mh_burdens = [_symptom_burden(observation.symptoms.mh) for observation in history]
    joint_burdens = [gi + mh for gi, mh in zip(gi_burdens, mh_burdens, strict=False)]
    return {
        "hist_len": float(len(history)),
        "hist_gi_mean": _mean(gi_burdens),
        "hist_mh_mean": _mean(mh_burdens),
        "hist_joint_mean": _mean(joint_burdens),
        "hist_gi_last": gi_burdens[-1],
        "hist_mh_last": mh_burdens[-1],
        "hist_joint_last": joint_burdens[-1],
        "hist_gi_trend": gi_burdens[-1] - gi_burdens[-2] if len(gi_burdens) >= 2 else 0.0,
        "hist_mh_trend": mh_burdens[-1] - mh_burdens[-2] if len(mh_burdens) >= 2 else 0.0,
        "hist_joint_trend": joint_burdens[-1] - joint_burdens[-2] if len(joint_burdens) >= 2 else 0.0,
    }


def _engineered_context_feature_names(base_names: set[str]) -> set[str]:
    names = set(base_names)
    names.update(
        {
            "hist_len",
            "hist_gi_mean",
            "hist_mh_mean",
            "hist_joint_mean",
            "hist_gi_last",
            "hist_mh_last",
            "hist_joint_last",
            "hist_gi_trend",
            "hist_mh_trend",
            "hist_joint_trend",
            "pathway_support_gi",
            "pathway_support_mh",
            "pathway_support_cross",
            "hist_gi_last__x_pathway_gi",
            "hist_mh_last__x_pathway_mh",
            "hist_joint_mean__x_pathway_cross",
            "hist_cross_load",
        }
    )
    for name in base_names:
        names.add(f"{name}__sq")
        names.add(f"{name}__x_hist_joint_mean")
    return names


def _compose_model_context(
    base_context_values: dict[str, float],
    history: list[PatientObservation],
    pathway_support: dict[str, float],
) -> dict[str, float]:
    history_features = _history_feature_values(history)
    features = dict(base_context_values)
    features.update(history_features)
    for name, value in list(base_context_values.items()):
        features[f"{name}__sq"] = value * value
        features[f"{name}__x_hist_joint_mean"] = value * history_features["hist_joint_mean"]
    pathway_gi = pathway_support.get("gi", 0.0)
    pathway_mh = pathway_support.get("mh", 0.0)
    features["pathway_support_gi"] = pathway_gi
    features["pathway_support_mh"] = pathway_mh
    features["pathway_support_cross"] = pathway_gi * pathway_mh
    features["hist_gi_last__x_pathway_gi"] = history_features["hist_gi_last"] * pathway_gi
    features["hist_mh_last__x_pathway_mh"] = history_features["hist_mh_last"] * pathway_mh
    features["hist_joint_mean__x_pathway_cross"] = history_features["hist_joint_mean"] * pathway_gi * pathway_mh
    features["hist_cross_load"] = history_features["hist_gi_mean"] * history_features["hist_mh_mean"]
    return _stabilize_dict(features)


def _prepare_population_transitions(
    trajectories: list[PatientTrajectory],
) -> list[tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], list[PatientObservation], dict[str, float]]]:
    transitions: list[
        tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], list[PatientObservation], dict[str, float]]
    ] = []
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            transitions.append(
                (
                    _stabilize_dict(current.food.compounds),
                    previous.symptoms.gi,
                    previous.symptoms.mh,
                    _stabilize_dict(previous.context.values),
                    ordered[:index],
                    {
                        **{f"gi::{name}": value for name, value in current.symptoms.gi.items()},
                        **{f"mh::{name}": value for name, value in current.symptoms.mh.items()},
                        "mh_burden": _mh_burden(current.symptoms.mh),
                        "mh_delta": _mh_burden(current.symptoms.mh) - _mh_burden(previous.symptoms.mh),
                    },
                )
            )
    return transitions


def _prepare_patient_adaptation_transitions(
    trajectory: PatientTrajectory,
    symptom_template: SymptomState,
) -> list[tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], list[PatientObservation], dict[str, float]]]:
    transitions: list[
        tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], list[PatientObservation], dict[str, float]]
    ] = []
    ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
    if not ordered:
        return transitions
    neutral_previous = PatientObservation(
        time_index=0,
        food=FoodItem(food_id="warmup-start", name="warmup-start", compounds={}),
        symptoms=SymptomState(
            gi={name: 0.0 for name in symptom_template.gi},
            mh={name: 0.0 for name in symptom_template.mh},
        ),
        context=ordered[0].context,
    )
    history: list[PatientObservation] = [neutral_previous]
    previous = neutral_previous
    for current in ordered:
        transitions.append(
            (
                _stabilize_dict(current.food.compounds),
                previous.symptoms.gi,
                previous.symptoms.mh,
                _stabilize_dict(current.context.values),
                list(history),
                {
                    **{f"gi::{name}": value for name, value in current.symptoms.gi.items()},
                    **{f"mh::{name}": value for name, value in current.symptoms.mh.items()},
                    "mh_burden": _mh_burden(current.symptoms.mh),
                    "mh_delta": _mh_burden(current.symptoms.mh) - _mh_burden(previous.symptoms.mh),
                },
            )
        )
        history.append(current)
        previous = current
    return transitions


def _iter_population_transition_targets(
    trajectories: list[PatientTrajectory],
) -> list[tuple[PatientObservation, PatientObservation, list[PatientObservation]]]:
    targets: list[tuple[PatientObservation, PatientObservation, list[PatientObservation]]] = []
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            targets.append((previous, current, ordered[:index]))
    return targets


@dataclass(slots=True)
class PatientParameters:
    """Patient-specific parameters for the proposal-aligned SCM."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    compound_family_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    gamma: dict[str, dict[str, float]] = field(default_factory=dict)
    lambda_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    rho: dict[str, dict[str, float]] = field(default_factory=dict)
    psi: dict[str, dict[str, float]] = field(default_factory=dict)
    delta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    delta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    eta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    eta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_mh_burden: dict[str, float] = field(default_factory=dict)
    lambda_mh_burden: dict[str, float] = field(default_factory=dict)
    rho_mh_burden: dict[str, float] = field(default_factory=dict)
    delta_mh_burden: dict[str, float] = field(default_factory=dict)
    eta_mh_burden: dict[str, float] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    intercept_mh_burden: float = 0.0
    gi_class_weight: dict[str, float] = field(default_factory=dict)
    mh_class_weight: dict[str, float] = field(default_factory=dict)

    def clone(self) -> "PatientParameters":
        return PatientParameters(
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            compound_family_weights=_copy_nested_dict(self.compound_family_weights),
            beta_gi=_copy_nested_dict(self.beta_gi),
            beta_mh=_copy_nested_dict(self.beta_mh),
            gamma=_copy_nested_dict(self.gamma),
            lambda_mh=_copy_nested_dict(self.lambda_mh),
            rho=_copy_nested_dict(self.rho),
            psi=_copy_nested_dict(self.psi),
            delta_gi=_copy_nested_dict(self.delta_gi),
            delta_mh=_copy_nested_dict(self.delta_mh),
            eta_gi=_copy_nested_dict(self.eta_gi),
            eta_mh=_copy_nested_dict(self.eta_mh),
            beta_mh_burden=dict(self.beta_mh_burden),
            lambda_mh_burden=dict(self.lambda_mh_burden),
            rho_mh_burden=dict(self.rho_mh_burden),
            delta_mh_burden=dict(self.delta_mh_burden),
            eta_mh_burden=dict(self.eta_mh_burden),
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            intercept_mh_burden=float(self.intercept_mh_burden),
            gi_class_weight=dict(self.gi_class_weight),
            mh_class_weight=dict(self.mh_class_weight),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "gi_symptoms": self.gi_symptoms,
            "mh_symptoms": self.mh_symptoms,
            "compound_family_weights": self.compound_family_weights,
            "beta_gi": self.beta_gi,
            "beta_mh": self.beta_mh,
            "gamma": self.gamma,
            "lambda_mh": self.lambda_mh,
            "rho": self.rho,
            "psi": self.psi,
            "delta_gi": self.delta_gi,
            "delta_mh": self.delta_mh,
            "eta_gi": self.eta_gi,
            "eta_mh": self.eta_mh,
            "beta_mh_burden": self.beta_mh_burden,
            "lambda_mh_burden": self.lambda_mh_burden,
            "rho_mh_burden": self.rho_mh_burden,
            "delta_mh_burden": self.delta_mh_burden,
            "eta_mh_burden": self.eta_mh_burden,
            "intercept_gi": self.intercept_gi,
            "intercept_mh": self.intercept_mh,
            "intercept_mh_burden": self.intercept_mh_burden,
            "gi_class_weight": self.gi_class_weight,
            "mh_class_weight": self.mh_class_weight,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "PatientParameters":
        return cls(
            gi_symptoms=list(payload.get("gi_symptoms", [])),
            mh_symptoms=list(payload.get("mh_symptoms", [])),
            compound_family_weights={
                str(k): dict(v) for k, v in dict(payload.get("compound_family_weights", {})).items()
            },
            beta_gi={str(k): dict(v) for k, v in dict(payload.get("beta_gi", {})).items()},
            beta_mh={str(k): dict(v) for k, v in dict(payload.get("beta_mh", {})).items()},
            gamma={str(k): dict(v) for k, v in dict(payload.get("gamma", {})).items()},
            lambda_mh={str(k): dict(v) for k, v in dict(payload.get("lambda_mh", {})).items()},
            rho={str(k): dict(v) for k, v in dict(payload.get("rho", {})).items()},
            psi={str(k): dict(v) for k, v in dict(payload.get("psi", {})).items()},
            delta_gi={str(k): dict(v) for k, v in dict(payload.get("delta_gi", {})).items()},
            delta_mh={str(k): dict(v) for k, v in dict(payload.get("delta_mh", {})).items()},
            eta_gi={str(k): dict(v) for k, v in dict(payload.get("eta_gi", {})).items()},
            eta_mh={str(k): dict(v) for k, v in dict(payload.get("eta_mh", {})).items()},
            beta_mh_burden={str(k): float(v) for k, v in dict(payload.get("beta_mh_burden", {})).items()},
            lambda_mh_burden={str(k): float(v) for k, v in dict(payload.get("lambda_mh_burden", {})).items()},
            rho_mh_burden={str(k): float(v) for k, v in dict(payload.get("rho_mh_burden", {})).items()},
            delta_mh_burden={str(k): float(v) for k, v in dict(payload.get("delta_mh_burden", {})).items()},
            eta_mh_burden={str(k): float(v) for k, v in dict(payload.get("eta_mh_burden", {})).items()},
            intercept_gi={str(k): float(v) for k, v in dict(payload.get("intercept_gi", {})).items()},
            intercept_mh={str(k): float(v) for k, v in dict(payload.get("intercept_mh", {})).items()},
            intercept_mh_burden=float(payload.get("intercept_mh_burden", 0.0)),
            gi_class_weight={str(k): float(v) for k, v in dict(payload.get("gi_class_weight", {})).items()},
            mh_class_weight={str(k): float(v) for k, v in dict(payload.get("mh_class_weight", {})).items()},
        )

    def l1_shrink_cross_domain(self, amount: float) -> None:
        if amount <= 0:
            return
        for weights in list(self.rho.values()) + list(self.psi.values()):
            for key, value in list(weights.items()):
                if value > amount:
                    weights[key] = value - amount
                elif value < -amount:
                    weights[key] = value + amount
                else:
                    weights[key] = 0.0

    def clip_cross_domain_coupling(self) -> None:
        for weights in list(self.rho.values()) + list(self.psi.values()):
            for key, value in list(weights.items()):
                weights[key] = max(0.0, value)
        for key, value in list(self.rho_mh_burden.items()):
            self.rho_mh_burden[key] = max(0.0, value)

    def family_exposures(
        self,
        food: FoodItem,
        knowledge_graph: MechanisticKnowledgeGraph,
        remove_families: set[str] | None = None,
    ) -> dict[str, float]:
        blocked = remove_families or set()
        families: dict[str, float] = {}
        for compound_id, amount in food.compounds.items():
            weights = self.compound_family_weights.get(compound_id, knowledge_graph.prior_family_weights(compound_id))
            for family, weight in weights.items():
                if family in blocked:
                    continue
                families[family] = families.get(family, 0.0) + amount * weight
        return _stabilize_dict(families)

    def family_exposures_from_compounds(
        self,
        compounds: dict[str, float],
        knowledge_graph: MechanisticKnowledgeGraph,
        remove_families: set[str] | None = None,
    ) -> dict[str, float]:
        return self.family_exposures(
            FoodItem(food_id="intervention", name="intervention", compounds=compounds),
            knowledge_graph,
            remove_families=remove_families,
        )

    def ensure_support(
        self,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> None:
        compounds = sorted(
            {
                compound
                for trajectory in trajectories
                for observation in trajectory.observations
                for compound in observation.food.compounds
            }
        )
        family_names = sorted(
            {
                family
                for compound in compounds
                for family in knowledge_graph.prior_family_weights(compound)
            }
        )
        pathway_names = sorted(
            {
                pathway
                for family in family_names
                for pathway in knowledge_graph.family_to_pathway.get(family, {})
            }
        )
        base_context_names = {
            name
            for trajectory in trajectories
            for observation in trajectory.observations
            for name in observation.context.values
        }
        context_names = sorted(_engineered_context_feature_names(base_context_names))

        for compound in compounds:
            prior = knowledge_graph.prior_family_weights(compound)
            if not prior:
                continue
            self.compound_family_weights.setdefault(compound, {})
            for family, value in prior.items():
                self.compound_family_weights[compound].setdefault(family, value)

        for symptom in self.gi_symptoms:
            self.beta_gi.setdefault(symptom, {})
            self.gamma.setdefault(symptom, {})
            self.psi.setdefault(symptom, {})
            self.delta_gi.setdefault(symptom, {})
            self.eta_gi.setdefault(symptom, {})
            self.intercept_gi.setdefault(symptom, 0.0)
            self.gi_class_weight.setdefault(symptom, 1.0)
            for family in family_names:
                self.beta_gi[symptom].setdefault(family, 0.0)
            for previous_symptom in self.gi_symptoms:
                self.gamma[symptom].setdefault(previous_symptom, 0.0)
            for previous_symptom in self.mh_symptoms:
                self.psi[symptom].setdefault(previous_symptom, 0.0)
            for context_name in context_names:
                self.delta_gi[symptom].setdefault(context_name, 0.0)
            for pathway_name in pathway_names:
                self.eta_gi[symptom].setdefault(pathway_name, 0.0)

        for symptom in self.mh_symptoms:
            self.beta_mh.setdefault(symptom, {})
            self.lambda_mh.setdefault(symptom, {})
            self.rho.setdefault(symptom, {})
            self.delta_mh.setdefault(symptom, {})
            self.eta_mh.setdefault(symptom, {})
            self.intercept_mh.setdefault(symptom, 0.0)
            self.mh_class_weight.setdefault(symptom, 1.0)
            for family in family_names:
                self.beta_mh[symptom].setdefault(family, 0.0)
            for previous_symptom in self.mh_symptoms:
                self.lambda_mh[symptom].setdefault(previous_symptom, 0.0)
            for previous_symptom in self.gi_symptoms:
                self.rho[symptom].setdefault(previous_symptom, 0.0)
            for context_name in context_names:
                self.delta_mh[symptom].setdefault(context_name, 0.0)
            for pathway_name in pathway_names:
                self.eta_mh[symptom].setdefault(pathway_name, 0.0)

        self.intercept_mh_burden = float(self.intercept_mh_burden)
        for family in family_names:
            self.beta_mh_burden.setdefault(family, 0.0)
        for previous_symptom in self.mh_symptoms:
            self.lambda_mh_burden.setdefault(previous_symptom, 0.0)
        for previous_symptom in self.gi_symptoms:
            self.rho_mh_burden.setdefault(previous_symptom, 0.0)
        for context_name in context_names:
            self.delta_mh_burden.setdefault(context_name, 0.0)
        for pathway_name in pathway_names:
            self.eta_mh_burden.setdefault(pathway_name, 0.0)

    @classmethod
    def from_population(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> "PatientParameters":
        if not trajectories:
            raise ValueError("At least one trajectory is required")

        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        compound_family_weights = {
            compound: dict(knowledge_graph.prior_family_weights(compound))
            for compound in {
                compound
                for trajectory in trajectories
                for observation in trajectory.observations
                for compound in observation.food.compounds
            }
            if knowledge_graph.prior_family_weights(compound)
        }

        provisional = cls(
            gi_symptoms=gi_symptoms,
            mh_symptoms=mh_symptoms,
            compound_family_weights=compound_family_weights,
        )
        provisional.ensure_support(trajectories, knowledge_graph)
        family_names = sorted(
            {
                family
                for trajectory in trajectories
                for observation in trajectory.observations
                for family in provisional.family_exposures(observation.food, knowledge_graph)
            }
        )
        pathway_names = sorted(
            {
                pathway
                for family in family_names
                for pathway in knowledge_graph.family_to_pathway.get(family, {})
            }
        )

        transition_targets = _iter_population_transition_targets(trajectories)
        supervised_observations = [current for _previous, current, _history in transition_targets]
        if not supervised_observations:
            supervised_observations = [observation for t in trajectories for observation in t.observations]
        gi_values = {
            symptom: [observation.symptoms.gi.get(symptom, 0.0) for observation in supervised_observations]
            for symptom in gi_symptoms
        }
        mh_values = {
            symptom: [observation.symptoms.mh.get(symptom, 0.0) for observation in supervised_observations]
            for symptom in mh_symptoms
        }
        mh_burden_values = [_mh_burden(observation.symptoms.mh) for observation in supervised_observations]
        exposures_by_family = {
            family: [
                provisional.family_exposures(observation.food, knowledge_graph).get(family, 0.0)
                for observation in supervised_observations
            ]
            for family in family_names
        }

        beta_gi: dict[str, dict[str, float]] = {symptom: {} for symptom in gi_symptoms}
        beta_mh: dict[str, dict[str, float]] = {symptom: {} for symptom in mh_symptoms}
        for symptom in gi_symptoms:
            prevalence = _mean(gi_values[symptom])
            centered_outcome = [value - prevalence for value in gi_values[symptom]]
            for family in family_names:
                exposure_mean = _mean(exposures_by_family[family])
                centered_exposure = [value - exposure_mean for value in exposures_by_family[family]]
                beta_gi[symptom][family] = _mean(
                    [a * b for a, b in zip(centered_exposure, centered_outcome, strict=False)]
                )

        for symptom in mh_symptoms:
            prevalence = _mean(mh_values[symptom])
            centered_outcome = [value - prevalence for value in mh_values[symptom]]
            for family in family_names:
                exposure_mean = _mean(exposures_by_family[family])
                centered_exposure = [value - exposure_mean for value in exposures_by_family[family]]
                beta_mh[symptom][family] = _mean(
                    [a * b for a, b in zip(centered_exposure, centered_outcome, strict=False)]
                )

        parameters = cls(
            gi_symptoms=gi_symptoms,
            mh_symptoms=mh_symptoms,
            compound_family_weights=compound_family_weights,
            beta_gi=beta_gi,
            beta_mh=beta_mh,
            gamma={symptom: {other: (0.4 if symptom == other else 0.05) for other in gi_symptoms} for symptom in gi_symptoms},
            lambda_mh={symptom: {other: (0.4 if symptom == other else 0.05) for other in mh_symptoms} for symptom in mh_symptoms},
            rho={mh: {gi: 0.15 for gi in gi_symptoms} for mh in mh_symptoms},
            psi={gi: {mh: 0.1 for mh in mh_symptoms} for gi in gi_symptoms},
            eta_gi={
                symptom: {pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("gi", 0.0) for pathway in pathway_names}
                for symptom in gi_symptoms
            },
            eta_mh={
                symptom: {pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("mh", 0.0) for pathway in pathway_names}
                for symptom in mh_symptoms
            },
            beta_mh_burden={family: 0.0 for family in family_names},
            lambda_mh_burden={symptom: 0.1 for symptom in mh_symptoms},
            rho_mh_burden={symptom: 0.05 for symptom in gi_symptoms},
            delta_mh_burden={},
            eta_mh_burden={pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("mh", 0.0) for pathway in pathway_names},
            intercept_gi={symptom: _logit(_mean(gi_values[symptom])) for symptom in gi_symptoms},
            intercept_mh={symptom: _logit(_mean(mh_values[symptom])) for symptom in mh_symptoms},
            intercept_mh_burden=_logit(_mean(mh_burden_values)),
            gi_class_weight=_compute_positive_class_weights(trajectories, "gi"),
            mh_class_weight=_compute_positive_class_weights(trajectories, "mh"),
        )
        parameters.ensure_support(trajectories, knowledge_graph)
        return parameters

    @classmethod
    def fit_population(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
        *,
        epochs: int = 120,
        learning_rate: float = 0.01,
        prior_strength: float = 0.02,
        l1_cross_domain: float = 0.002,
    ) -> "PatientParameters":
        parameters = cls.from_population(trajectories, knowledge_graph)
        priors = parameters.clone()
        transitions = _prepare_population_transitions(trajectories)
        if not transitions:
            return parameters
        for _ in range(epochs):
            parameters.train_epoch(
                transitions,
                knowledge_graph,
                priors,
                learning_rate=learning_rate,
                prior_strength=prior_strength,
                l1_cross_domain=l1_cross_domain,
            )
        return parameters

    def train_epoch(
        self,
        transitions: list[
            tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], list[PatientObservation], dict[str, float]]
        ],
        knowledge_graph: MechanisticKnowledgeGraph,
        priors: "PatientParameters",
        *,
        learning_rate: float = 0.01,
        prior_strength: float = 0.02,
        l1_cross_domain: float = 0.002,
        pathway_prior_strength: float = 0.1,
        pathway_lr_scale: float = 0.25,
        compound_weight_lr_scale: float = 1.0,
    ) -> None:
        family_domain_support = {
            family: knowledge_graph.domain_support_from_pathways(
                knowledge_graph.pathway_activations_from_families({family: 1.0})
            )
            for family in {family for weights in self.compound_family_weights.values() for family in weights}
        }
        family_pathway_support = {
            family: knowledge_graph.family_to_pathway.get(family, {})
            for family in {family for weights in self.compound_family_weights.values() for family in weights}
        }
        compound_weight_lr = learning_rate * 0.001 * compound_weight_lr_scale
        pathway_learning_rate = learning_rate * pathway_lr_scale

        for compounds, previous_gi, previous_mh, base_context_values, history, labels in transitions:
            families = self.family_exposures_from_compounds(compounds, knowledge_graph)
            pathway_values = _stabilize_dict(knowledge_graph.pathway_activations_from_families(families))
            pathway_support = _stabilize_dict(
                knowledge_graph.domain_support_from_pathways(
                    pathway_values
                )
            )
            context_values = _compose_model_context(base_context_values, history, pathway_support)

            for symptom in self.gi_symptoms:
                linear = self.intercept_gi.get(symptom, 0.0)
                linear += _dot(self.beta_gi[symptom], families)
                linear += _dot(self.gamma[symptom], previous_gi)
                linear += _dot(self.psi[symptom], previous_mh)
                linear += _dot(self.delta_gi[symptom], context_values)
                linear += _dot(self.eta_gi[symptom], pathway_values)
                prediction = _sigmoid(linear)
                label = labels.get(f"gi::{symptom}", 0.0)
                class_weight = self.gi_class_weight.get(symptom, 1.0) if label >= 1.0 else 1.0
                error = (prediction - label) * class_weight

                self.intercept_gi[symptom] -= learning_rate * (
                    error + prior_strength * (self.intercept_gi[symptom] - priors.intercept_gi[symptom])
                )
                for family, value in families.items():
                    self.beta_gi[symptom][family] -= learning_rate * (
                        error * value + prior_strength * (self.beta_gi[symptom][family] - priors.beta_gi[symptom][family])
                    )
                for name, value in previous_gi.items():
                    self.gamma[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.gamma[symptom][name] - priors.gamma[symptom][name])
                    )
                for name, value in previous_mh.items():
                    self.psi[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.psi[symptom][name] - priors.psi[symptom][name])
                    )
                for name, value in context_values.items():
                    self.delta_gi[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.delta_gi[symptom][name] - priors.delta_gi[symptom][name])
                    )
                for name, value in pathway_values.items():
                    self.eta_gi[symptom][name] -= pathway_learning_rate * (
                        error * value + pathway_prior_strength * (self.eta_gi[symptom][name] - priors.eta_gi[symptom][name])
                    )
                for compound, amount in compounds.items():
                    if compound_weight_lr <= 0.0:
                        continue
                    weights = self.compound_family_weights.get(compound)
                    if not weights:
                        continue
                    prior_weights = priors.compound_family_weights.get(compound, {})
                    for family, current_weight in list(weights.items()):
                        prior_weight = prior_weights.get(family, current_weight)
                        derivative = amount * self.beta_gi[symptom].get(family, 0.0)
                        derivative += amount * sum(
                            self.eta_gi[symptom].get(pathway, 0.0) * pathway_weight
                            for pathway, pathway_weight in family_pathway_support.get(family, {}).items()
                        )
                        derivative += amount * 0.02 * family_domain_support.get(family, {}).get("gi", 0.0)
                        step = compound_weight_lr * (
                            error * derivative + prior_strength * (current_weight - prior_weight)
                        )
                        weights[family] = _bounded_prior_update(current_weight, prior_weight, step)

            for symptom in self.mh_symptoms:
                linear = self.intercept_mh.get(symptom, 0.0)
                linear += _dot(self.beta_mh[symptom], families)
                linear += _dot(self.lambda_mh[symptom], previous_mh)
                linear += _dot(self.rho[symptom], previous_gi)
                linear += _dot(self.delta_mh[symptom], context_values)
                linear += _dot(self.eta_mh[symptom], pathway_values)
                prediction = _sigmoid(linear)
                label = labels.get(f"mh::{symptom}", 0.0)
                class_weight = self.mh_class_weight.get(symptom, 1.0) if label >= 1.0 else 1.0
                error = MH_LOSS_WEIGHT * (prediction - label) * class_weight

                self.intercept_mh[symptom] -= learning_rate * (
                    error + prior_strength * (self.intercept_mh[symptom] - priors.intercept_mh[symptom])
                )
                for family, value in families.items():
                    self.beta_mh[symptom][family] -= learning_rate * (
                        error * value + prior_strength * (self.beta_mh[symptom][family] - priors.beta_mh[symptom][family])
                    )
                for name, value in previous_mh.items():
                    self.lambda_mh[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.lambda_mh[symptom][name] - priors.lambda_mh[symptom][name])
                    )
                for name, value in previous_gi.items():
                    self.rho[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.rho[symptom][name] - priors.rho[symptom][name])
                    )
                for name, value in context_values.items():
                    self.delta_mh[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.delta_mh[symptom][name] - priors.delta_mh[symptom][name])
                    )
                for name, value in pathway_values.items():
                    self.eta_mh[symptom][name] -= pathway_learning_rate * (
                        error * value + pathway_prior_strength * (self.eta_mh[symptom][name] - priors.eta_mh[symptom][name])
                    )
                for compound, amount in compounds.items():
                    if compound_weight_lr <= 0.0:
                        continue
                    weights = self.compound_family_weights.get(compound)
                    if not weights:
                        continue
                    prior_weights = priors.compound_family_weights.get(compound, {})
                    for family, current_weight in list(weights.items()):
                        prior_weight = prior_weights.get(family, current_weight)
                        derivative = amount * self.beta_mh[symptom].get(family, 0.0)
                        derivative += amount * sum(
                            self.eta_mh[symptom].get(pathway, 0.0) * pathway_weight
                            for pathway, pathway_weight in family_pathway_support.get(family, {}).items()
                        )
                        derivative += amount * 0.02 * family_domain_support.get(family, {}).get("mh", 0.0)
                        step = compound_weight_lr * (
                            error * derivative + prior_strength * (current_weight - prior_weight)
                        )
                        weights[family] = _bounded_prior_update(current_weight, prior_weight, step)

            burden_linear = self.intercept_mh_burden
            burden_linear += _dot(self.beta_mh_burden, families)
            burden_linear += _dot(self.lambda_mh_burden, previous_mh)
            burden_linear += _dot(self.rho_mh_burden, previous_gi)
            burden_linear += _dot(self.delta_mh_burden, context_values)
            burden_linear += _dot(self.eta_mh_burden, pathway_values)
            burden_prediction = _sigmoid(burden_linear)
            burden_label = labels.get("mh_burden", 0.0)
            burden_error = burden_prediction - burden_label

            self.intercept_mh_burden -= learning_rate * (
                burden_error + prior_strength * (self.intercept_mh_burden - priors.intercept_mh_burden)
            )
            for family, value in families.items():
                self.beta_mh_burden[family] -= learning_rate * (
                    burden_error * value + prior_strength * (self.beta_mh_burden[family] - priors.beta_mh_burden[family])
                )
            for name, value in previous_mh.items():
                self.lambda_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.lambda_mh_burden[name] - priors.lambda_mh_burden[name])
                )
            for name, value in previous_gi.items():
                self.rho_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.rho_mh_burden[name] - priors.rho_mh_burden[name])
                )
            for name, value in context_values.items():
                self.delta_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.delta_mh_burden[name] - priors.delta_mh_burden[name])
                )
            for name, value in pathway_values.items():
                self.eta_mh_burden[name] -= pathway_learning_rate * (
                    burden_error * value
                    + pathway_prior_strength * (self.eta_mh_burden[name] - priors.eta_mh_burden[name])
                )

        self.l1_shrink_cross_domain(learning_rate * l1_cross_domain)
        self.clip_cross_domain_coupling()


@dataclass(slots=True)
class JointSymptomRiskModel:
    """Proposal-aligned one-step Pearl SCM under sequential ignorability."""

    knowledge_graph: MechanisticKnowledgeGraph
    parameters: PatientParameters
    treatment_model: TreatmentAssignmentModel | None = None

    def treatment_assignment_equation(self) -> StructuralEquation:
        treatment_feature_names = set(self.treatment_model.weights) if self.treatment_model is not None else set()
        context_names = {
            name.removeprefix("ctx::")
            for name in treatment_feature_names
            if name.startswith("ctx::")
        } | {
            name
            for weights in list(self.parameters.delta_gi.values()) + list(self.parameters.delta_mh.values())
            for name in weights
        }
        parent_nodes = (
            "F_t-1",
            *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.gi_symptoms)),
            *tuple(sorted(f"MH::{name}_t-1" for name in self.parameters.mh_symptoms)),
            *tuple(sorted(f"X::{name}_t" for name in context_names)),
        )
        return StructuralEquation(
            node="F_t",
            parents=parent_nodes,
            noise="eps::F_t",
            link="softmax",
        )

    def structural_equations(self) -> list[StructuralEquation]:
        equations: list[StructuralEquation] = [self.treatment_assignment_equation()]
        for symptom in self.parameters.gi_symptoms:
            equations.append(
                StructuralEquation(
                    node=f"GI::{symptom}_t",
                    parents=(
                        "F_t",
                        *tuple(sorted(f"G::{name}_t" for name in self.parameters.beta_gi.get(symptom, {}))),
                        *tuple(sorted(f"P::{name}_t" for name in self.parameters.eta_gi.get(symptom, {}))),
                        *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.gamma.get(symptom, {}))),
                        *tuple(sorted(f"MH::{name}_t-1" for name in self.parameters.psi.get(symptom, {}))),
                        *tuple(sorted(f"X::{name}_t" for name in self.parameters.delta_gi.get(symptom, {}))),
                    ),
                    noise=f"eps::GI::{symptom}_t",
                )
            )
        for symptom in self.parameters.mh_symptoms:
            equations.append(
                StructuralEquation(
                    node=f"MH::{symptom}_t",
                    parents=(
                        "F_t",
                        *tuple(sorted(f"G::{name}_t" for name in self.parameters.beta_mh.get(symptom, {}))),
                        *tuple(sorted(f"P::{name}_t" for name in self.parameters.eta_mh.get(symptom, {}))),
                        *tuple(sorted(f"MH::{name}_t-1" for name in self.parameters.lambda_mh.get(symptom, {}))),
                        *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.rho.get(symptom, {}))),
                        *tuple(sorted(f"X::{name}_t" for name in self.parameters.delta_mh.get(symptom, {}))),
                    ),
                    noise=f"eps::MH::{symptom}_t",
                )
            )
        equations.append(
            StructuralEquation(
                node="MH::burden_t",
                parents=(
                    "F_t",
                    *tuple(sorted(f"G::{name}_t" for name in self.parameters.beta_mh_burden)),
                    *tuple(sorted(f"P::{name}_t" for name in self.parameters.eta_mh_burden)),
                    *tuple(sorted(f"MH::{name}_t-1" for name in self.parameters.lambda_mh_burden)),
                    *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.rho_mh_burden)),
                    *tuple(sorted(f"X::{name}_t" for name in self.parameters.delta_mh_burden)),
                ),
                noise="eps::MH::burden_t",
            )
        )
        return equations

    def exogenous_noise_variables(self) -> tuple[str, ...]:
        return tuple(equation.noise for equation in self.structural_equations())

    def _structural_logits(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
    ) -> tuple[dict[str, float], dict[str, float], float]:
        base_context_values = _stabilize_dict(context.values) if context is not None else {}
        raw_families = self.parameters.family_exposures_from_compounds(
            _stabilize_dict(compounds),
            self.knowledge_graph,
            remove_families=remove_families,
        )
        families = _stabilize_dict(raw_families)
        pathway_values = _stabilize_dict(self.knowledge_graph.pathway_activations_from_families(families))
        pathway_support = _stabilize_dict(
            self.knowledge_graph.domain_support_from_pathways(pathway_values)
        )
        effective_history = history or [
            PatientObservation(
                time_index=0,
                food=FoodItem(food_id="history", name="history", compounds={}),
                symptoms=previous_symptoms,
                context=context or ContextFeatures(),
            )
        ]
        context_values = _compose_model_context(base_context_values, effective_history, pathway_support)

        gi_linear: dict[str, float] = {}
        mh_linear: dict[str, float] = {}
        for symptom in self.parameters.gi_symptoms:
            linear = self.parameters.intercept_gi.get(symptom, 0.0)
            linear += _dot(self.parameters.beta_gi.get(symptom, {}), families)
            linear += _dot(self.parameters.gamma.get(symptom, {}), previous_symptoms.gi)
            linear += _dot(self.parameters.psi.get(symptom, {}), previous_symptoms.mh)
            linear += _dot(self.parameters.delta_gi.get(symptom, {}), context_values)
            linear += _dot(self.parameters.eta_gi.get(symptom, {}), pathway_values)
            gi_linear[symptom] = linear
        for symptom in self.parameters.mh_symptoms:
            linear = self.parameters.intercept_mh.get(symptom, 0.0)
            linear += _dot(self.parameters.beta_mh.get(symptom, {}), families)
            linear += _dot(self.parameters.lambda_mh.get(symptom, {}), previous_symptoms.mh)
            linear += _dot(self.parameters.rho.get(symptom, {}), previous_symptoms.gi)
            linear += _dot(self.parameters.delta_mh.get(symptom, {}), context_values)
            linear += _dot(self.parameters.eta_mh.get(symptom, {}), pathway_values)
            mh_linear[symptom] = linear
        mh_burden_linear = self.parameters.intercept_mh_burden
        mh_burden_linear += _dot(self.parameters.beta_mh_burden, families)
        mh_burden_linear += _dot(self.parameters.lambda_mh_burden, previous_symptoms.mh)
        mh_burden_linear += _dot(self.parameters.rho_mh_burden, previous_symptoms.gi)
        mh_burden_linear += _dot(self.parameters.delta_mh_burden, context_values)
        mh_burden_linear += _dot(self.parameters.eta_mh_burden, pathway_values)
        return gi_linear, mh_linear, mh_burden_linear

    def solve_structural_equations(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        exogenous_noise: dict[str, float] | None = None,
    ) -> RiskVector:
        gi_linear, mh_linear, mh_burden_linear = self._structural_logits(
            compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
        )
        gi_prob = {symptom: _sigmoid(value) for symptom, value in gi_linear.items()}
        mh_prob = {symptom: _sigmoid(value) for symptom, value in mh_linear.items()}
        mh_burden_prob = _sigmoid(mh_burden_linear)
        if exogenous_noise is None:
            return RiskVector(gi=gi_prob, mh=mh_prob, mh_burden=mh_burden_prob)
        gi_realized = {
            symptom: 1.0 if gi_prob[symptom] >= exogenous_noise.get(f"eps::GI::{symptom}_t", 0.5) else 0.0
            for symptom in gi_prob
        }
        mh_realized = {
            symptom: 1.0 if mh_prob[symptom] >= exogenous_noise.get(f"eps::MH::{symptom}_t", 0.5) else 0.0
            for symptom in mh_prob
        }
        mh_burden_realized = 1.0 if mh_burden_prob >= exogenous_noise.get("eps::MH::burden_t", 0.5) else 0.0
        return RiskVector(gi=gi_realized, mh=mh_realized, mh_burden=mh_burden_realized)

    def _predict_structural_response(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        exogenous_noise: dict[str, float] | None = None,
    ) -> RiskVector:
        return self.solve_structural_equations(
            compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
            exogenous_noise=exogenous_noise,
        )

    def observational_food_distribution(
        self,
        candidate_foods: list[FoodItem],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
    ) -> dict[str, float]:
        if not candidate_foods:
            return {}
        if self.treatment_model is not None:
            return self.treatment_model.distribution(
                candidate_foods,
                previous_symptoms,
                context,
                history,
                self.knowledge_graph,
            )
        return TreatmentAssignmentModel().distribution(
            candidate_foods,
            previous_symptoms,
            context,
            history,
            self.knowledge_graph,
        )

    def fit_treatment_assignment(
        self,
        trajectories: list[PatientTrajectory],
        candidate_foods: list[FoodItem] | None = None,
        *,
        epochs: int = 80,
        learning_rate: float = 0.05,
        negatives_per_observation: int = 8,
    ) -> "JointSymptomRiskModel":
        treatment_model = TreatmentAssignmentModel.fit(
            trajectories,
            self.knowledge_graph,
            candidate_foods=candidate_foods,
            epochs=epochs,
            learning_rate=learning_rate,
            negatives_per_observation=negatives_per_observation,
        )
        return replace(self, treatment_model=treatment_model)

    def abduce_exogenous_noise(
        self,
        observed_food: FoodItem,
        observed_symptoms: SymptomState,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        candidate_foods: list[FoodItem] | None = None,
    ) -> AbductionResult:
        risk = self.solve_structural_equations(observed_food.compounds, previous_symptoms, context, history=history)
        noise: dict[str, float] = {}
        for symptom, probability in risk.gi.items():
            observed = observed_symptoms.gi.get(symptom, 0.0)
            noise[f"eps::GI::{symptom}_t"] = 0.5 * probability if observed >= 0.5 else probability + 0.5 * (1.0 - probability)
        for symptom, probability in risk.mh.items():
            observed = observed_symptoms.mh.get(symptom, 0.0)
            noise[f"eps::MH::{symptom}_t"] = 0.5 * probability if observed >= 0.5 else probability + 0.5 * (1.0 - probability)
        observed_burden = _mh_burden(observed_symptoms.mh)
        burden_probability = risk.mh_burden if risk.mh_burden is not None else 0.5
        noise["eps::MH::burden_t"] = (
            0.5 * burden_probability
            if observed_burden >= 0.5
            else burden_probability + 0.5 * (1.0 - burden_probability)
        )
        food_noise: float | None = None
        if candidate_foods:
            distribution = self.observational_food_distribution(candidate_foods, previous_symptoms, context, history=history)
            running = 0.0
            for food_id, probability in sorted(distribution.items()):
                lower = running
                running += probability
                if food_id == observed_food.food_id:
                    food_noise = lower + 0.5 * probability
                    break
        return AbductionResult(symptom_noise=noise, food_noise=food_noise)

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        return self._predict_structural_response(
            food.compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
        )

    def estimate_do_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        abducted_noise: AbductionResult | None = None,
    ) -> RiskVector:
        return self._predict_structural_response(
            food.compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
            exogenous_noise=abducted_noise.symptom_noise if abducted_noise is not None else None,
        )

    def rollout_do_risk(
        self,
        foods: list[FoodItem],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        abducted_noise: AbductionResult | None = None,
    ) -> list[RiskVector]:
        risks: list[RiskVector] = []
        current_symptoms = previous_symptoms
        running_history = list(history or [])
        for step, food in enumerate(foods, start=1):
            risk = self.estimate_do_risk(
                food,
                current_symptoms,
                context,
                history=running_history,
                abducted_noise=abducted_noise if step == 1 else None,
            )
            risks.append(risk)
            current_symptoms = SymptomState(gi=dict(risk.gi), mh=dict(risk.mh))
            running_history.append(
                PatientObservation(
                    time_index=(running_history[-1].time_index + 1) if running_history else step,
                    food=food,
                    symptoms=current_symptoms,
                    context=context or ContextFeatures(),
                )
            )
        return risks

    def estimate_family_contributions(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
    ) -> dict[str, tuple[float, float]]:
        base = self.estimate_do_risk(food, previous_symptoms, context, history=history)
        base_gi, base_mh = base.aggregate()
        contributions: dict[str, tuple[float, float]] = {}
        for family in self.parameters.family_exposures(food, self.knowledge_graph):
            ablated = self.estimate_do_risk(food, previous_symptoms, context, history=history, remove_families={family})
            alt_gi, alt_mh = ablated.aggregate()
            contributions[family] = (base_gi - alt_gi, base_mh - alt_mh)
        return contributions

    def fit(
        self,
        trajectories: list[PatientTrajectory],
        *,
        epochs: int = 120,
        learning_rate: float = 0.01,
        prior_strength: float = 0.02,
        l1_cross_domain: float = 0.002,
    ) -> "JointSymptomRiskModel":
        trained_parameters = PatientParameters.fit_population(
            trajectories,
            self.knowledge_graph,
            epochs=epochs,
            learning_rate=learning_rate,
            prior_strength=prior_strength,
            l1_cross_domain=l1_cross_domain,
        )
        return replace(self, parameters=trained_parameters)

    def training_loss(self, trajectories: list[PatientTrajectory]) -> float:
        losses: list[float] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
                risk = self.estimate_do_risk(current.food, previous.symptoms, previous.context, history=ordered[:index])
                for symptom, label in current.symptoms.gi.items():
                    losses.append(_log_loss(label, risk.gi.get(symptom, 0.5)))
                for symptom, label in current.symptoms.mh.items():
                    losses.append(MH_LOSS_WEIGHT * _log_loss(label, risk.mh.get(symptom, 0.5)))
                losses.append(_log_loss(_mh_burden(current.symptoms.mh), risk.mh_burden if risk.mh_burden is not None else 0.5))
        return _mean(losses)

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parameters": self.parameters.to_dict(),
            "treatment_model": self.treatment_model.to_dict() if self.treatment_model is not None else None,
            "knowledge_graph": {
                "compound_to_family": self.knowledge_graph.compound_to_family,
                "compound_aliases": self.knowledge_graph.compound_aliases,
                "family_to_pathway": self.knowledge_graph.family_to_pathway,
                "pathway_to_domain": self.knowledge_graph.pathway_to_domain,
            },
        }
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "JointSymptomRiskModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        kg_payload = payload["knowledge_graph"]
        knowledge_graph = MechanisticKnowledgeGraph(
            compound_to_family={str(k): dict(v) for k, v in kg_payload["compound_to_family"].items()},
            compound_aliases={str(k): tuple(v) for k, v in dict(kg_payload.get("compound_aliases", {})).items()},
            family_to_pathway={str(k): dict(v) for k, v in kg_payload["family_to_pathway"].items()},
            pathway_to_domain={str(k): dict(v) for k, v in kg_payload["pathway_to_domain"].items()},
        )
        parameters = PatientParameters.from_dict(payload["parameters"])
        treatment_payload = payload.get("treatment_model")
        treatment_model = (
            TreatmentAssignmentModel.from_dict(treatment_payload)
            if isinstance(treatment_payload, dict)
            else None
        )
        return cls(knowledge_graph=knowledge_graph, parameters=parameters, treatment_model=treatment_model)

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.01,
        epochs: int = 8,
        prior_strength: float = 0.5,
        l1_cross_domain: float = 0.01,
    ) -> "JointSymptomRiskModel":
        adapted = self.parameters.clone()
        adapted.ensure_support([trajectory], self.knowledge_graph)
        priors = self.parameters.clone()
        priors.ensure_support([trajectory], self.knowledge_graph)
        transitions = _prepare_patient_adaptation_transitions(
            trajectory,
            SymptomState(
                gi={symptom: 0.0 for symptom in adapted.gi_symptoms},
                mh={symptom: 0.0 for symptom in adapted.mh_symptoms},
            ),
        )
        if transitions:
            for _ in range(epochs):
                adapted.train_epoch(
                    transitions,
                    self.knowledge_graph,
                    priors,
                    learning_rate=learning_rate,
                    prior_strength=prior_strength,
                    l1_cross_domain=l1_cross_domain,
                    pathway_prior_strength=0.5,
                    pathway_lr_scale=0.1,
                    compound_weight_lr_scale=0.0,
                )
        return replace(self, parameters=adapted, treatment_model=self.treatment_model)
