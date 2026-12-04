from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
import json
from math import exp, log, sqrt
from pathlib import Path
from random import Random

from .knowledge_graph import MechanisticKnowledgeGraph
from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, RiskVector, SymptomState

SHORT_HORIZON_MH_ITEMS = (
    "sleep_disturbance",
    "fatigue",
    "appetite_change",
    "concentration_difficulty",
)

MH_LOSS_WEIGHT = 1.0
GI_BURDEN_LOSS_WEIGHT = 1.5
MH_BURDEN_LOSS_WEIGHT = 1.5
INFERRED_GI_LABEL_WEIGHT = 0.5
INFERRED_MH_LABEL_WEIGHT = 0.6
GI_TO_MH_COUPLING_FLOOR = 0.05
GI_TO_MH_BURDEN_COUPLING_FLOOR = 0.02
MH_TO_GI_COUPLING_FLOOR = 0.0
CROSS_DOMAIN_BURDEN_AUX_WEIGHT = 0.35
DIRECT_COUPLING_AUX_WEIGHT = 0.5
CONDITIONAL_MH_COUPLING_AUX_WEIGHT = 0.35
COUPLING_INFORMATIVE_DELTA_THRESHOLD = 0.1
COUPLING_BACKGROUND_WEIGHT = 0.25
COHORT_HEADS = ("nhanes", "ai4fooddb", "ai4fooddb_temporal", "ibs_multi_omics", "flaredown")
DEFAULT_COUPLING_HORIZON = 2
DEFAULT_COUPLING_DEADZONE = 0.05
DEFAULT_COUPLING_DIRECTION_SCALE = 8.0
DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT = 0.01


@dataclass(slots=True, frozen=True)
class _HistoryWindow(Sequence[PatientObservation]):
    observations: Sequence[PatientObservation]
    stop: int
    start: int = 0

    def __len__(self) -> int:
        return max(0, self.stop - self.start)

    def __iter__(self) -> Iterator[PatientObservation]:
        for index in range(self.start, self.stop):
            yield self.observations[index]

    def __getitem__(self, index: int | slice) -> PatientObservation | list[PatientObservation]:
        length = len(self)
        if isinstance(index, slice):
            return [self.observations[self.start + offset] for offset in range(*index.indices(length))]
        normalized = index + length if index < 0 else index
        if normalized < 0 or normalized >= length:
            raise IndexError(index)
        return self.observations[self.start + normalized]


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


@dataclass(slots=True, frozen=True)
class ModelComponentConfig:
    use_compound_features: bool = True
    use_family_features: bool = True
    use_pathway_features: bool = True
    use_symptom_history: bool = True
    use_short_symptom_history: bool = True
    use_exposure_history: bool = True
    use_time_features: bool = True
    # None preserves the legacy checkpoint flag. These are observed summaries,
    # not a learned latent state or a state-space transition.
    use_patient_state_summaries: bool | None = None
    use_context_variables: bool = True
    use_temporal_recurrence: bool = True
    use_cross_domain_coupling: bool = False
    cross_domain_direction: str = "none"
    use_cohort_offsets: bool = False
    use_temporal_proxy: bool = False
    use_patient_warmup: bool = True
    use_meta_coupling_policy: bool = False
    use_latent_patient_state: bool = True
    use_distributed_lag_features: bool = True
    # Zero disables explicit observation-by-observation history features.
    rolling_history_window: int = 0
    use_patient_effects: bool = False
    patient_effect_prior_scale: float = 0.5
    fixed_coupling_coefficient: float | None = None
    constrain_positive_coupling: bool = False
    adaptive_coupling_loss_weight: float = DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT
    use_learned_longitudinal_state: bool = False
    transformer_hidden_dim: int = 32
    transformer_layers: int = 1
    transformer_attention_heads: int = 4
    transformer_dropout: float = 0.1
    transformer_time_scales: tuple[float, ...] = (0.25, 1.0, 7.0, 30.0, 90.0, 365.0)

    @classmethod
    def longitudinal(cls, **overrides) -> "ModelComponentConfig":
        """Main backbone; historical checkpoint defaults remain load-compatible."""
        values = dict(use_patient_warmup=False, use_cross_domain_coupling=True,
                      cross_domain_direction="both")
        values.update(overrides)
        return cls(**values)

    def patient_state_summaries_enabled(self) -> bool:
        return (self.use_latent_patient_state if self.use_patient_state_summaries is None
                else self.use_patient_state_summaries)

    def gi_to_mh_enabled(self) -> bool:
        return self.use_cross_domain_coupling and self.cross_domain_direction in ("both", "gi_to_mh", "adaptive")

    def mh_to_gi_enabled(self) -> bool:
        return self.use_cross_domain_coupling and self.cross_domain_direction in ("both", "mh_to_gi", "adaptive")

    def adaptive_coupling_enabled(self) -> bool:
        return self.use_cross_domain_coupling and self.cross_domain_direction == "adaptive"

    def to_dict(self) -> dict[str, object]:
        return {
            "use_compound_features": self.use_compound_features,
            "use_family_features": self.use_family_features,
            "use_pathway_features": self.use_pathway_features,
            "use_symptom_history": self.use_symptom_history,
            "use_short_symptom_history": self.use_short_symptom_history,
            "use_exposure_history": self.use_exposure_history,
            "use_time_features": self.use_time_features,
            "use_patient_state_summaries": self.use_patient_state_summaries,
            "use_context_variables": self.use_context_variables,
            "use_temporal_recurrence": self.use_temporal_recurrence,
            "use_cross_domain_coupling": self.use_cross_domain_coupling,
            "cross_domain_direction": self.cross_domain_direction,
            "use_cohort_offsets": self.use_cohort_offsets,
            "use_temporal_proxy": self.use_temporal_proxy,
            "use_patient_warmup": self.use_patient_warmup,
            "use_meta_coupling_policy": self.use_meta_coupling_policy,
            "use_latent_patient_state": self.use_latent_patient_state,
            "use_distributed_lag_features": self.use_distributed_lag_features,
            "rolling_history_window": self.rolling_history_window,
            "use_patient_effects": self.use_patient_effects,
            "patient_effect_prior_scale": self.patient_effect_prior_scale,
            "fixed_coupling_coefficient": self.fixed_coupling_coefficient,
            "constrain_positive_coupling": self.constrain_positive_coupling,
            "adaptive_coupling_loss_weight": self.adaptive_coupling_loss_weight,
            "use_learned_longitudinal_state": self.use_learned_longitudinal_state,
            "transformer_hidden_dim": self.transformer_hidden_dim,
            "transformer_layers": self.transformer_layers,
            "transformer_attention_heads": self.transformer_attention_heads,
            "transformer_dropout": self.transformer_dropout,
            "transformer_time_scales": list(self.transformer_time_scales),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> "ModelComponentConfig":
        if not payload:
            return cls()
        return cls(
            use_compound_features=bool(payload.get("use_compound_features", True)),
            use_family_features=bool(payload.get("use_family_features", True)),
            use_pathway_features=bool(payload.get("use_pathway_features", True)),
            use_symptom_history=bool(payload.get("use_symptom_history", True)),
            use_short_symptom_history=bool(payload.get("use_short_symptom_history", True)),
            use_exposure_history=bool(payload.get("use_exposure_history", True)),
            use_time_features=bool(payload.get("use_time_features", True)),
            use_patient_state_summaries=(None if payload.get("use_patient_state_summaries") is None
                                         else bool(payload["use_patient_state_summaries"])),
            use_context_variables=bool(payload.get("use_context_variables", True)),
            use_temporal_recurrence=bool(payload.get("use_temporal_recurrence", True)),
            use_cross_domain_coupling=bool(payload.get("use_cross_domain_coupling", False)),
            cross_domain_direction=str(payload.get("cross_domain_direction", "none")),
            use_cohort_offsets=bool(payload.get("use_cohort_offsets", False)),
            use_temporal_proxy=bool(payload.get("use_temporal_proxy", False)),
            use_patient_warmup=bool(payload.get("use_patient_warmup", True)),
            use_meta_coupling_policy=bool(payload.get("use_meta_coupling_policy", False)),
            use_latent_patient_state=bool(payload.get("use_latent_patient_state", True)),
            use_distributed_lag_features=bool(payload.get("use_distributed_lag_features", True)),
            rolling_history_window=max(int(payload.get("rolling_history_window", 0)), 0),
            use_patient_effects=bool(payload.get("use_patient_effects", False)),
            patient_effect_prior_scale=max(float(payload.get("patient_effect_prior_scale", 0.5)), 1e-6),
            fixed_coupling_coefficient=(
                float(payload["fixed_coupling_coefficient"])
                if payload.get("fixed_coupling_coefficient") is not None
                else None
            ),
            constrain_positive_coupling=bool(payload.get("constrain_positive_coupling", False)),
           adaptive_coupling_loss_weight=float(
               payload.get("adaptive_coupling_loss_weight", DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT)
           ),
            use_learned_longitudinal_state=bool(payload.get("use_learned_longitudinal_state", False)),
            transformer_hidden_dim=int(payload.get("transformer_hidden_dim", 32)),
            transformer_layers=int(payload.get("transformer_layers", 1)),
            transformer_attention_heads=int(payload.get("transformer_attention_heads", 4)),
            transformer_dropout=float(payload.get("transformer_dropout", 0.1)),
            transformer_time_scales=tuple(float(x) for x in payload.get("transformer_time_scales", (0.25, 1.0, 7.0, 30.0, 90.0, 365.0))),
        )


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
            negative_pool = [
                food
                for food in available_foods
                if food.food_id != current.food.food_id
            ]
            rng = Random(f"{current.food.food_id}:{previous.time_index}:{current.time_index}:{len(history)}")
            rng.shuffle(negative_pool)
            negatives = negative_pool[:negatives_per_observation]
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


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _normalize_by(value: float, denominator: float) -> float:
    return _clip01(value / max(denominator, 1e-9))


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
    if not any(total > 0.0 for total in totals.values()):
        for trajectory in trajectories:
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


def _mh_coupling_target(previous: SymptomState, current: SymptomState) -> float:
    return _mh_burden(current.mh) - _mh_burden(previous.mh)


def _mean_mh_burden(observations: list[PatientObservation]) -> float:
    if not observations:
        return 0.0
    return _mean([_mh_burden(observation.symptoms.mh) for observation in observations])


def _coupling_baseline_burden(
    ordered: list[PatientObservation],
    previous_index: int,
    *,
    horizon: int,
    baseline_mode: str,
    domain: str = "mh",
) -> float:
    if baseline_mode == "past_window_mean":
        start = max(0, previous_index - max(horizon, 1) + 1)
        if domain == "gi":
            return _mean([_symptom_burden(observation.symptoms.gi) for observation in ordered[start : previous_index + 1]])
        return _mean_mh_burden(ordered[start : previous_index + 1])
    if domain == "gi":
        return _symptom_burden(ordered[previous_index].symptoms.gi)
    return _mh_burden(ordered[previous_index].symptoms.mh)


def _lagged_coupling_targets(
    ordered: list[PatientObservation],
    previous_index: int,
    *,
    horizon: int = DEFAULT_COUPLING_HORIZON,
    deadzone: float = DEFAULT_COUPLING_DEADZONE,
    baseline_mode: str = "current",
) -> dict[str, float]:
    horizon = max(int(horizon), 0)
    future_window = ordered[previous_index + 1 : previous_index + 1 + horizon]
    if not future_window:
        return {
            "gi_future_burden": 0.0,
            "gi_future_delta": 0.0,
            "gi_future_direction_label": 0.0,
            "gi_future_direction_weight": 0.0,
            "mh_future_burden": 0.0,
            "mh_future_delta": 0.0,
            "mh_future_direction_label": 0.0,
            "mh_future_direction_weight": 0.0,
            "adaptive_gi_to_mh_label": 0.0,
            "adaptive_mh_to_gi_label": 0.0,
            "adaptive_coupling_weight": 0.0,
        }
    gi_future_burden = _mean([_symptom_burden(observation.symptoms.gi) for observation in future_window])
    mh_future_burden = _mean_mh_burden(future_window)
    gi_baseline_burden = _coupling_baseline_burden(
        ordered,
        previous_index,
        horizon=horizon,
        baseline_mode=baseline_mode,
        domain="gi",
    )
    mh_baseline_burden = _coupling_baseline_burden(
        ordered,
        previous_index,
        horizon=horizon,
        baseline_mode=baseline_mode,
        domain="mh",
    )
    gi_future_delta = gi_future_burden - gi_baseline_burden
    mh_future_delta = mh_future_burden - mh_baseline_burden
    gi_direction_weight = 0.0 if abs(gi_future_delta) < deadzone else 1.0
    mh_direction_weight = 0.0 if abs(mh_future_delta) < deadzone else 1.0
    return {
        "gi_future_burden": gi_future_burden,
        "gi_future_delta": gi_future_delta,
        "gi_future_direction_label": 1.0 if gi_future_delta > 0.0 else 0.0,
        "gi_future_direction_weight": gi_direction_weight,
        "mh_future_burden": mh_future_burden,
        "mh_future_delta": mh_future_delta,
        "mh_future_direction_label": 1.0 if mh_future_delta > 0.0 else 0.0,
        "mh_future_direction_weight": mh_direction_weight,
        "adaptive_gi_to_mh_label": 1.0 if mh_future_delta > deadzone else 0.0,
        "adaptive_mh_to_gi_label": 1.0 if gi_future_delta > deadzone else 0.0,
        "adaptive_coupling_weight": max(gi_direction_weight, mh_direction_weight),
    }


def _adaptive_coupling_features(
    compounds: dict[str, float],
    previous_gi: dict[str, float],
    previous_mh: dict[str, float],
    base_context_values: dict[str, float],
    history: Sequence[PatientObservation],
) -> dict[str, float]:
    history = list(history or [])
    gi_burdens = [_symptom_burden(observation.symptoms.gi) for observation in history] or [_symptom_burden(previous_gi)]
    mh_burdens = [_mh_burden(observation.symptoms.mh) for observation in history] or [_mh_burden(previous_mh)]
    gi_current = _symptom_burden(previous_gi)
    mh_current = _mh_burden(previous_mh)
    features = {
        "bias": 1.0,
        "previous_gi_burden": gi_current,
        "previous_mh_burden": mh_current,
        "gi_burden_mean_3": _mean(gi_burdens[-3:]),
        "mh_burden_mean_3": _mean(mh_burdens[-3:]),
        "gi_burden_delta": gi_burdens[-1] - gi_burdens[-2] if len(gi_burdens) >= 2 else 0.0,
        "mh_burden_delta": mh_burdens[-1] - mh_burdens[-2] if len(mh_burdens) >= 2 else 0.0,
        "joint_burden": gi_current + mh_current,
        "burden_difference": gi_current - mh_current,
        "time_gap_days": float(base_context_values.get("time_gap_days", 1.0)),
        "compound_count": float(len(compounds)),
        "compound_mass": sum(abs(value) for value in compounds.values()),
    }
    return _stabilize_dict(features)


def _adaptive_coupling_gates(weights: dict[str, float], features: dict[str, float]) -> tuple[float, float]:
    gi_to_mh_score = sum(weights.get(f"gi_to_mh::{name}", 0.0) * value for name, value in features.items())
    mh_to_gi_score = sum(weights.get(f"mh_to_gi::{name}", 0.0) * value for name, value in features.items())
    return _sigmoid(gi_to_mh_score), _sigmoid(mh_to_gi_score)


def _scale_feature_values(values: dict[str, float], scale: float) -> dict[str, float]:
    return {name: value * scale for name, value in values.items()}


def _coupling_transition_weight(previous: SymptomState, current: SymptomState) -> float:
    previous_gi_burden = _symptom_burden(previous.gi)
    current_gi_burden = _symptom_burden(current.gi)
    gi_delta = current_gi_burden - previous_gi_burden
    if abs(gi_delta) >= COUPLING_INFORMATIVE_DELTA_THRESHOLD:
        return 1.0
    if max(previous_gi_burden, current_gi_burden) >= COUPLING_INFORMATIVE_DELTA_THRESHOLD:
        return 1.0
    return COUPLING_BACKGROUND_WEIGHT


def _cohort_from_context(values: dict[str, float]) -> str:
    if values.get("cohort_flaredown", 0.0) >= 0.5:
        return "flaredown"
    if values.get("cohort_ibs_multi_omics", 0.0) >= 0.5:
        return "ibs_multi_omics"
    if values.get("cohort_ai4fooddb_temporal", 0.0) >= 0.5:
        return "ai4fooddb_temporal"
    if values.get("cohort_ai4fooddb", 0.0) >= 0.5:
        return "ai4fooddb"
    return "nhanes"


def _label_weight(values: dict[str, float], domain: str) -> float:
    inferred_flag = values.get(f"{domain}_labels_inferred", 0.0)
    if inferred_flag < 0.5:
        return 1.0
    return INFERRED_GI_LABEL_WEIGHT if domain == "gi" else INFERRED_MH_LABEL_WEIGHT


def _patient_context_key(patient_id: str) -> str:
    return f"patient_id::{patient_id}"


def _patient_context_values(patient_id: str) -> dict[str, float]:
    return {_patient_context_key(patient_id): 1.0}


def _patient_id_from_context(values: dict[str, float]) -> str | None:
    for name, value in values.items():
        if name.startswith("patient_id::") and value >= 0.5:
            return name.removeprefix("patient_id::")
    return None


def _time_gap_values(history: Sequence[PatientObservation]) -> list[float]:
    if len(history) < 2:
        return []
    return [
        float(max(current.time_index - previous.time_index, 0))
        for previous, current in zip(history, history[1:], strict=False)
    ]


def _history_family_feature_values(
    history: Sequence[PatientObservation],
    parameters: "PatientParameters",
    knowledge_graph: MechanisticKnowledgeGraph,
    *,
    include_distributed_lags: bool = True,
    include_exposure_history: bool = True,
    rolling_history_window: int = 0,
) -> dict[str, float]:
    if not history:
        return {}

    def _window_family_mean(window: int, family: str) -> float:
        window_values = family_sequence[-window:] if family_sequence else []
        if not window_values:
            return 0.0
        return _mean([values.get(family, 0.0) for values in window_values])

    family_sequence = [parameters.family_exposures(observation.food, knowledge_graph) for observation in history]
    family_names = sorted({family for values in family_sequence for family in values})
    features: dict[str, float] = {}
    for family in family_names:
        features[f"hist_family::{family}::mean_1"] = _window_family_mean(1, family)
        features[f"hist_family::{family}::mean_3"] = _window_family_mean(3, family)
        features[f"hist_family::{family}::mean_7"] = _window_family_mean(7, family)
        features[f"hist_family::{family}::delta_1_3"] = (
            features[f"hist_family::{family}::mean_1"] - features[f"hist_family::{family}::mean_3"]
        )
        features[f"hist_family::{family}::delta_3_7"] = (
            features[f"hist_family::{family}::mean_3"] - features[f"hist_family::{family}::mean_7"]
        )
    if not include_exposure_history:
        features.clear()
    if include_distributed_lags:
        time_gaps = _time_gap_values(history)
        recency_days = [0.0]
        running = 0.0
        for gap in reversed(time_gaps):
            running += gap
            recency_days.append(running)
        recency_days = list(reversed(recency_days))[-len(family_sequence):]
        windows = (1.0, 2.0, 7.0, 14.0)
        for family in family_names:
            for window in windows:
                values = [
                    family_values.get(family, 0.0)
                    for family_values, age_days in zip(family_sequence, recency_days, strict=False)
                    if age_days <= window
                ]
                features[f"lag_family::{family}::mean_{int(window)}d"] = _mean(values) if values else 0.0
            features[f"lag_family::{family}::short_minus_week"] = (
                features[f"lag_family::{family}::mean_1d"] - features[f"lag_family::{family}::mean_7d"]
            )
            features[f"lag_family::{family}::week_minus_two_week"] = (
                features[f"lag_family::{family}::mean_7d"] - features[f"lag_family::{family}::mean_14d"]
            )
        pathway_sequence = [
            knowledge_graph.pathway_activations_from_families(values)
            for values in family_sequence
        ]
        pathway_names = sorted({pathway for values in pathway_sequence for pathway in values})
        for pathway in pathway_names:
            for window in windows:
                values = [
                    pathway_values.get(pathway, 0.0)
                    for pathway_values, age_days in zip(pathway_sequence, recency_days, strict=False)
                    if age_days <= window
                ]
                features[f"lag_pathway::{pathway}::mean_{int(window)}d"] = _mean(values) if values else 0.0
    features.update(_rolling_history_feature_values(history, rolling_history_window))
    return features


def _rolling_history_feature_values(
    history: Sequence[PatientObservation], window: int
) -> dict[str, float]:
    """Expose recent observed doses, symptoms, and context as named lag features."""
    if window <= 0:
        return {}
    recent = list(history[-window:])
    features: dict[str, float] = {}
    # lag_0 is the most recent observation. Missing early lags are zero-filled
    # and accompanied by a mask so absence is distinguishable from a zero dose.
    for lag in range(window):
        observed = lag < len(recent)
        features[f"roll_lag_{lag}::observed"] = float(observed)
        if not observed:
            continue
        observation = recent[-1 - lag]
        for name, value in observation.food.compounds.items():
            features[f"roll_lag_{lag}::food_dose::{name}"] = float(value)
        for domain, symptoms in (("gi", observation.symptoms.gi), ("mh", observation.symptoms.mh)):
            for name, value in symptoms.items():
                features[f"roll_lag_{lag}::symptom_{domain}::{name}"] = float(value)
        for name, value in observation.context.values.items():
            features[f"roll_lag_{lag}::context::{name}"] = float(value)
    return features


def _latent_patient_state_values(history: Sequence[PatientObservation]) -> dict[str, float]:
    """Compatibility name for deterministic observed patient-state summaries."""
    return _patient_state_summary_values(history)


def _patient_state_summary_values(history: Sequence[PatientObservation]) -> dict[str, float]:
    if not history:
        return {
            "latent_state::gi_level": 0.0,
            "latent_state::mh_level": 0.0,
            "latent_state::joint_level": 0.0,
            "latent_state::gi_volatility": 0.0,
            "latent_state::mh_volatility": 0.0,
            "latent_state::joint_volatility": 0.0,
            "latent_state::gi_mh_correlation": 0.0,
            "latent_state::recent_flare_load": 0.0,
        }
    gi = [_symptom_burden(observation.symptoms.gi) for observation in history]
    mh = [_symptom_burden(observation.symptoms.mh) for observation in history]
    joint = [g + m for g, m in zip(gi, mh, strict=False)]

    def _volatility(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        return _mean([abs(current - previous) for previous, current in zip(values, values[1:], strict=False)])

    def _correlation(left: list[float], right: list[float]) -> float:
        if len(left) < 2 or len(right) < 2:
            return 0.0
        left_mean = _mean(left)
        right_mean = _mean(right)
        numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right, strict=False))
        left_scale = sum((a - left_mean) ** 2 for a in left) ** 0.5
        right_scale = sum((b - right_mean) ** 2 for b in right) ** 0.5
        return numerator / max(left_scale * right_scale, 1e-12)

    return _stabilize_dict({
        "latent_state::gi_level": 0.5 * gi[-1] + 0.5 * _mean(gi[-3:]),
        "latent_state::mh_level": 0.5 * mh[-1] + 0.5 * _mean(mh[-3:]),
        "latent_state::joint_level": 0.5 * joint[-1] + 0.5 * _mean(joint[-3:]),
        "latent_state::gi_volatility": _volatility(gi[-7:]),
        "latent_state::mh_volatility": _volatility(mh[-7:]),
        "latent_state::joint_volatility": _volatility(joint[-7:]),
        "latent_state::gi_mh_correlation": _correlation(gi[-7:], mh[-7:]),
        "latent_state::recent_flare_load": _mean([1.0 if value >= 0.5 else 0.0 for value in joint[-7:]]),
    })


def _history_feature_values(history: Sequence[PatientObservation]) -> dict[str, float]:
    def _window_mean(values: list[float], window: int) -> float:
        return _mean(values[-window:]) if values else 0.0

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
            "hist_gi_mean_1": 0.0,
            "hist_gi_mean_3": 0.0,
            "hist_gi_mean_7": 0.0,
            "hist_mh_mean_1": 0.0,
            "hist_mh_mean_3": 0.0,
            "hist_mh_mean_7": 0.0,
            "hist_joint_mean_1": 0.0,
            "hist_joint_mean_3": 0.0,
            "hist_joint_mean_7": 0.0,
            "hist_gi_window_delta_1_3": 0.0,
            "hist_mh_window_delta_1_3": 0.0,
            "hist_joint_window_delta_1_3": 0.0,
            "hist_gi_window_delta_3_7": 0.0,
            "hist_mh_window_delta_3_7": 0.0,
            "hist_joint_window_delta_3_7": 0.0,
            "hist_time_gap_last": 0.0,
            "hist_time_gap_mean_3": 0.0,
            "hist_time_gap_mean_7": 0.0,
        }
    gi_burdens = [_symptom_burden(observation.symptoms.gi) for observation in history]
    mh_burdens = [_symptom_burden(observation.symptoms.mh) for observation in history]
    joint_burdens = [gi + mh for gi, mh in zip(gi_burdens, mh_burdens, strict=False)]
    gi_mean_1 = _window_mean(gi_burdens, 1)
    gi_mean_3 = _window_mean(gi_burdens, 3)
    gi_mean_7 = _window_mean(gi_burdens, 7)
    mh_mean_1 = _window_mean(mh_burdens, 1)
    mh_mean_3 = _window_mean(mh_burdens, 3)
    mh_mean_7 = _window_mean(mh_burdens, 7)
    joint_mean_1 = _window_mean(joint_burdens, 1)
    joint_mean_3 = _window_mean(joint_burdens, 3)
    joint_mean_7 = _window_mean(joint_burdens, 7)
    gap_values = _time_gap_values(history)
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
        "hist_gi_mean_1": gi_mean_1,
        "hist_gi_mean_3": gi_mean_3,
        "hist_gi_mean_7": gi_mean_7,
        "hist_mh_mean_1": mh_mean_1,
        "hist_mh_mean_3": mh_mean_3,
        "hist_mh_mean_7": mh_mean_7,
        "hist_joint_mean_1": joint_mean_1,
        "hist_joint_mean_3": joint_mean_3,
        "hist_joint_mean_7": joint_mean_7,
        "hist_gi_window_delta_1_3": gi_mean_1 - gi_mean_3,
        "hist_mh_window_delta_1_3": mh_mean_1 - mh_mean_3,
        "hist_joint_window_delta_1_3": joint_mean_1 - joint_mean_3,
        "hist_gi_window_delta_3_7": gi_mean_3 - gi_mean_7,
        "hist_mh_window_delta_3_7": mh_mean_3 - mh_mean_7,
        "hist_joint_window_delta_3_7": joint_mean_3 - joint_mean_7,
        "hist_time_gap_last": gap_values[-1] if gap_values else 0.0,
        "hist_time_gap_mean_3": _mean(gap_values[-3:]) if gap_values else 0.0,
        "hist_time_gap_mean_7": _mean(gap_values[-7:]) if gap_values else 0.0,
    }


def _shared_history_feature_values(history: Sequence[PatientObservation]) -> dict[str, float]:
    history_features = _history_feature_values(history)
    return {
        "hist_len": history_features["hist_len"],
        "hist_time_gap_last": history_features["hist_time_gap_last"],
        "hist_time_gap_mean_3": history_features["hist_time_gap_mean_3"],
        "hist_time_gap_mean_7": history_features["hist_time_gap_mean_7"],
    }


def _domain_history_feature_values(history: Sequence[PatientObservation], domain: str) -> dict[str, float]:
    history_features = _history_feature_values(history)
    return {
        f"hist_{domain}_mean": history_features[f"hist_{domain}_mean"],
        f"hist_{domain}_last": history_features[f"hist_{domain}_last"],
        f"hist_{domain}_trend": history_features[f"hist_{domain}_trend"],
        f"hist_{domain}_mean_1": history_features[f"hist_{domain}_mean_1"],
        f"hist_{domain}_mean_3": history_features[f"hist_{domain}_mean_3"],
        f"hist_{domain}_mean_7": history_features[f"hist_{domain}_mean_7"],
        f"hist_{domain}_window_delta_1_3": history_features[f"hist_{domain}_window_delta_1_3"],
        f"hist_{domain}_window_delta_3_7": history_features[f"hist_{domain}_window_delta_3_7"],
    }


def _lagged_cross_domain_features(
    previous_gi: dict[str, float],
    history: Sequence[PatientObservation],
) -> dict[str, float]:
    gi_burden_t = _symptom_burden(previous_gi)
    if history:
        historical_gi_burdens = [_symptom_burden(observation.symptoms.gi) for observation in history]
        gi_burden_t_minus_1 = historical_gi_burdens[-1]
        gi_burden_mean_3 = _mean(historical_gi_burdens[-3:])
    else:
        gi_burden_t_minus_1 = gi_burden_t
        gi_burden_mean_3 = gi_burden_t
    features = {
        "lag_gi_burden_t": gi_burden_t,
        "lag_gi_burden_t_minus_1": gi_burden_t_minus_1,
        "lag_gi_burden_mean_3": gi_burden_mean_3,
        "lag_gi_burden_delta": gi_burden_t - gi_burden_t_minus_1,
        "lag_gi_burden_delta_3": gi_burden_t - gi_burden_mean_3,
        "lag_gi_flare_indicator": 1.0 if (gi_burden_t - gi_burden_mean_3) >= COUPLING_INFORMATIVE_DELTA_THRESHOLD else 0.0,
    }
    for name, value in previous_gi.items():
        features[f"lag_gi::{name}"] = value
    return _stabilize_dict(features)


def _gi_coupling_state(previous_gi: dict[str, float]) -> dict[str, float]:
    return {"gi_burden": _symptom_burden(previous_gi)}


def _mh_coupling_state(previous_mh: dict[str, float]) -> dict[str, float]:
    return {"mh_burden": _symptom_burden(previous_mh)}


def _cross_domain_mechanism_state(
    source_domain: str,
    previous_symptoms: dict[str, float],
    pathway_support: dict[str, float],
) -> dict[str, float]:
    burden = _symptom_burden(previous_symptoms)
    return {
        f"{source_domain}_burden_x_pathway_support_gi": burden * pathway_support.get("gi", 0.0),
        f"{source_domain}_burden_x_pathway_support_mh": burden * pathway_support.get("mh", 0.0),
    }


def _engineered_context_feature_names(base_names: set[str], family_names: set[str] | None = None) -> set[str]:
    names = set(base_names)
    names.update({f"prev_ctx::{name}" for name in base_names})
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
            "hist_gi_mean_1",
            "hist_gi_mean_3",
            "hist_gi_mean_7",
            "hist_mh_mean_1",
            "hist_mh_mean_3",
            "hist_mh_mean_7",
            "hist_joint_mean_1",
            "hist_joint_mean_3",
            "hist_joint_mean_7",
            "hist_gi_window_delta_1_3",
            "hist_mh_window_delta_1_3",
            "hist_joint_window_delta_1_3",
            "hist_gi_window_delta_3_7",
            "hist_mh_window_delta_3_7",
            "hist_joint_window_delta_3_7",
            "hist_time_gap_last",
            "hist_time_gap_mean_3",
            "hist_time_gap_mean_7",
            "lag_gi_burden_t",
            "lag_gi_burden_t_minus_1",
            "lag_gi_burden_mean_3",
            "lag_gi_burden_delta",
            "lag_gi_burden_delta_3",
            "lag_gi_flare_indicator",
        }
    )
    symptom_names = {
        name.removeprefix("lag_gi::")
        for name in base_names
        if name.startswith("lag_gi::")
    }
    for symptom in symptom_names:
        names.add(f"lag_gi::{symptom}")
    for family in sorted(family_names or set()):
        names.update(
            {
                f"hist_family::{family}::mean_1",
                f"hist_family::{family}::mean_3",
                f"hist_family::{family}::mean_7",
                f"hist_family::{family}::delta_1_3",
                f"hist_family::{family}::delta_3_7",
            }
        )
    return names


def _compose_model_context(
    base_context_values: dict[str, float],
    history: Sequence[PatientObservation],
    pathway_support: dict[str, float],
    history_family_values: dict[str, float] | None = None,
    lagged_cross_domain_values: dict[str, float] | None = None,
    *,
    use_context_variables: bool = True,
    use_symptom_history: bool = True,
    use_pathway_features: bool = True,
    use_latent_patient_state: bool = True,
    target_domain: str | None = None,
    use_short_symptom_history: bool = True,
    use_time_features: bool = True,
) -> dict[str, float]:
    features = dict(base_context_values) if use_context_variables else {}
    if not use_time_features:
        features = {key: value for key, value in features.items()
                    if "time_gap" not in key and key not in ("time_index", "prev_ctx::time_index")}
    if use_symptom_history:
        if use_time_features:
            features.update(_shared_history_feature_values(history))
        if use_short_symptom_history and target_domain is not None:
            features.update(_domain_history_feature_values(history, target_domain))
        if use_latent_patient_state:
            features.update(_latent_patient_state_values(history))
        features.update(history_family_values or {})
    if target_domain is None and lagged_cross_domain_values:
        features.update(lagged_cross_domain_values)
    return _stabilize_dict(features)


def _transition_context(previous: PatientObservation, current: PatientObservation) -> dict[str, float]:
    # Restrict transition-time context to information available at decision time.
    # Using current/target context here leaks future covariates into both training
    # and evaluation for the next-step prediction task.
    values = dict(previous.context.values)
    for name, value in previous.context.values.items():
        values.setdefault(f"prev_ctx::{name}", value)
    values["time_gap_days"] = float(max(current.time_index - previous.time_index, 0))
    return values


def _prepare_population_transitions(
    trajectories: list[PatientTrajectory],
    *,
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_baseline_mode: str = "current",
) -> list[tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], Sequence[PatientObservation], dict[str, float]]]:
    transitions: list[
        tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], Sequence[PatientObservation], dict[str, float]]
    ] = []
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            lagged_targets = _lagged_coupling_targets(
                ordered,
                index - 1,
                horizon=coupling_horizon,
                deadzone=coupling_deadzone,
                baseline_mode=coupling_baseline_mode,
            )
            transitions.append(
                (
                    _stabilize_dict(current.food.compounds),
                    previous.symptoms.gi,
                    previous.symptoms.mh,
                    _stabilize_dict({**_transition_context(previous, current), **_patient_context_values(trajectory.patient_id)}),
                    _HistoryWindow(ordered, index),
                    {
                        **{f"gi::{name}": value for name, value in current.symptoms.gi.items()},
                        **{f"mh::{name}": value for name, value in current.symptoms.mh.items()},
                        **{
                            f"mh_delta::{name}": current.symptoms.mh.get(name, 0.0) - previous.symptoms.mh.get(name, 0.0)
                            for name in set(previous.symptoms.mh).union(current.symptoms.mh)
                        },
                        "gi_burden": _symptom_burden(current.symptoms.gi),
                        "gi_delta": _symptom_burden(current.symptoms.gi) - _symptom_burden(previous.symptoms.gi),
                        "gi_delta_abs": abs(_symptom_burden(current.symptoms.gi) - _symptom_burden(previous.symptoms.gi)),
                        "mh_burden": _mh_burden(current.symptoms.mh),
                        "mh_delta": _mh_burden(current.symptoms.mh) - _mh_burden(previous.symptoms.mh),
                        "mh_coupling_target": _mh_coupling_target(previous.symptoms, current.symptoms),
                        "coupling_transition_weight": _coupling_transition_weight(previous.symptoms, current.symptoms),
                        **lagged_targets,
                    },
                )
            )
    return transitions


def _prepare_patient_adaptation_transitions(
    trajectory: PatientTrajectory,
    symptom_template: SymptomState,
    *,
    use_neutral_warmup: bool = True,
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_baseline_mode: str = "current",
) -> list[tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], Sequence[PatientObservation], dict[str, float]]]:
    transitions: list[
        tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], Sequence[PatientObservation], dict[str, float]]
    ] = []
    ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
    if not ordered:
        return transitions
    if use_neutral_warmup:
        neutral_previous = PatientObservation(
            time_index=0,
            food=FoodItem(food_id="warmup-start", name="warmup-start", compounds={}),
            symptoms=SymptomState(
                gi={name: 0.0 for name in symptom_template.gi},
                mh={name: 0.0 for name in symptom_template.mh},
            ),
            context=ordered[0].context,
        )
        transition_observations: Sequence[PatientObservation] = [neutral_previous, *ordered]
    else:
        transition_observations = ordered
    for previous_index, (previous, current) in enumerate(
        zip(transition_observations, transition_observations[1:], strict=False)
    ):
        lagged_targets = _lagged_coupling_targets(
            transition_observations,
            previous_index,
            horizon=coupling_horizon,
            deadzone=coupling_deadzone,
            baseline_mode=coupling_baseline_mode,
        )
        transitions.append(
            (
                _stabilize_dict(current.food.compounds),
                previous.symptoms.gi,
                previous.symptoms.mh,
                _stabilize_dict({**_transition_context(previous, current), **_patient_context_values(trajectory.patient_id)}),
                _HistoryWindow(transition_observations, previous_index + 1),
                {
                    **{f"gi::{name}": value for name, value in current.symptoms.gi.items()},
                    **{f"mh::{name}": value for name, value in current.symptoms.mh.items()},
                    **{
                        f"mh_delta::{name}": current.symptoms.mh.get(name, 0.0) - previous.symptoms.mh.get(name, 0.0)
                        for name in set(previous.symptoms.mh).union(current.symptoms.mh)
                    },
                    "gi_burden": _symptom_burden(current.symptoms.gi),
                    "gi_delta": _symptom_burden(current.symptoms.gi) - _symptom_burden(previous.symptoms.gi),
                    "gi_delta_abs": abs(_symptom_burden(current.symptoms.gi) - _symptom_burden(previous.symptoms.gi)),
                    "mh_burden": _mh_burden(current.symptoms.mh),
                    "mh_delta": _mh_burden(current.symptoms.mh) - _mh_burden(previous.symptoms.mh),
                    "mh_coupling_target": _mh_coupling_target(previous.symptoms, current.symptoms),
                    "coupling_transition_weight": _coupling_transition_weight(previous.symptoms, current.symptoms),
                    **lagged_targets,
                },
            )
        )
    return transitions


def _iter_population_transition_targets(
    trajectories: list[PatientTrajectory],
) -> Iterator[tuple[PatientObservation, PatientObservation, Sequence[PatientObservation]]]:
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            yield previous, current, _HistoryWindow(ordered, index)


def _ablate_gi_history(history: list[PatientObservation]) -> list[PatientObservation]:
    ablated: list[PatientObservation] = []
    for observation in history:
        ablated.append(
            PatientObservation(
                time_index=observation.time_index,
                food=observation.food,
                symptoms=SymptomState(
                    gi={name: 0.0 for name in observation.symptoms.gi},
                    mh=dict(observation.symptoms.mh),
                ),
                context=observation.context,
            )
        )
    return ablated


@dataclass(slots=True)
class PatientParameters:
    """Patient-specific parameters for the proposal-aligned SCM."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    compound_family_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    alpha_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    alpha_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    gamma: dict[str, dict[str, float]] = field(default_factory=dict)
    lambda_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    rho: dict[str, dict[str, float]] = field(default_factory=dict)
    psi: dict[str, dict[str, float]] = field(default_factory=dict)
    omega_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    omega_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    delta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    delta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    eta_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    eta_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_gi_burden: dict[str, float] = field(default_factory=dict)
    alpha_gi_burden: dict[str, float] = field(default_factory=dict)
    gamma_gi_burden: dict[str, float] = field(default_factory=dict)
    psi_gi_burden: dict[str, float] = field(default_factory=dict)
    omega_gi_burden: dict[str, float] = field(default_factory=dict)
    delta_gi_burden: dict[str, float] = field(default_factory=dict)
    eta_gi_burden: dict[str, float] = field(default_factory=dict)
    beta_mh_burden: dict[str, float] = field(default_factory=dict)
    alpha_mh_burden: dict[str, float] = field(default_factory=dict)
    lambda_mh_burden: dict[str, float] = field(default_factory=dict)
    rho_mh_burden: dict[str, float] = field(default_factory=dict)
    omega_mh_burden: dict[str, float] = field(default_factory=dict)
    delta_mh_burden: dict[str, float] = field(default_factory=dict)
    eta_mh_burden: dict[str, float] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    intercept_gi_burden: float = 0.0
    intercept_mh_burden: float = 0.0
    gi_class_weight: dict[str, float] = field(default_factory=dict)
    mh_class_weight: dict[str, float] = field(default_factory=dict)
    cohort_head_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    cohort_head_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    cohort_head_gi_burden: dict[str, float] = field(default_factory=dict)
    cohort_head_mh_burden: dict[str, float] = field(default_factory=dict)
    patient_head_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    patient_head_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    patient_head_gi_burden: dict[str, float] = field(default_factory=dict)
    patient_head_mh_burden: dict[str, float] = field(default_factory=dict)
    patient_scale_gi: dict[str, float] = field(default_factory=dict)
    patient_scale_mh: dict[str, float] = field(default_factory=dict)
    patient_scale_gi_burden: float = 0.5
    patient_scale_mh_burden: float = 0.5
    adaptive_coupling_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.migrate_cross_domain_burden_states()

    def clone(self) -> "PatientParameters":
        return PatientParameters(
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            compound_family_weights=_copy_nested_dict(self.compound_family_weights),
            beta_gi=_copy_nested_dict(self.beta_gi),
            beta_mh=_copy_nested_dict(self.beta_mh),
            alpha_gi=_copy_nested_dict(self.alpha_gi),
            alpha_mh=_copy_nested_dict(self.alpha_mh),
            gamma=_copy_nested_dict(self.gamma),
            lambda_mh=_copy_nested_dict(self.lambda_mh),
            rho=_copy_nested_dict(self.rho),
            psi=_copy_nested_dict(self.psi),
            omega_gi=_copy_nested_dict(self.omega_gi),
            omega_mh=_copy_nested_dict(self.omega_mh),
            delta_gi=_copy_nested_dict(self.delta_gi),
            delta_mh=_copy_nested_dict(self.delta_mh),
            eta_gi=_copy_nested_dict(self.eta_gi),
            eta_mh=_copy_nested_dict(self.eta_mh),
            beta_gi_burden=dict(self.beta_gi_burden),
            alpha_gi_burden=dict(self.alpha_gi_burden),
            gamma_gi_burden=dict(self.gamma_gi_burden),
            psi_gi_burden=dict(self.psi_gi_burden),
            omega_gi_burden=dict(self.omega_gi_burden),
            delta_gi_burden=dict(self.delta_gi_burden),
            eta_gi_burden=dict(self.eta_gi_burden),
            beta_mh_burden=dict(self.beta_mh_burden),
            alpha_mh_burden=dict(self.alpha_mh_burden),
            lambda_mh_burden=dict(self.lambda_mh_burden),
            rho_mh_burden=dict(self.rho_mh_burden),
            omega_mh_burden=dict(self.omega_mh_burden),
            delta_mh_burden=dict(self.delta_mh_burden),
            eta_mh_burden=dict(self.eta_mh_burden),
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            intercept_gi_burden=float(self.intercept_gi_burden),
            intercept_mh_burden=float(self.intercept_mh_burden),
            gi_class_weight=dict(self.gi_class_weight),
            mh_class_weight=dict(self.mh_class_weight),
            cohort_head_gi=_copy_nested_dict(self.cohort_head_gi),
            cohort_head_mh=_copy_nested_dict(self.cohort_head_mh),
            cohort_head_gi_burden=dict(self.cohort_head_gi_burden),
            cohort_head_mh_burden=dict(self.cohort_head_mh_burden),
            patient_head_gi=_copy_nested_dict(self.patient_head_gi),
            patient_head_mh=_copy_nested_dict(self.patient_head_mh),
            patient_head_gi_burden=dict(self.patient_head_gi_burden),
            patient_head_mh_burden=dict(self.patient_head_mh_burden),
            patient_scale_gi=dict(self.patient_scale_gi),
            patient_scale_mh=dict(self.patient_scale_mh),
            patient_scale_gi_burden=float(self.patient_scale_gi_burden),
            patient_scale_mh_burden=float(self.patient_scale_mh_burden),
            adaptive_coupling_weights=dict(self.adaptive_coupling_weights),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "gi_symptoms": self.gi_symptoms,
            "mh_symptoms": self.mh_symptoms,
            "compound_family_weights": self.compound_family_weights,
            "beta_gi": self.beta_gi,
            "beta_mh": self.beta_mh,
            "alpha_gi": self.alpha_gi,
            "alpha_mh": self.alpha_mh,
            "gamma": self.gamma,
            "lambda_mh": self.lambda_mh,
            "rho": self.rho,
            "psi": self.psi,
            "omega_gi": self.omega_gi,
            "omega_mh": self.omega_mh,
            "delta_gi": self.delta_gi,
            "delta_mh": self.delta_mh,
            "eta_gi": self.eta_gi,
            "eta_mh": self.eta_mh,
            "beta_gi_burden": self.beta_gi_burden,
            "alpha_gi_burden": self.alpha_gi_burden,
            "gamma_gi_burden": self.gamma_gi_burden,
            "psi_gi_burden": self.psi_gi_burden,
            "omega_gi_burden": self.omega_gi_burden,
            "delta_gi_burden": self.delta_gi_burden,
            "eta_gi_burden": self.eta_gi_burden,
            "beta_mh_burden": self.beta_mh_burden,
            "alpha_mh_burden": self.alpha_mh_burden,
            "lambda_mh_burden": self.lambda_mh_burden,
            "rho_mh_burden": self.rho_mh_burden,
            "omega_mh_burden": self.omega_mh_burden,
            "delta_mh_burden": self.delta_mh_burden,
            "eta_mh_burden": self.eta_mh_burden,
            "intercept_gi": self.intercept_gi,
            "intercept_mh": self.intercept_mh,
            "intercept_gi_burden": self.intercept_gi_burden,
            "intercept_mh_burden": self.intercept_mh_burden,
            "gi_class_weight": self.gi_class_weight,
            "mh_class_weight": self.mh_class_weight,
            "cohort_head_gi": self.cohort_head_gi,
            "cohort_head_mh": self.cohort_head_mh,
            "cohort_head_gi_burden": self.cohort_head_gi_burden,
            "cohort_head_mh_burden": self.cohort_head_mh_burden,
            "patient_head_gi": self.patient_head_gi,
            "patient_head_mh": self.patient_head_mh,
            "patient_head_gi_burden": self.patient_head_gi_burden,
            "patient_head_mh_burden": self.patient_head_mh_burden,
            "patient_scale_gi": self.patient_scale_gi,
            "patient_scale_mh": self.patient_scale_mh,
            "patient_scale_gi_burden": self.patient_scale_gi_burden,
            "patient_scale_mh_burden": self.patient_scale_mh_burden,
            "adaptive_coupling_weights": self.adaptive_coupling_weights,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "PatientParameters":
        parameters = cls(
            gi_symptoms=list(payload.get("gi_symptoms", [])),
            mh_symptoms=list(payload.get("mh_symptoms", [])),
            compound_family_weights={
                str(k): dict(v) for k, v in dict(payload.get("compound_family_weights", {})).items()
            },
            beta_gi={str(k): dict(v) for k, v in dict(payload.get("beta_gi", {})).items()},
            beta_mh={str(k): dict(v) for k, v in dict(payload.get("beta_mh", {})).items()},
            alpha_gi={str(k): dict(v) for k, v in dict(payload.get("alpha_gi", {})).items()},
            alpha_mh={str(k): dict(v) for k, v in dict(payload.get("alpha_mh", {})).items()},
            gamma={str(k): dict(v) for k, v in dict(payload.get("gamma", {})).items()},
            lambda_mh={str(k): dict(v) for k, v in dict(payload.get("lambda_mh", {})).items()},
            rho={str(k): dict(v) for k, v in dict(payload.get("rho", {})).items()},
            psi={str(k): dict(v) for k, v in dict(payload.get("psi", {})).items()},
            omega_gi={str(k): dict(v) for k, v in dict(payload.get("omega_gi", {})).items()},
            omega_mh={str(k): dict(v) for k, v in dict(payload.get("omega_mh", {})).items()},
            delta_gi={str(k): dict(v) for k, v in dict(payload.get("delta_gi", {})).items()},
            delta_mh={str(k): dict(v) for k, v in dict(payload.get("delta_mh", {})).items()},
            eta_gi={str(k): dict(v) for k, v in dict(payload.get("eta_gi", {})).items()},
            eta_mh={str(k): dict(v) for k, v in dict(payload.get("eta_mh", {})).items()},
            beta_gi_burden={str(k): float(v) for k, v in dict(payload.get("beta_gi_burden", {})).items()},
            alpha_gi_burden={str(k): float(v) for k, v in dict(payload.get("alpha_gi_burden", {})).items()},
            gamma_gi_burden={str(k): float(v) for k, v in dict(payload.get("gamma_gi_burden", {})).items()},
            psi_gi_burden={str(k): float(v) for k, v in dict(payload.get("psi_gi_burden", {})).items()},
            omega_gi_burden={str(k): float(v) for k, v in dict(payload.get("omega_gi_burden", {})).items()},
            delta_gi_burden={str(k): float(v) for k, v in dict(payload.get("delta_gi_burden", {})).items()},
            eta_gi_burden={str(k): float(v) for k, v in dict(payload.get("eta_gi_burden", {})).items()},
            beta_mh_burden={str(k): float(v) for k, v in dict(payload.get("beta_mh_burden", {})).items()},
            alpha_mh_burden={str(k): float(v) for k, v in dict(payload.get("alpha_mh_burden", {})).items()},
            lambda_mh_burden={str(k): float(v) for k, v in dict(payload.get("lambda_mh_burden", {})).items()},
            rho_mh_burden={str(k): float(v) for k, v in dict(payload.get("rho_mh_burden", {})).items()},
            omega_mh_burden={str(k): float(v) for k, v in dict(payload.get("omega_mh_burden", {})).items()},
            delta_mh_burden={str(k): float(v) for k, v in dict(payload.get("delta_mh_burden", {})).items()},
            eta_mh_burden={str(k): float(v) for k, v in dict(payload.get("eta_mh_burden", {})).items()},
            intercept_gi={str(k): float(v) for k, v in dict(payload.get("intercept_gi", {})).items()},
            intercept_mh={str(k): float(v) for k, v in dict(payload.get("intercept_mh", {})).items()},
            intercept_gi_burden=float(payload.get("intercept_gi_burden", 0.0)),
            intercept_mh_burden=float(payload.get("intercept_mh_burden", 0.0)),
            gi_class_weight={str(k): float(v) for k, v in dict(payload.get("gi_class_weight", {})).items()},
            mh_class_weight={str(k): float(v) for k, v in dict(payload.get("mh_class_weight", {})).items()},
            cohort_head_gi={str(k): dict(v) for k, v in dict(payload.get("cohort_head_gi", {})).items()},
            cohort_head_mh={str(k): dict(v) for k, v in dict(payload.get("cohort_head_mh", {})).items()},
            cohort_head_gi_burden={str(k): float(v) for k, v in dict(payload.get("cohort_head_gi_burden", {})).items()},
            cohort_head_mh_burden={str(k): float(v) for k, v in dict(payload.get("cohort_head_mh_burden", {})).items()},
            patient_head_gi={str(k): dict(v) for k, v in dict(payload.get("patient_head_gi", {})).items()},
            patient_head_mh={str(k): dict(v) for k, v in dict(payload.get("patient_head_mh", {})).items()},
            patient_head_gi_burden={str(k): float(v) for k, v in dict(payload.get("patient_head_gi_burden", {})).items()},
            patient_head_mh_burden={str(k): float(v) for k, v in dict(payload.get("patient_head_mh_burden", {})).items()},
            patient_scale_gi={str(k): float(v) for k, v in dict(payload.get("patient_scale_gi", {})).items()},
            patient_scale_mh={str(k): float(v) for k, v in dict(payload.get("patient_scale_mh", {})).items()},
            patient_scale_gi_burden=float(payload.get("patient_scale_gi_burden", 0.5)),
            patient_scale_mh_burden=float(payload.get("patient_scale_mh_burden", 0.5)),
            adaptive_coupling_weights={str(k): float(v) for k, v in dict(payload.get("adaptive_coupling_weights", {})).items()},
        )
        parameters.migrate_cross_domain_burden_states()
        return parameters

    def migrate_cross_domain_burden_states(self) -> None:
        for weights in self.rho.values():
            if "gi_burden" not in weights:
                old_values = [float(value) for key, value in weights.items() if key != "gi_burden"]
                weights["gi_burden"] = _mean(old_values) if old_values else 0.0
        for weights in self.psi.values():
            if "mh_burden" not in weights:
                old_values = [float(value) for key, value in weights.items() if key != "mh_burden"]
                weights["mh_burden"] = _mean(old_values) if old_values else 0.0
        if "gi_burden" not in self.rho_mh_burden:
            old_values = [float(value) for key, value in self.rho_mh_burden.items() if key != "gi_burden"]
            self.rho_mh_burden["gi_burden"] = _mean(old_values) if old_values else 0.0
        for weights in self.omega_gi.values():
            weights.setdefault("mh_burden_x_pathway_support_gi", 0.0)
        for weights in self.omega_mh.values():
            weights.setdefault("gi_burden_x_pathway_support_mh", 0.0)
        self.psi_gi_burden.setdefault("mh_burden", 0.0)

    def impose_fixed_cross_domain_coupling(self, direction: str, coefficient: float) -> None:
        """Impose direct fixed coupling and remove mediated coupling terms."""
        gi_to_mh = direction in ("gi_to_mh", "both")
        mh_to_gi = direction in ("mh_to_gi", "both")
        for symptom in self.mh_symptoms:
            self.rho.setdefault(symptom, {})["gi_burden"] = coefficient if gi_to_mh else 0.0
            for name in self.omega_mh.setdefault(symptom, {}):
                self.omega_mh[symptom][name] = 0.0
        self.rho_mh_burden["gi_burden"] = coefficient if gi_to_mh else 0.0
        for name in self.omega_mh_burden:
            self.omega_mh_burden[name] = 0.0
        for symptom in self.gi_symptoms:
            self.psi.setdefault(symptom, {})["mh_burden"] = coefficient if mh_to_gi else 0.0
            for name in self.omega_gi.setdefault(symptom, {}):
                self.omega_gi[symptom][name] = 0.0
        self.psi_gi_burden["mh_burden"] = coefficient if mh_to_gi else 0.0
        for name in self.omega_gi_burden:
            self.omega_gi_burden[name] = 0.0
        self.omega_gi_burden.setdefault("mh_burden_x_pathway_support_gi", 0.0)
        self.omega_mh_burden.setdefault("gi_burden_x_pathway_support_mh", 0.0)
        for direction in ("gi_to_mh", "mh_to_gi"):
            for feature_name in (
                "bias",
                "previous_gi_burden",
                "previous_mh_burden",
                "gi_burden_mean_3",
                "mh_burden_mean_3",
                "gi_burden_delta",
                "mh_burden_delta",
                "joint_burden",
                "burden_difference",
                "time_gap_days",
                "compound_count",
                "compound_mass",
            ):
                self.adaptive_coupling_weights.setdefault(f"{direction}::{feature_name}", 0.0)

    def l1_shrink_cross_domain(self, amount: float) -> None:
        if amount <= 0:
            return
        for weights in list(self.rho.values()) + list(self.psi.values()) + list(self.omega_gi.values()) + list(self.omega_mh.values()):
            for key, value in list(weights.items()):
                if value > amount:
                    weights[key] = value - amount
                elif value < -amount:
                    weights[key] = value + amount
                else:
                    weights[key] = 0.0
        for weights in (self.psi_gi_burden, self.omega_gi_burden, self.rho_mh_burden, self.omega_mh_burden):
            for key, value in list(weights.items()):
                if value > amount:
                    weights[key] = value - amount
                elif value < -amount:
                    weights[key] = value + amount
                else:
                    weights[key] = 0.0

    def clip_cross_domain_coupling(self) -> None:
        for weights in self.psi.values():
            for key, value in list(weights.items()):
                weights[key] = max(MH_TO_GI_COUPLING_FLOOR, value)
        for weights in self.rho.values():
            for key, value in list(weights.items()):
                weights[key] = max(GI_TO_MH_COUPLING_FLOOR, value)
        for key, value in list(self.rho_mh_burden.items()):
            self.rho_mh_burden[key] = max(GI_TO_MH_BURDEN_COUPLING_FLOOR, value)
        for key, value in list(self.psi_gi_burden.items()):
            self.psi_gi_burden[key] = max(MH_TO_GI_COUPLING_FLOOR, value)

    def apply_seeded_noise(self, seed: int, scale: float = 1e-3) -> None:
        if scale <= 0:
            return
        rng = Random(seed)

        def jitter_nested(weights: dict[str, dict[str, float]]) -> None:
            for inner in weights.values():
                for key in list(inner):
                    inner[key] += rng.uniform(-scale, scale)

        def jitter_flat(weights: dict[str, float]) -> None:
            for key in list(weights):
                weights[key] += rng.uniform(-scale, scale)

        jitter_nested(self.beta_gi)
        jitter_nested(self.beta_mh)
        jitter_nested(self.alpha_gi)
        jitter_nested(self.alpha_mh)
        jitter_nested(self.gamma)
        jitter_nested(self.lambda_mh)
        jitter_nested(self.rho)
        jitter_nested(self.psi)
        jitter_nested(self.omega_gi)
        jitter_nested(self.omega_mh)
        jitter_nested(self.delta_gi)
        jitter_nested(self.delta_mh)
        jitter_nested(self.eta_gi)
        jitter_nested(self.eta_mh)
        jitter_nested(self.cohort_head_gi)
        jitter_nested(self.cohort_head_mh)
        jitter_nested(self.patient_head_gi)
        jitter_nested(self.patient_head_mh)
        jitter_flat(self.beta_gi_burden)
        jitter_flat(self.alpha_gi_burden)
        jitter_flat(self.gamma_gi_burden)
        jitter_flat(self.psi_gi_burden)
        jitter_flat(self.omega_gi_burden)
        jitter_flat(self.delta_gi_burden)
        jitter_flat(self.eta_gi_burden)
        jitter_flat(self.beta_mh_burden)
        jitter_flat(self.alpha_mh_burden)
        jitter_flat(self.lambda_mh_burden)
        jitter_flat(self.rho_mh_burden)
        jitter_flat(self.omega_mh_burden)
        jitter_flat(self.delta_mh_burden)
        jitter_flat(self.eta_mh_burden)
        jitter_flat(self.intercept_gi)
        jitter_flat(self.intercept_mh)
        jitter_flat(self.cohort_head_gi_burden)
        jitter_flat(self.cohort_head_mh_burden)
        jitter_flat(self.patient_head_gi_burden)
        jitter_flat(self.patient_head_mh_burden)
        jitter_flat(self.adaptive_coupling_weights)
        self.intercept_gi_burden += rng.uniform(-scale, scale)
        self.intercept_mh_burden += rng.uniform(-scale, scale)
        # Coupling signs are unconstrained by default; legacy positive clipping is
        # available through ModelComponentConfig.constrain_positive_coupling.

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
        observed_gi_symptoms = sorted(
            {
                symptom
                for trajectory in trajectories
                for observation in trajectory.observations
                for symptom in observation.symptoms.gi
            }
        )
        observed_mh_symptoms = sorted(
            {
                symptom
                for trajectory in trajectories
                for observation in trajectory.observations
                for symptom in observation.symptoms.mh
            }
        )
        self.gi_symptoms = sorted(set(self.gi_symptoms).union(observed_gi_symptoms))
        self.mh_symptoms = sorted(set(self.mh_symptoms).union(observed_mh_symptoms))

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
        patient_ids = sorted({trajectory.patient_id for trajectory in trajectories})
        base_context_names.update(_patient_context_key(patient_id) for patient_id in patient_ids)
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
                base_context_names.update(_transition_context(previous, current))
                base_context_names.update(_lagged_cross_domain_features(previous.symptoms.gi, _HistoryWindow(ordered, index)))
        base_context_names.add("time_gap_days")
        context_names = sorted(_engineered_context_feature_names(base_context_names, set(family_names)))

        for compound in compounds:
            prior = knowledge_graph.prior_family_weights(compound)
            if not prior:
                continue
            self.compound_family_weights.setdefault(compound, {})
            for family, value in prior.items():
                self.compound_family_weights[compound].setdefault(family, value)

        for symptom in self.gi_symptoms:
            self.beta_gi.setdefault(symptom, {})
            self.alpha_gi.setdefault(symptom, {})
            self.gamma.setdefault(symptom, {})
            self.psi.setdefault(symptom, {})
            self.omega_gi.setdefault(symptom, {})
            self.delta_gi.setdefault(symptom, {})
            self.eta_gi.setdefault(symptom, {})
            self.intercept_gi.setdefault(symptom, 0.0)
            self.gi_class_weight.setdefault(symptom, 1.0)
            self.cohort_head_gi.setdefault(symptom, {})
            self.patient_head_gi.setdefault(symptom, {})
            self.patient_scale_gi.setdefault(symptom, 0.5)
            for family in family_names:
                self.beta_gi[symptom].setdefault(family, 0.0)
            for compound in compounds:
                self.alpha_gi[symptom].setdefault(compound, 0.0)
            for previous_symptom in self.gi_symptoms:
                self.gamma[symptom].setdefault(previous_symptom, 0.0)
            self.psi[symptom].setdefault("mh_burden", 0.0)
            self.omega_gi[symptom].setdefault("mh_burden_x_pathway_support_gi", 0.0)
            for context_name in context_names:
                self.delta_gi[symptom].setdefault(context_name, 0.0)
            for pathway_name in pathway_names:
                self.eta_gi[symptom].setdefault(pathway_name, 0.0)
            for cohort in COHORT_HEADS:
                self.cohort_head_gi[symptom].setdefault(cohort, 0.0)
            for patient_id in patient_ids:
                self.patient_head_gi[symptom].setdefault(patient_id, 0.0)

        for symptom in self.mh_symptoms:
            self.beta_mh.setdefault(symptom, {})
            self.alpha_mh.setdefault(symptom, {})
            self.lambda_mh.setdefault(symptom, {})
            self.rho.setdefault(symptom, {})
            self.omega_mh.setdefault(symptom, {})
            self.delta_mh.setdefault(symptom, {})
            self.eta_mh.setdefault(symptom, {})
            self.intercept_mh.setdefault(symptom, 0.0)
            self.mh_class_weight.setdefault(symptom, 1.0)
            self.cohort_head_mh.setdefault(symptom, {})
            self.patient_head_mh.setdefault(symptom, {})
            self.patient_scale_mh.setdefault(symptom, 0.5)
            for family in family_names:
                self.beta_mh[symptom].setdefault(family, 0.0)
            for compound in compounds:
                self.alpha_mh[symptom].setdefault(compound, 0.0)
            for previous_symptom in self.mh_symptoms:
                self.lambda_mh[symptom].setdefault(previous_symptom, 0.0)
            self.rho[symptom].setdefault("gi_burden", 0.0)
            self.omega_mh[symptom].setdefault("gi_burden_x_pathway_support_mh", 0.0)
            for context_name in context_names:
                self.delta_mh[symptom].setdefault(context_name, 0.0)
            for pathway_name in pathway_names:
                self.eta_mh[symptom].setdefault(pathway_name, 0.0)
            for cohort in COHORT_HEADS:
                self.cohort_head_mh[symptom].setdefault(cohort, 0.0)
            for patient_id in patient_ids:
                self.patient_head_mh[symptom].setdefault(patient_id, 0.0)

        self.intercept_gi_burden = float(self.intercept_gi_burden)
        for family in family_names:
            self.beta_gi_burden.setdefault(family, 0.0)
        for compound in compounds:
            self.alpha_gi_burden.setdefault(compound, 0.0)
        for previous_symptom in self.gi_symptoms:
            self.gamma_gi_burden.setdefault(previous_symptom, 0.0)
        self.psi_gi_burden.setdefault("mh_burden", 0.0)
        self.omega_gi_burden.setdefault("mh_burden_x_pathway_support_gi", 0.0)
        for context_name in context_names:
            self.delta_gi_burden.setdefault(context_name, 0.0)
        for pathway_name in pathway_names:
            self.eta_gi_burden.setdefault(pathway_name, 0.0)
        for cohort in COHORT_HEADS:
            self.cohort_head_gi_burden.setdefault(cohort, 0.0)
        for patient_id in patient_ids:
            self.patient_head_gi_burden.setdefault(patient_id, 0.0)

        self.intercept_mh_burden = float(self.intercept_mh_burden)
        for family in family_names:
            self.beta_mh_burden.setdefault(family, 0.0)
        for compound in compounds:
            self.alpha_mh_burden.setdefault(compound, 0.0)
        for previous_symptom in self.mh_symptoms:
            self.lambda_mh_burden.setdefault(previous_symptom, 0.0)
        self.rho_mh_burden.setdefault("gi_burden", 0.0)
        self.omega_mh_burden.setdefault("gi_burden_x_pathway_support_mh", 0.0)
        for context_name in context_names:
            self.delta_mh_burden.setdefault(context_name, 0.0)
        for pathway_name in pathway_names:
            self.eta_mh_burden.setdefault(pathway_name, 0.0)
        for cohort in COHORT_HEADS:
            self.cohort_head_mh_burden.setdefault(cohort, 0.0)
        for patient_id in patient_ids:
            self.patient_head_mh_burden.setdefault(patient_id, 0.0)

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
        gi_burden_values = [_symptom_burden(observation.symptoms.gi) for observation in supervised_observations]
        mh_burden_values = [_mh_burden(observation.symptoms.mh) for observation in supervised_observations]
        exposures_by_family = {
            family: [
                provisional.family_exposures(observation.food, knowledge_graph).get(family, 0.0)
                for observation in supervised_observations
            ]
            for family in family_names
        }
        compounds = sorted(
            {
                compound
                for observation in supervised_observations
                for compound in observation.food.compounds
            }
        )
        exposures_by_compound = {
            compound: [
                observation.food.compounds.get(compound, 0.0)
                for observation in supervised_observations
            ]
            for compound in compounds
        }

        beta_gi: dict[str, dict[str, float]] = {symptom: {} for symptom in gi_symptoms}
        beta_mh: dict[str, dict[str, float]] = {symptom: {} for symptom in mh_symptoms}
        alpha_gi: dict[str, dict[str, float]] = {symptom: {} for symptom in gi_symptoms}
        alpha_mh: dict[str, dict[str, float]] = {symptom: {} for symptom in mh_symptoms}
        for symptom in gi_symptoms:
            prevalence = _mean(gi_values[symptom])
            centered_outcome = [value - prevalence for value in gi_values[symptom]]
            for family in family_names:
                exposure_mean = _mean(exposures_by_family[family])
                centered_exposure = [value - exposure_mean for value in exposures_by_family[family]]
                beta_gi[symptom][family] = _mean(
                    [a * b for a, b in zip(centered_exposure, centered_outcome, strict=False)]
                )
            for compound in compounds:
                exposure_mean = _mean(exposures_by_compound[compound])
                centered_exposure = [value - exposure_mean for value in exposures_by_compound[compound]]
                alpha_gi[symptom][compound] = _mean(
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
            for compound in compounds:
                exposure_mean = _mean(exposures_by_compound[compound])
                centered_exposure = [value - exposure_mean for value in exposures_by_compound[compound]]
                alpha_mh[symptom][compound] = _mean(
                    [a * b for a, b in zip(centered_exposure, centered_outcome, strict=False)]
                )

        gi_burden_mean = _mean(gi_burden_values)
        centered_gi_burden = [value - gi_burden_mean for value in gi_burden_values]
        alpha_gi_burden = {}
        for compound in compounds:
            exposure_mean = _mean(exposures_by_compound[compound])
            centered_exposure = [value - exposure_mean for value in exposures_by_compound[compound]]
            alpha_gi_burden[compound] = _mean(
                [a * b for a, b in zip(centered_exposure, centered_gi_burden, strict=False)]
            )

        mh_burden_mean = _mean(mh_burden_values)
        centered_mh_burden = [value - mh_burden_mean for value in mh_burden_values]
        alpha_mh_burden = {}
        for compound in compounds:
            exposure_mean = _mean(exposures_by_compound[compound])
            centered_exposure = [value - exposure_mean for value in exposures_by_compound[compound]]
            alpha_mh_burden[compound] = _mean(
                [a * b for a, b in zip(centered_exposure, centered_mh_burden, strict=False)]
            )

        parameters = cls(
            gi_symptoms=gi_symptoms,
            mh_symptoms=mh_symptoms,
            compound_family_weights=compound_family_weights,
            beta_gi=beta_gi,
            beta_mh=beta_mh,
            alpha_gi=alpha_gi,
            alpha_mh=alpha_mh,
            gamma={symptom: {other: (0.4 if symptom == other else 0.05) for other in gi_symptoms} for symptom in gi_symptoms},
            lambda_mh={symptom: {other: (0.4 if symptom == other else 0.05) for other in mh_symptoms} for symptom in mh_symptoms},
            rho={mh: {"gi_burden": 0.15} for mh in mh_symptoms},
            psi={gi: {"mh_burden": 0.1} for gi in gi_symptoms},
            omega_gi={gi: {"mh_burden_x_pathway_support_gi": 0.0} for gi in gi_symptoms},
            omega_mh={mh: {"gi_burden_x_pathway_support_mh": 0.0} for mh in mh_symptoms},
            eta_gi={
                symptom: {pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("gi", 0.0) for pathway in pathway_names}
                for symptom in gi_symptoms
            },
            eta_mh={
                symptom: {pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("mh", 0.0) for pathway in pathway_names}
                for symptom in mh_symptoms
            },
            beta_gi_burden={family: 0.0 for family in family_names},
            alpha_gi_burden=alpha_gi_burden,
            gamma_gi_burden={symptom: 0.1 for symptom in gi_symptoms},
            psi_gi_burden={"mh_burden": 0.03},
            omega_gi_burden={"mh_burden_x_pathway_support_gi": 0.0},
            delta_gi_burden={},
            eta_gi_burden={pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("gi", 0.0) for pathway in pathway_names},
            beta_mh_burden={family: 0.0 for family in family_names},
            alpha_mh_burden=alpha_mh_burden,
            lambda_mh_burden={symptom: 0.1 for symptom in mh_symptoms},
            rho_mh_burden={"gi_burden": 0.05},
            omega_mh_burden={"gi_burden_x_pathway_support_mh": 0.0},
            delta_mh_burden={},
            eta_mh_burden={pathway: 0.2 * knowledge_graph.pathway_to_domain.get(pathway, {}).get("mh", 0.0) for pathway in pathway_names},
            intercept_gi={symptom: _logit(_mean(gi_values[symptom])) for symptom in gi_symptoms},
            intercept_mh={symptom: _logit(_mean(mh_values[symptom])) for symptom in mh_symptoms},
            intercept_gi_burden=_logit(_mean(gi_burden_values)),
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
        l1_cross_domain: float = 0.001,
        component_config: ModelComponentConfig | None = None,
        coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
        coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
        coupling_baseline_mode: str = "current",
        coupling_target_mode: str = "one_step_delta",
        coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
        coupling_aux_reg_weight: float = 0.0,
    ) -> "PatientParameters":
        parameters = cls.from_population(trajectories, knowledge_graph)
        priors = parameters.clone()
        transitions = _prepare_population_transitions(
            trajectories,
            coupling_horizon=coupling_horizon,
            coupling_deadzone=coupling_deadzone,
            coupling_baseline_mode=coupling_baseline_mode,
        )
        if not transitions:
            return parameters
        config = component_config or ModelComponentConfig()
        for _ in range(epochs):
            parameters.train_epoch(
                transitions,
                knowledge_graph,
                priors,
                learning_rate=learning_rate,
                prior_strength=prior_strength,
                l1_cross_domain=l1_cross_domain,
                component_config=config,
                coupling_target_mode=coupling_target_mode,
                coupling_direction_scale=coupling_direction_scale,
                coupling_aux_reg_weight=coupling_aux_reg_weight,
            )
            if config.use_patient_effects:
                parameters.update_hierarchical_patient_scales(
                    transitions,
                    initial_scale=config.patient_effect_prior_scale,
                )
        return parameters

    def update_hierarchical_patient_scales(
        self,
        transitions: Sequence[
            tuple[
                dict[str, float],
                dict[str, float],
                dict[str, float],
                dict[str, float],
                Sequence[PatientObservation],
                dict[str, float],
            ]
        ],
        *,
        initial_scale: float = 0.5,
        minimum_scale: float = 0.02,
        maximum_scale: float = 3.0,
        damping: float = 0.25,
    ) -> None:
        """Laplace/empirical-Bayes update for outcome-specific random-effect scales."""
        counts: dict[str, int] = {}
        for _compounds, _previous_gi, _previous_mh, context, _history, _labels in transitions:
            patient_id = _patient_id_from_context(context)
            if patient_id is not None:
                counts[patient_id] = counts.get(patient_id, 0) + 1

        def update_scale(effects: dict[str, float], current: float) -> float:
            if not effects:
                return min(max(current or initial_scale, minimum_scale), maximum_scale)
            current = min(max(current or initial_scale, minimum_scale), maximum_scale)
            prior_precision = 1.0 / (current * current)
            second_moments = []
            for patient_id, effect in effects.items():
                posterior_variance = 1.0 / (prior_precision + 0.25 * counts.get(patient_id, 0))
                second_moments.append(effect * effect + posterior_variance)
            target = sqrt(sum(second_moments) / len(second_moments))
            updated = (1.0 - damping) * current + damping * target
            return min(max(updated, minimum_scale), maximum_scale)

        for symptom in self.gi_symptoms:
            self.patient_scale_gi[symptom] = update_scale(
                self.patient_head_gi.get(symptom, {}),
                self.patient_scale_gi.get(symptom, initial_scale),
            )
        for symptom in self.mh_symptoms:
            self.patient_scale_mh[symptom] = update_scale(
                self.patient_head_mh.get(symptom, {}),
                self.patient_scale_mh.get(symptom, initial_scale),
            )
        self.patient_scale_gi_burden = update_scale(
            self.patient_head_gi_burden,
            self.patient_scale_gi_burden,
        )
        self.patient_scale_mh_burden = update_scale(
            self.patient_head_mh_burden,
            self.patient_scale_mh_burden,
        )

    def train_epoch(
        self,
        transitions: list[
            tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, float], Sequence[PatientObservation], dict[str, float]]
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
        direct_coupling_weight: float = DIRECT_COUPLING_AUX_WEIGHT,
        conditional_mh_coupling_weight: float = CONDITIONAL_MH_COUPLING_AUX_WEIGHT,
        component_config: ModelComponentConfig | None = None,
        coupling_target_mode: str = "one_step_delta",
        coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
        coupling_aux_reg_weight: float = 0.0,
    ) -> None:
        config = component_config or ModelComponentConfig()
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
            if config.fixed_coupling_coefficient is not None:
                self.impose_fixed_cross_domain_coupling(
                    config.cross_domain_direction,
                    config.fixed_coupling_coefficient,
                )
            families = self.family_exposures_from_compounds(compounds, knowledge_graph)
            active_compounds = compounds if config.use_compound_features else {}
            active_families = families if config.use_family_features else {}
            for compound in active_compounds:
                for symptom in self.gi_symptoms:
                    self.alpha_gi.setdefault(symptom, {}).setdefault(compound, 0.0)
                    priors.alpha_gi.setdefault(symptom, {}).setdefault(compound, 0.0)
                for symptom in self.mh_symptoms:
                    self.alpha_mh.setdefault(symptom, {}).setdefault(compound, 0.0)
                    priors.alpha_mh.setdefault(symptom, {}).setdefault(compound, 0.0)
                self.alpha_gi_burden.setdefault(compound, 0.0)
                priors.alpha_gi_burden.setdefault(compound, 0.0)
                self.alpha_mh_burden.setdefault(compound, 0.0)
                priors.alpha_mh_burden.setdefault(compound, 0.0)
            for family in active_families:
                for symptom in self.gi_symptoms:
                    self.beta_gi.setdefault(symptom, {}).setdefault(family, 0.0)
                    priors.beta_gi.setdefault(symptom, {}).setdefault(family, 0.0)
                for symptom in self.mh_symptoms:
                    self.beta_mh.setdefault(symptom, {}).setdefault(family, 0.0)
                    priors.beta_mh.setdefault(symptom, {}).setdefault(family, 0.0)
                self.beta_gi_burden.setdefault(family, 0.0)
                priors.beta_gi_burden.setdefault(family, 0.0)
                self.beta_mh_burden.setdefault(family, 0.0)
                priors.beta_mh_burden.setdefault(family, 0.0)
            pathway_values = (
                _stabilize_dict(knowledge_graph.pathway_activations_from_families(families))
                if config.use_pathway_features
                else {}
            )
            pathway_support = (
                _stabilize_dict(knowledge_graph.domain_support_from_pathways(pathway_values))
                if config.use_pathway_features
                else {}
            )
            history_family_values = (
                _history_family_feature_values(
                    history,
                    self,
                    knowledge_graph,
                    include_distributed_lags=config.use_distributed_lag_features,
                    include_exposure_history=config.use_exposure_history,
                    rolling_history_window=config.rolling_history_window,
                )
                if config.use_symptom_history
                else {}
            )
            gi_context_values = _compose_model_context(
                base_context_values,
                history,
                pathway_support,
                history_family_values=history_family_values,
                use_context_variables=config.use_context_variables,
                use_symptom_history=config.use_symptom_history,
                use_pathway_features=config.use_pathway_features,
                use_latent_patient_state=config.patient_state_summaries_enabled(),
                use_short_symptom_history=config.use_short_symptom_history,
                use_time_features=config.use_time_features,
                target_domain="gi",
            )
            mh_context_values = _compose_model_context(
                base_context_values,
                history,
                pathway_support,
                history_family_values=history_family_values,
                use_context_variables=config.use_context_variables,
                use_symptom_history=config.use_symptom_history,
                use_pathway_features=config.use_pathway_features,
                use_latent_patient_state=config.patient_state_summaries_enabled(),
                use_short_symptom_history=config.use_short_symptom_history,
                use_time_features=config.use_time_features,
                target_domain="mh",
            )
            cohort = _cohort_from_context(base_context_values)
            patient_id = _patient_id_from_context(base_context_values) if config.use_patient_effects else None
            gi_label_weight = _label_weight(base_context_values, "gi")
            mh_label_weight = _label_weight(base_context_values, "mh")
            coupling_weight = labels.get("coupling_transition_weight", 1.0) * gi_label_weight * mh_label_weight
            same_domain_gi = previous_gi if config.use_temporal_recurrence else {name: 0.0 for name in previous_gi}
            same_domain_mh = previous_mh if config.use_temporal_recurrence else {name: 0.0 for name in previous_mh}
            cross_domain_gi = _gi_coupling_state(previous_gi) if config.gi_to_mh_enabled() else {"gi_burden": 0.0}
            cross_domain_mh = _mh_coupling_state(previous_mh) if config.mh_to_gi_enabled() else {"mh_burden": 0.0}
            mediated_cross_domain_gi = (
                _cross_domain_mechanism_state("gi", previous_gi, pathway_support)
                if config.gi_to_mh_enabled()
                else {"gi_burden_x_pathway_support_gi": 0.0, "gi_burden_x_pathway_support_mh": 0.0}
            )
            mediated_cross_domain_mh = (
                _cross_domain_mechanism_state("mh", previous_mh, pathway_support)
                if config.mh_to_gi_enabled()
                else {"mh_burden_x_pathway_support_gi": 0.0, "mh_burden_x_pathway_support_mh": 0.0}
            )
            adaptive_features: dict[str, float] = {}
            adaptive_gi_to_mh_gate = 1.0
            adaptive_mh_to_gi_gate = 1.0
            if config.adaptive_coupling_enabled():
                adaptive_features = _adaptive_coupling_features(
                    compounds,
                    previous_gi,
                    previous_mh,
                    base_context_values,
                    history,
                )
                adaptive_gi_to_mh_gate, adaptive_mh_to_gi_gate = _adaptive_coupling_gates(
                    self.adaptive_coupling_weights,
                    adaptive_features,
                )
                cross_domain_gi = _scale_feature_values(cross_domain_gi, adaptive_gi_to_mh_gate)
                mediated_cross_domain_gi = _scale_feature_values(mediated_cross_domain_gi, adaptive_gi_to_mh_gate)
                cross_domain_mh = _scale_feature_values(cross_domain_mh, adaptive_mh_to_gi_gate)
                mediated_cross_domain_mh = _scale_feature_values(mediated_cross_domain_mh, adaptive_mh_to_gi_gate)

            for symptom in self.gi_symptoms:
                linear = self.intercept_gi.get(symptom, 0.0)
                linear += _dot(self.alpha_gi[symptom], active_compounds)
                linear += _dot(self.beta_gi[symptom], active_families)
                linear += _dot(self.gamma[symptom], same_domain_gi)
                linear += _dot(self.psi[symptom], cross_domain_mh)
                linear += _dot(self.omega_gi[symptom], mediated_cross_domain_mh)
                linear += _dot(self.delta_gi[symptom], gi_context_values)
                linear += _dot(self.eta_gi[symptom], pathway_values)
                if config.use_cohort_offsets:
                    linear += self.cohort_head_gi[symptom].get(cohort, 0.0)
                if patient_id is not None:
                    self.patient_head_gi.setdefault(symptom, {}).setdefault(patient_id, 0.0)
                    priors.patient_head_gi.setdefault(symptom, {}).setdefault(patient_id, 0.0)
                    linear += self.patient_head_gi[symptom].get(patient_id, 0.0)
                prediction = _sigmoid(linear)
                label = labels.get(f"gi::{symptom}", 0.0)
                class_weight = self.gi_class_weight.get(symptom, 1.0) if label >= 0.5 else 1.0
                error = (prediction - label) * class_weight * gi_label_weight

                self.intercept_gi[symptom] -= learning_rate * (
                    error + prior_strength * (self.intercept_gi[symptom] - priors.intercept_gi[symptom])
                )
                if config.use_cohort_offsets:
                    self.cohort_head_gi[symptom][cohort] -= learning_rate * (
                        error + prior_strength * self.cohort_head_gi[symptom][cohort]
                    )
                if patient_id is not None:
                    patient_effect_precision = 1.0 / max(
                        self.patient_scale_gi.get(symptom, config.patient_effect_prior_scale),
                        1e-6,
                    ) ** 2
                    self.patient_head_gi[symptom][patient_id] -= learning_rate * (
                        error
                        + prior_strength
                        * patient_effect_precision
                        * self.patient_head_gi[symptom][patient_id]
                    )
                for compound, value in active_compounds.items():
                    self.alpha_gi[symptom][compound] -= learning_rate * (
                        error * value + prior_strength * (self.alpha_gi[symptom][compound] - priors.alpha_gi[symptom][compound])
                    )
                for family, value in active_families.items():
                    self.beta_gi[symptom][family] -= learning_rate * (
                        error * value + prior_strength * (self.beta_gi[symptom][family] - priors.beta_gi[symptom][family])
                    )
                for name, value in same_domain_gi.items():
                    self.gamma[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.gamma[symptom][name] - priors.gamma[symptom][name])
                    )
                for name, value in cross_domain_mh.items():
                    self.psi[symptom].setdefault(name, 0.0)
                    priors.psi.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.psi[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.psi[symptom][name] - priors.psi[symptom][name])
                    )
                for name, value in mediated_cross_domain_mh.items():
                    self.omega_gi[symptom].setdefault(name, 0.0)
                    priors.omega_gi.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.omega_gi[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.omega_gi[symptom][name] - priors.omega_gi[symptom][name])
                    )
                for name, value in gi_context_values.items():
                    self.delta_gi[symptom].setdefault(name, 0.0)
                    priors.delta_gi.setdefault(symptom, {}).setdefault(name, 0.0)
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

            gi_burden_linear = self.intercept_gi_burden
            gi_burden_linear += _dot(self.alpha_gi_burden, active_compounds)
            gi_burden_linear += _dot(self.beta_gi_burden, active_families)
            gi_burden_linear += _dot(self.gamma_gi_burden, same_domain_gi)
            gi_burden_linear += _dot(self.psi_gi_burden, cross_domain_mh)
            gi_burden_linear += _dot(self.omega_gi_burden, mediated_cross_domain_mh)
            gi_burden_linear += _dot(self.delta_gi_burden, gi_context_values)
            gi_burden_linear += _dot(self.eta_gi_burden, pathway_values)
            if config.use_cohort_offsets:
                gi_burden_linear += self.cohort_head_gi_burden.get(cohort, 0.0)
            if patient_id is not None:
                self.patient_head_gi_burden.setdefault(patient_id, 0.0)
                priors.patient_head_gi_burden.setdefault(patient_id, 0.0)
                gi_burden_linear += self.patient_head_gi_burden.get(patient_id, 0.0)
            gi_burden_prediction = _sigmoid(gi_burden_linear)
            gi_burden_label = labels.get("gi_burden", 0.0)
            gi_burden_error = GI_BURDEN_LOSS_WEIGHT * (gi_burden_prediction - gi_burden_label) * gi_label_weight

            self.intercept_gi_burden -= learning_rate * (
                gi_burden_error + prior_strength * (self.intercept_gi_burden - priors.intercept_gi_burden)
            )
            if config.use_cohort_offsets:
                self.cohort_head_gi_burden[cohort] -= learning_rate * (
                    gi_burden_error + prior_strength * self.cohort_head_gi_burden[cohort]
                )
            if patient_id is not None:
                patient_effect_precision = 1.0 / max(self.patient_scale_gi_burden, 1e-6) ** 2
                self.patient_head_gi_burden[patient_id] -= learning_rate * (
                    gi_burden_error
                    + prior_strength
                    * patient_effect_precision
                    * self.patient_head_gi_burden[patient_id]
                )
            for compound, value in active_compounds.items():
                self.alpha_gi_burden[compound] -= learning_rate * (
                    gi_burden_error * value + prior_strength * (self.alpha_gi_burden[compound] - priors.alpha_gi_burden[compound])
                )
            for family, value in active_families.items():
                self.beta_gi_burden[family] -= learning_rate * (
                    gi_burden_error * value + prior_strength * (self.beta_gi_burden[family] - priors.beta_gi_burden[family])
                )
            for name, value in same_domain_gi.items():
                self.gamma_gi_burden[name] -= learning_rate * (
                    gi_burden_error * value
                    + prior_strength * (self.gamma_gi_burden[name] - priors.gamma_gi_burden[name])
                )
            for name, value in cross_domain_mh.items():
                self.psi_gi_burden.setdefault(name, 0.0)
                priors.psi_gi_burden.setdefault(name, 0.0)
                self.psi_gi_burden[name] -= learning_rate * (
                    gi_burden_error * value
                    + prior_strength * (self.psi_gi_burden[name] - priors.psi_gi_burden[name])
                )
                for symptom in self.gi_symptoms:
                    self.psi[symptom].setdefault(name, 0.0)
                    priors.psi.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.psi[symptom][name] -= learning_rate * CROSS_DOMAIN_BURDEN_AUX_WEIGHT * (
                        gi_burden_error * value
                        + prior_strength * (self.psi[symptom][name] - priors.psi[symptom][name])
                    )
            for name, value in mediated_cross_domain_mh.items():
                self.omega_gi_burden.setdefault(name, 0.0)
                priors.omega_gi_burden.setdefault(name, 0.0)
                self.omega_gi_burden[name] -= learning_rate * (
                    gi_burden_error * value
                    + prior_strength * (self.omega_gi_burden[name] - priors.omega_gi_burden[name])
                )
                for symptom in self.gi_symptoms:
                    self.omega_gi[symptom].setdefault(name, 0.0)
                    priors.omega_gi.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.omega_gi[symptom][name] -= learning_rate * CROSS_DOMAIN_BURDEN_AUX_WEIGHT * (
                        gi_burden_error * value
                        + prior_strength * (self.omega_gi[symptom][name] - priors.omega_gi[symptom][name])
                    )
            for name, value in gi_context_values.items():
                self.delta_gi_burden.setdefault(name, 0.0)
                priors.delta_gi_burden.setdefault(name, 0.0)
                self.delta_gi_burden[name] -= learning_rate * (
                    gi_burden_error * value
                    + prior_strength * (self.delta_gi_burden[name] - priors.delta_gi_burden[name])
                )
            for name, value in pathway_values.items():
                self.eta_gi_burden.setdefault(name, 0.0)
                priors.eta_gi_burden.setdefault(name, 0.0)
                self.eta_gi_burden[name] -= pathway_learning_rate * (
                    gi_burden_error * value
                    + pathway_prior_strength * (self.eta_gi_burden[name] - priors.eta_gi_burden[name])
                )

            for symptom in self.mh_symptoms:
                linear = self.intercept_mh.get(symptom, 0.0)
                linear += _dot(self.alpha_mh[symptom], active_compounds)
                linear += _dot(self.beta_mh[symptom], active_families)
                linear += _dot(self.lambda_mh[symptom], same_domain_mh)
                linear += _dot(self.rho[symptom], cross_domain_gi)
                linear += _dot(self.omega_mh[symptom], mediated_cross_domain_gi)
                linear += _dot(self.delta_mh[symptom], mh_context_values)
                linear += _dot(self.eta_mh[symptom], pathway_values)
                if config.use_cohort_offsets:
                    linear += self.cohort_head_mh[symptom].get(cohort, 0.0)
                if patient_id is not None:
                    self.patient_head_mh.setdefault(symptom, {}).setdefault(patient_id, 0.0)
                    priors.patient_head_mh.setdefault(symptom, {}).setdefault(patient_id, 0.0)
                    linear += self.patient_head_mh[symptom].get(patient_id, 0.0)
                prediction = _sigmoid(linear)
                label = labels.get(f"mh::{symptom}", 0.0)
                class_weight = self.mh_class_weight.get(symptom, 1.0) if label >= 0.5 else 1.0
                error = MH_LOSS_WEIGHT * (prediction - label) * class_weight * mh_label_weight

                self.intercept_mh[symptom] -= learning_rate * (
                    error + prior_strength * (self.intercept_mh[symptom] - priors.intercept_mh[symptom])
                )
                if config.use_cohort_offsets:
                    self.cohort_head_mh[symptom][cohort] -= learning_rate * (
                        error + prior_strength * self.cohort_head_mh[symptom][cohort]
                    )
                if patient_id is not None:
                    patient_effect_precision = 1.0 / max(
                        self.patient_scale_mh.get(symptom, config.patient_effect_prior_scale),
                        1e-6,
                    ) ** 2
                    self.patient_head_mh[symptom][patient_id] -= learning_rate * (
                        error
                        + prior_strength
                        * patient_effect_precision
                        * self.patient_head_mh[symptom][patient_id]
                    )
                for compound, value in active_compounds.items():
                    self.alpha_mh[symptom][compound] -= learning_rate * (
                        error * value + prior_strength * (self.alpha_mh[symptom][compound] - priors.alpha_mh[symptom][compound])
                    )
                for family, value in active_families.items():
                    self.beta_mh[symptom][family] -= learning_rate * (
                        error * value + prior_strength * (self.beta_mh[symptom][family] - priors.beta_mh[symptom][family])
                    )
                for name, value in same_domain_mh.items():
                    self.lambda_mh[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.lambda_mh[symptom][name] - priors.lambda_mh[symptom][name])
                    )
                for name, value in cross_domain_gi.items():
                    self.rho[symptom].setdefault(name, 0.0)
                    priors.rho.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.rho[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.rho[symptom][name] - priors.rho[symptom][name])
                    )
                for name, value in mediated_cross_domain_gi.items():
                    self.omega_mh[symptom].setdefault(name, 0.0)
                    priors.omega_mh.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.omega_mh[symptom][name] -= learning_rate * (
                        error * value + prior_strength * (self.omega_mh[symptom][name] - priors.omega_mh[symptom][name])
                    )
                for name, value in mh_context_values.items():
                    self.delta_mh[symptom].setdefault(name, 0.0)
                    priors.delta_mh.setdefault(symptom, {}).setdefault(name, 0.0)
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
                if cross_domain_gi:
                    ablated_linear = linear - _dot(self.rho[symptom], cross_domain_gi)
                    ablated_prediction = _sigmoid(ablated_linear)
                    predicted_coupling = prediction - ablated_prediction
                    if coupling_target_mode == "lagged_direction":
                        direction_weight = labels.get("mh_future_direction_weight", 0.0)
                        direction_label = labels.get("mh_future_direction_label", 0.0)
                        coupling_probability = _sigmoid(coupling_direction_scale * predicted_coupling)
                        coupling_error = (
                            conditional_mh_coupling_weight
                            * coupling_weight
                            * direction_weight
                            * coupling_direction_scale
                            * (coupling_probability - direction_label)
                        )
                        if coupling_aux_reg_weight > 0.0:
                            coupling_error += (
                                conditional_mh_coupling_weight
                                * coupling_weight
                                * coupling_aux_reg_weight
                                * (predicted_coupling - labels.get("mh_future_delta", 0.0))
                            )
                    else:
                        coupling_target = labels.get(f"mh_delta::{symptom}", label - previous_mh.get(symptom, 0.0))
                        coupling_error = conditional_mh_coupling_weight * coupling_weight * (
                            predicted_coupling - coupling_target
                        )
                    base_derivative = prediction * (1.0 - prediction)
                    for name, value in cross_domain_gi.items():
                        self.rho[symptom].setdefault(name, 0.0)
                        priors.rho.setdefault(symptom, {}).setdefault(name, 0.0)
                        gradient = value * base_derivative
                        self.rho[symptom][name] -= learning_rate * (
                            coupling_error * gradient
                            + prior_strength * (self.rho[symptom][name] - priors.rho[symptom][name])
                        )

            burden_linear = self.intercept_mh_burden
            burden_linear += _dot(self.alpha_mh_burden, active_compounds)
            burden_linear += _dot(self.beta_mh_burden, active_families)
            burden_linear += _dot(self.lambda_mh_burden, same_domain_mh)
            burden_linear += _dot(self.rho_mh_burden, cross_domain_gi)
            burden_linear += _dot(self.omega_mh_burden, mediated_cross_domain_gi)
            burden_linear += _dot(self.delta_mh_burden, mh_context_values)
            burden_linear += _dot(self.eta_mh_burden, pathway_values)
            if config.use_cohort_offsets:
                burden_linear += self.cohort_head_mh_burden.get(cohort, 0.0)
            if patient_id is not None:
                self.patient_head_mh_burden.setdefault(patient_id, 0.0)
                priors.patient_head_mh_burden.setdefault(patient_id, 0.0)
                burden_linear += self.patient_head_mh_burden.get(patient_id, 0.0)
            burden_prediction = _sigmoid(burden_linear)
            burden_label = labels.get("mh_burden", 0.0)
            burden_error = MH_BURDEN_LOSS_WEIGHT * (burden_prediction - burden_label) * mh_label_weight

            self.intercept_mh_burden -= learning_rate * (
                burden_error + prior_strength * (self.intercept_mh_burden - priors.intercept_mh_burden)
            )
            if config.use_cohort_offsets:
                self.cohort_head_mh_burden[cohort] -= learning_rate * (
                    burden_error + prior_strength * self.cohort_head_mh_burden[cohort]
                )
            if patient_id is not None:
                patient_effect_precision = 1.0 / max(self.patient_scale_mh_burden, 1e-6) ** 2
                self.patient_head_mh_burden[patient_id] -= learning_rate * (
                    burden_error
                    + prior_strength
                    * patient_effect_precision
                    * self.patient_head_mh_burden[patient_id]
                )
            for compound, value in active_compounds.items():
                self.alpha_mh_burden[compound] -= learning_rate * (
                    burden_error * value + prior_strength * (self.alpha_mh_burden[compound] - priors.alpha_mh_burden[compound])
                )
            for family, value in active_families.items():
                self.beta_mh_burden[family] -= learning_rate * (
                    burden_error * value + prior_strength * (self.beta_mh_burden[family] - priors.beta_mh_burden[family])
                )
            for name, value in same_domain_mh.items():
                self.lambda_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.lambda_mh_burden[name] - priors.lambda_mh_burden[name])
                )
            for name, value in cross_domain_gi.items():
                self.rho_mh_burden.setdefault(name, 0.0)
                priors.rho_mh_burden.setdefault(name, 0.0)
                self.rho_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.rho_mh_burden[name] - priors.rho_mh_burden[name])
                )
                for symptom in self.mh_symptoms:
                    self.rho[symptom].setdefault(name, 0.0)
                    priors.rho.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.rho[symptom][name] -= learning_rate * CROSS_DOMAIN_BURDEN_AUX_WEIGHT * (
                        burden_error * value
                        + prior_strength * (self.rho[symptom][name] - priors.rho[symptom][name])
                    )
            for name, value in mediated_cross_domain_gi.items():
                self.omega_mh_burden.setdefault(name, 0.0)
                priors.omega_mh_burden.setdefault(name, 0.0)
                self.omega_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.omega_mh_burden[name] - priors.omega_mh_burden[name])
                )
                for symptom in self.mh_symptoms:
                    self.omega_mh[symptom].setdefault(name, 0.0)
                    priors.omega_mh.setdefault(symptom, {}).setdefault(name, 0.0)
                    self.omega_mh[symptom][name] -= learning_rate * CROSS_DOMAIN_BURDEN_AUX_WEIGHT * (
                        burden_error * value
                        + prior_strength * (self.omega_mh[symptom][name] - priors.omega_mh[symptom][name])
                    )
            for name, value in mh_context_values.items():
                self.delta_mh_burden.setdefault(name, 0.0)
                priors.delta_mh_burden.setdefault(name, 0.0)
                self.delta_mh_burden[name] -= learning_rate * (
                    burden_error * value
                    + prior_strength * (self.delta_mh_burden[name] - priors.delta_mh_burden[name])
                )
            for name, value in pathway_values.items():
                self.eta_mh_burden[name] -= pathway_learning_rate * (
                    burden_error * value
                    + pathway_prior_strength * (self.eta_mh_burden[name] - priors.eta_mh_burden[name])
                )
            if cross_domain_gi:
                ablated_burden_linear = burden_linear - _dot(self.rho_mh_burden, cross_domain_gi)
                ablated_burden_prediction = _sigmoid(ablated_burden_linear)
                predicted_coupling = burden_prediction - ablated_burden_prediction
                if coupling_target_mode == "lagged_direction":
                    direction_weight = labels.get("mh_future_direction_weight", 0.0)
                    direction_label = labels.get("mh_future_direction_label", 0.0)
                    coupling_probability = _sigmoid(coupling_direction_scale * predicted_coupling)
                    coupling_error = (
                        direct_coupling_weight
                        * coupling_weight
                        * direction_weight
                        * coupling_direction_scale
                        * (coupling_probability - direction_label)
                    )
                    if coupling_aux_reg_weight > 0.0:
                        coupling_error += (
                            direct_coupling_weight
                            * coupling_weight
                            * coupling_aux_reg_weight
                            * (predicted_coupling - labels.get("mh_future_delta", 0.0))
                        )
                else:
                    coupling_target = labels.get("mh_delta", labels.get("mh_coupling_target", 0.0))
                    coupling_error = direct_coupling_weight * coupling_weight * (predicted_coupling - coupling_target)
                base_derivative = burden_prediction * (1.0 - burden_prediction)
                for name, value in cross_domain_gi.items():
                    self.rho_mh_burden.setdefault(name, 0.0)
                    priors.rho_mh_burden.setdefault(name, 0.0)
                    gradient = value * base_derivative
                    self.rho_mh_burden[name] -= learning_rate * (
                        coupling_error * gradient
                        + prior_strength * (self.rho_mh_burden[name] - priors.rho_mh_burden[name])
                    )
            if config.adaptive_coupling_enabled() and adaptive_features:
                adaptive_weight = labels.get("adaptive_coupling_weight", 0.0) * coupling_weight
                adaptive_lr = learning_rate * max(config.adaptive_coupling_loss_weight, 0.0)
                if adaptive_lr > 0.0 and adaptive_weight > 0.0:
                    for direction, gate, label in (
                        ("gi_to_mh", adaptive_gi_to_mh_gate, labels.get("adaptive_gi_to_mh_label", 0.0)),
                        ("mh_to_gi", adaptive_mh_to_gi_gate, labels.get("adaptive_mh_to_gi_label", 0.0)),
                    ):
                        gate_error = adaptive_weight * (gate - label)
                        for feature_name, value in adaptive_features.items():
                            key = f"{direction}::{feature_name}"
                            self.adaptive_coupling_weights.setdefault(key, 0.0)
                            priors.adaptive_coupling_weights.setdefault(key, 0.0)
                            self.adaptive_coupling_weights[key] -= adaptive_lr * (
                                gate_error * value
                                + prior_strength * (
                                    self.adaptive_coupling_weights[key] - priors.adaptive_coupling_weights[key]
                                )
                            )

        self.l1_shrink_cross_domain(learning_rate * l1_cross_domain)
        if config.fixed_coupling_coefficient is not None:
            self.impose_fixed_cross_domain_coupling(
                config.cross_domain_direction,
                config.fixed_coupling_coefficient,
            )
        if config.constrain_positive_coupling:
            self.clip_cross_domain_coupling()


@dataclass(slots=True)
class JointSymptomRiskModel:
    """Proposal-aligned one-step Pearl SCM under sequential ignorability."""

    knowledge_graph: MechanisticKnowledgeGraph
    parameters: PatientParameters
    treatment_model: TreatmentAssignmentModel | None = None
    component_config: ModelComponentConfig = field(default_factory=ModelComponentConfig)
    meta_coupling_policy: dict[str, object] | None = None
    transformer_encoder: object | None = field(default=None, repr=False, compare=False)

    @staticmethod
    def _meta_coupling_features(
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None,
    ) -> dict[str, float]:
        history = list(history or [])
        context_values = context.values if context is not None else {}
        gi_burdens = [_symptom_burden(observation.symptoms.gi) for observation in history] or [
            _symptom_burden(previous_symptoms.gi)
        ]
        mh_burdens = [_symptom_burden(observation.symptoms.mh) for observation in history] or [
            _symptom_burden(previous_symptoms.mh)
        ]
        return {
            "bias": 1.0,
            "previous_gi_burden": _symptom_burden(previous_symptoms.gi),
            "previous_mh_burden": _symptom_burden(previous_symptoms.mh),
            "gi_burden_mean_3": _mean(gi_burdens[-3:]),
            "mh_burden_mean_3": _mean(mh_burdens[-3:]),
            "gi_burden_delta": gi_burdens[-1] - gi_burdens[-2] if len(gi_burdens) >= 2 else 0.0,
            "mh_burden_delta": mh_burdens[-1] - mh_burdens[-2] if len(mh_burdens) >= 2 else 0.0,
            "joint_burden": _symptom_burden(previous_symptoms.gi) + _symptom_burden(previous_symptoms.mh),
            "time_gap_days": float(context_values.get("time_gap_days", 1.0)),
            "compound_count": float(len(compounds)),
            "compound_mass": sum(abs(value) for value in compounds.values()),
        }

    @staticmethod
    def _standardize_meta_features(
        features: dict[str, float],
        means: dict[str, float],
        scales: dict[str, float],
    ) -> dict[str, float]:
        return {
            name: (features.get(name, 0.0) - means.get(name, 0.0)) / max(scales.get(name, 1.0), 1e-6)
            for name in means
        }

    def _select_meta_coupling_direction(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None,
    ) -> str:
        policy = self.meta_coupling_policy or {}
        centroids = policy.get("centroids")
        means = policy.get("feature_means")
        scales = policy.get("feature_scales")
        default_direction = str(policy.get("default_direction", self.component_config.cross_domain_direction))
        if not isinstance(centroids, dict) or not isinstance(means, dict) or not isinstance(scales, dict):
            return default_direction
        features = self._standardize_meta_features(
            self._meta_coupling_features(compounds, previous_symptoms, context, history),
            {str(k): float(v) for k, v in means.items()},
            {str(k): float(v) for k, v in scales.items()},
        )
        best_direction = default_direction
        best_distance = float("inf")
        for direction, centroid_payload in centroids.items():
            if not isinstance(centroid_payload, dict):
                continue
            centroid = {str(k): float(v) for k, v in centroid_payload.items()}
            distance = sum((features.get(name, 0.0) - centroid.get(name, 0.0)) ** 2 for name in features)
            if distance < best_distance:
                best_distance = distance
                best_direction = str(direction)
        return best_direction

    def _with_coupling_direction(self, direction: str) -> "JointSymptomRiskModel":
        return replace(
            self,
            component_config=replace(
                self.component_config,
                use_cross_domain_coupling=direction != "none",
                cross_domain_direction=direction,
                use_meta_coupling_policy=False,
            ),
        )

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
                        *tuple(sorted(f"MH::{name}_t-1" for name in self.parameters.psi.get(symptom, {}) if name == "mh_burden")),
                        *tuple(sorted(f"M::{name}_t" for name in self.parameters.omega_gi.get(symptom, {}))),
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
                        *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.rho.get(symptom, {}) if name == "gi_burden")),
                        *tuple(sorted(f"M::{name}_t" for name in self.parameters.omega_mh.get(symptom, {}))),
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
                    *tuple(sorted(f"GI::{name}_t-1" for name in self.parameters.rho_mh_burden if name == "gi_burden")),
                    *tuple(sorted(f"M::{name}_t" for name in self.parameters.omega_mh_burden)),
                    *tuple(sorted(f"X::{name}_t" for name in self.parameters.delta_mh_burden)),
                ),
                noise="eps::MH::burden_t",
            )
        )
        return equations

    def exogenous_noise_variables(self) -> tuple[str, ...]:
        return tuple(equation.noise for equation in self.structural_equations())

    def _transformer_feature_names(self, trajectories):
        compounds = sorted(self.knowledge_graph.compound_to_family)
        families = sorted(self.knowledge_graph.family_to_pathway)
        pathways = sorted(self.knowledge_graph.pathway_to_domain)
        contexts = sorted({k for t in trajectories for o in t.observations for k in o.context.values})
        return compounds, families, pathways, contexts

    def _transformer_vector(self, observation, names):
        compounds, families, pathways, contexts = names
        family_values = self.knowledge_graph.family_exposures(observation.food)
        pathway_values = self.knowledge_graph.pathway_activations_from_families(family_values)
        values = []
        for domain, symptoms in (("gi", self.parameters.gi_symptoms), ("mh", self.parameters.mh_symptoms)):
            values.extend(float(getattr(observation.symptoms, domain).get(s, 0.0)) for s in symptoms)
        values.extend(float(observation.food.compounds.get(c, 0.0)) for c in compounds)
        values.extend(float(family_values.get(f, 0.0)) for f in families)
        values.extend(float(pathway_values.get(p, 0.0)) for p in pathways)
        values.extend(float(observation.context.values.get(c, 0.0)) for c in contexts)
        return values

    def fit_longitudinal_transformer(self, trajectories, epochs=8, learning_rate=0.001):
        """Fit the optional causal state head to next-observation logit residuals."""
        if not self.component_config.use_learned_longitudinal_state:
            return self
        from .longitudinal_transformer import CausalLongitudinalTransformer, LongitudinalTransformerConfig, require_torch
        require_torch()
        import torch
        names = self._transformer_feature_names(trajectories)
        heads = [("gi", s) for s in self.parameters.gi_symptoms] + [("mh", s) for s in self.parameters.mh_symptoms]
        self.transformer_encoder = CausalLongitudinalTransformer(len(self._transformer_vector(trajectories[0].observations[0], names)), len(heads), LongitudinalTransformerConfig(enabled=True, hidden_dim=self.component_config.transformer_hidden_dim, layers=self.component_config.transformer_layers, attention_heads=self.component_config.transformer_attention_heads, dropout=self.component_config.transformer_dropout, time_scales=self.component_config.transformer_time_scales))
        self.transformer_encoder.feature_names = names
        optimizer = torch.optim.Adam(self.transformer_encoder.parameters(), lr=learning_rate)
        self.transformer_encoder.train()
        for _ in range(epochs):
            losses = []
            for trajectory in trajectories:
                for i in range(1, len(trajectory.observations)):
                    prefix = trajectory.observations[:i]
                    x = torch.tensor([[self._transformer_vector(o, names) for o in prefix]], dtype=torch.float32)
                    elapsed = torch.tensor([[float(o.time_index - prefix[0].time_index) for o in prefix]], dtype=torch.float32)
                    base = self._predict_without_transformer(prefix[-1], trajectory.observations[i].food, prefix)
                    target = torch.tensor([[_logit(float(getattr(trajectory.observations[i].symptoms, d).get(s, 0.5))) for d,s in heads]], dtype=torch.float32) - torch.tensor([base], dtype=torch.float32)
                    loss = torch.mean((self.transformer_encoder.delta(x, elapsed) - target) ** 2)
                    optimizer.zero_grad(); loss.backward(); optimizer.step(); losses.append(loss)
        self.transformer_encoder.eval()
        return self

    def _predict_without_transformer(self, previous, food, history):
        encoder = self.transformer_encoder
        self.transformer_encoder = None
        try:
            logits = self._structural_logits(food.compounds, previous.symptoms, previous.context, history)
            return [logits[0][s] for s in self.parameters.gi_symptoms] + [logits[1][s] for s in self.parameters.mh_symptoms]
        finally:
            self.transformer_encoder = encoder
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
        pathway_values = (
            _stabilize_dict(self.knowledge_graph.pathway_activations_from_families(families))
            if self.component_config.use_pathway_features
            else {}
        )
        pathway_support = (
            _stabilize_dict(self.knowledge_graph.domain_support_from_pathways(pathway_values))
            if self.component_config.use_pathway_features
            else {}
        )
        effective_history = list(history or [])
        if (
            self.component_config.use_symptom_history
            and self.component_config.use_patient_warmup
            and not effective_history
        ):
            effective_history = [
                PatientObservation(
                    time_index=0,
                    food=FoodItem(food_id="history", name="history", compounds={}),
                    symptoms=previous_symptoms,
                    context=context or ContextFeatures(),
                )
            ]
        history_family_values = (
            _history_family_feature_values(
                effective_history,
                self.parameters,
                self.knowledge_graph,
                include_distributed_lags=self.component_config.use_distributed_lag_features,
                include_exposure_history=self.component_config.use_exposure_history,
                rolling_history_window=self.component_config.rolling_history_window,
            )
            if self.component_config.use_symptom_history
            else {}
        )
        gi_context_values = _compose_model_context(
            base_context_values,
            effective_history,
            pathway_support,
            history_family_values=history_family_values,
            use_context_variables=self.component_config.use_context_variables,
            use_symptom_history=self.component_config.use_symptom_history,
            use_pathway_features=self.component_config.use_pathway_features,
            use_latent_patient_state=self.component_config.patient_state_summaries_enabled(),
                use_short_symptom_history=self.component_config.use_short_symptom_history,
                use_time_features=self.component_config.use_time_features,
            target_domain="gi",
        )
        mh_context_values = _compose_model_context(
            base_context_values,
            effective_history,
            pathway_support,
            history_family_values=history_family_values,
            use_context_variables=self.component_config.use_context_variables,
            use_symptom_history=self.component_config.use_symptom_history,
            use_pathway_features=self.component_config.use_pathway_features,
            use_latent_patient_state=self.component_config.patient_state_summaries_enabled(),
                use_short_symptom_history=self.component_config.use_short_symptom_history,
                use_time_features=self.component_config.use_time_features,
            target_domain="mh",
        )
        cohort = _cohort_from_context(base_context_values)
        patient_id = _patient_id_from_context(base_context_values) if self.component_config.use_patient_effects else None
        cohort_bias_enabled = self.component_config.use_cohort_offsets
        active_compounds = compounds if self.component_config.use_compound_features else {}
        active_families = families if self.component_config.use_family_features else {}
        same_domain_gi = (
            previous_symptoms.gi
            if self.component_config.use_temporal_recurrence
            else {name: 0.0 for name in previous_symptoms.gi}
        )
        same_domain_mh = (
            previous_symptoms.mh
            if self.component_config.use_temporal_recurrence
            else {name: 0.0 for name in previous_symptoms.mh}
        )
        cross_domain_gi = _gi_coupling_state(previous_symptoms.gi) if self.component_config.gi_to_mh_enabled() else {"gi_burden": 0.0}
        cross_domain_mh = _mh_coupling_state(previous_symptoms.mh) if self.component_config.mh_to_gi_enabled() else {"mh_burden": 0.0}
        mediated_cross_domain_gi = (
            _cross_domain_mechanism_state("gi", previous_symptoms.gi, pathway_support)
            if self.component_config.gi_to_mh_enabled()
            else {"gi_burden_x_pathway_support_gi": 0.0, "gi_burden_x_pathway_support_mh": 0.0}
        )
        mediated_cross_domain_mh = (
            _cross_domain_mechanism_state("mh", previous_symptoms.mh, pathway_support)
            if self.component_config.mh_to_gi_enabled()
            else {"mh_burden_x_pathway_support_gi": 0.0, "mh_burden_x_pathway_support_mh": 0.0}
        )
        if self.component_config.adaptive_coupling_enabled():
            adaptive_features = _adaptive_coupling_features(
                compounds,
                previous_symptoms.gi,
                previous_symptoms.mh,
                base_context_values,
                effective_history,
            )
            gi_to_mh_gate, mh_to_gi_gate = _adaptive_coupling_gates(
                self.parameters.adaptive_coupling_weights,
                adaptive_features,
            )
            cross_domain_gi = _scale_feature_values(cross_domain_gi, gi_to_mh_gate)
            mediated_cross_domain_gi = _scale_feature_values(mediated_cross_domain_gi, gi_to_mh_gate)
            cross_domain_mh = _scale_feature_values(cross_domain_mh, mh_to_gi_gate)
            mediated_cross_domain_mh = _scale_feature_values(mediated_cross_domain_mh, mh_to_gi_gate)

        gi_linear: dict[str, float] = {}
        mh_linear: dict[str, float] = {}
        for symptom in self.parameters.gi_symptoms:
            linear = self.parameters.intercept_gi.get(symptom, 0.0)
            linear += _dot(self.parameters.alpha_gi.get(symptom, {}), active_compounds)
            linear += _dot(self.parameters.beta_gi.get(symptom, {}), active_families)
            linear += _dot(self.parameters.gamma.get(symptom, {}), same_domain_gi)
            linear += _dot(self.parameters.psi.get(symptom, {}), cross_domain_mh)
            linear += _dot(self.parameters.omega_gi.get(symptom, {}), mediated_cross_domain_mh)
            linear += _dot(self.parameters.delta_gi.get(symptom, {}), gi_context_values)
            linear += _dot(self.parameters.eta_gi.get(symptom, {}), pathway_values)
            if cohort_bias_enabled:
                linear += self.parameters.cohort_head_gi.get(symptom, {}).get(cohort, 0.0)
            if patient_id is not None:
                linear += self.parameters.patient_head_gi.get(symptom, {}).get(patient_id, 0.0)
            gi_linear[symptom] = linear
        for symptom in self.parameters.mh_symptoms:
            linear = self.parameters.intercept_mh.get(symptom, 0.0)
            linear += _dot(self.parameters.alpha_mh.get(symptom, {}), active_compounds)
            linear += _dot(self.parameters.beta_mh.get(symptom, {}), active_families)
            linear += _dot(self.parameters.lambda_mh.get(symptom, {}), same_domain_mh)
            linear += _dot(self.parameters.rho.get(symptom, {}), cross_domain_gi)
            linear += _dot(self.parameters.omega_mh.get(symptom, {}), mediated_cross_domain_gi)
            linear += _dot(self.parameters.delta_mh.get(symptom, {}), mh_context_values)
            linear += _dot(self.parameters.eta_mh.get(symptom, {}), pathway_values)
            if cohort_bias_enabled:
                linear += self.parameters.cohort_head_mh.get(symptom, {}).get(cohort, 0.0)
            if patient_id is not None:
                linear += self.parameters.patient_head_mh.get(symptom, {}).get(patient_id, 0.0)
            mh_linear[symptom] = linear
        gi_burden_linear = self.parameters.intercept_gi_burden
        gi_burden_linear += _dot(self.parameters.alpha_gi_burden, active_compounds)
        gi_burden_linear += _dot(self.parameters.beta_gi_burden, active_families)
        gi_burden_linear += _dot(self.parameters.gamma_gi_burden, same_domain_gi)
        gi_burden_linear += _dot(self.parameters.psi_gi_burden, cross_domain_mh)
        gi_burden_linear += _dot(self.parameters.omega_gi_burden, mediated_cross_domain_mh)
        gi_burden_linear += _dot(self.parameters.delta_gi_burden, gi_context_values)
        gi_burden_linear += _dot(self.parameters.eta_gi_burden, pathway_values)
        if cohort_bias_enabled:
            gi_burden_linear += self.parameters.cohort_head_gi_burden.get(cohort, 0.0)
        if patient_id is not None:
            gi_burden_linear += self.parameters.patient_head_gi_burden.get(patient_id, 0.0)

        mh_burden_linear = self.parameters.intercept_mh_burden
        mh_burden_linear += _dot(self.parameters.alpha_mh_burden, active_compounds)
        mh_burden_linear += _dot(self.parameters.beta_mh_burden, active_families)
        mh_burden_linear += _dot(self.parameters.lambda_mh_burden, same_domain_mh)
        mh_burden_linear += _dot(self.parameters.rho_mh_burden, cross_domain_gi)
        mh_burden_linear += _dot(self.parameters.omega_mh_burden, mediated_cross_domain_gi)
        mh_burden_linear += _dot(self.parameters.delta_mh_burden, mh_context_values)
        mh_burden_linear += _dot(self.parameters.eta_mh_burden, pathway_values)
        if cohort_bias_enabled:
            mh_burden_linear += self.parameters.cohort_head_mh_burden.get(cohort, 0.0)
        if patient_id is not None:
            mh_burden_linear += self.parameters.patient_head_mh_burden.get(patient_id, 0.0)
        return gi_linear, mh_linear, gi_burden_linear, mh_burden_linear

    def _gi_burden_head_active(self) -> bool:
        return (
            abs(self.parameters.intercept_gi_burden) > 1e-12
            or any(abs(value) > 1e-12 for weights in (
                self.parameters.alpha_gi_burden,
                self.parameters.beta_gi_burden,
                self.parameters.gamma_gi_burden,
                self.parameters.psi_gi_burden,
                self.parameters.omega_gi_burden,
                self.parameters.delta_gi_burden,
                self.parameters.eta_gi_burden,
                self.parameters.cohort_head_gi_burden,
            ) for value in weights.values())
        )

    def _mh_burden_head_active(self) -> bool:
        return (
            abs(self.parameters.intercept_mh_burden) > 1e-12
            or any(abs(value) > 1e-12 for weights in (
                self.parameters.alpha_mh_burden, self.parameters.beta_mh_burden,
                self.parameters.lambda_mh_burden, self.parameters.rho_mh_burden,
                self.parameters.omega_mh_burden, self.parameters.delta_mh_burden,
                self.parameters.eta_mh_burden, self.parameters.cohort_head_mh_burden,
            ) for value in weights.values())
        )

    def predict_next_logits(self, food, previous_symptoms, context=None, history=None,
                            remove_families=None):
        """Population logits for separate symptom and burden heads.

        Personalization adds residuals here; it never replaces the graph/history
        predictor. Optional proxy blending is represented on its effective logit
        scale. The main longitudinal configuration leaves that proxy disabled.
        """
        if self.component_config.use_meta_coupling_policy and self.meta_coupling_policy is not None:
            direction = self._select_meta_coupling_direction(food.compounds, previous_symptoms, context, history)
            return self._with_coupling_direction(direction).predict_next_logits(
                food, previous_symptoms, context, history, remove_families)
        gi, mh, gi_burden, mh_burden = self._structural_logits(
            food.compounds, previous_symptoms, context, history, remove_families)
        if self.component_config.use_learned_longitudinal_state and self.transformer_encoder is not None and history:
            import torch
            names = getattr(self.transformer_encoder, "feature_names", None)
            if names is not None:
                prefix = list(history)
                x = torch.tensor([[self._transformer_vector(o, names) for o in prefix]], dtype=torch.float32)
                elapsed = torch.tensor([[float(o.time_index - prefix[0].time_index) for o in prefix]], dtype=torch.float32)
                with torch.no_grad():
                    delta = self.transformer_encoder.delta(x, elapsed)[0].tolist()
                for symptom, value in zip(self.parameters.gi_symptoms, delta[:len(self.parameters.gi_symptoms)]): gi[symptom] += value
                for symptom, value in zip(self.parameters.mh_symptoms, delta[len(self.parameters.gi_symptoms):]): mh[symptom] += value
        if not self._gi_burden_head_active():
            gi_burden = _logit(_symptom_burden({k: _sigmoid(v) for k, v in gi.items()}))
        if not self._mh_burden_head_active():
            mh_burden = _logit(_mh_burden({k: _sigmoid(v) for k, v in mh.items()}))
        if self.component_config.use_temporal_proxy and self._temporal_proxy_risk(
                food.compounds, previous_symptoms, context) is not None:
            risk = self.solve_structural_equations(food.compounds, previous_symptoms, context,
                                                    history, remove_families)
            return ({k: _logit(v) for k, v in risk.gi.items()},
                    {k: _logit(v) for k, v in risk.mh.items()},
                    _logit(risk.gi_burden), _logit(risk.mh_burden))
        return gi, mh, gi_burden, mh_burden

    def solve_structural_equations(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        exogenous_noise: dict[str, float] | None = None,
    ) -> RiskVector:
        gi_linear, mh_linear, gi_burden_linear, mh_burden_linear = self._structural_logits(
            compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
        )
        gi_prob = {symptom: _sigmoid(value) for symptom, value in gi_linear.items()}
        mh_prob = {symptom: _sigmoid(value) for symptom, value in mh_linear.items()}
        gi_burden_prob = _sigmoid(gi_burden_linear)
        mh_burden_prob = _sigmoid(mh_burden_linear)
        gi_burden_head_active = self._gi_burden_head_active()
        if not gi_burden_head_active:
            gi_burden_prob = _symptom_burden(gi_prob)
        if not self._mh_burden_head_active():
            mh_burden_prob = _mh_burden(mh_prob)
        temporal_proxy_risk = (
            self._temporal_proxy_risk(compounds, previous_symptoms, context)
            if self.component_config.use_temporal_proxy
            else None
        )
        if temporal_proxy_risk is not None:
            for symptom, probability in temporal_proxy_risk.gi.items():
                gi_prob[symptom] = 0.25 * gi_prob.get(symptom, probability) + 0.75 * probability
            for symptom, probability in temporal_proxy_risk.mh.items():
                mh_prob[symptom] = 0.25 * mh_prob.get(symptom, probability) + 0.75 * probability
            if temporal_proxy_risk.gi_burden is not None:
                gi_burden_prob = 0.25 * gi_burden_prob + 0.75 * temporal_proxy_risk.gi_burden
            if temporal_proxy_risk.mh_burden is not None:
                mh_burden_prob = 0.25 * mh_burden_prob + 0.75 * temporal_proxy_risk.mh_burden
        if exogenous_noise is None:
            return RiskVector(gi=gi_prob, mh=mh_prob, gi_burden=gi_burden_prob, mh_burden=mh_burden_prob)
        gi_realized = {
            symptom: 1.0 if gi_prob[symptom] >= exogenous_noise.get(f"eps::GI::{symptom}_t", 0.5) else 0.0
            for symptom in gi_prob
        }
        mh_realized = {
            symptom: 1.0 if mh_prob[symptom] >= exogenous_noise.get(f"eps::MH::{symptom}_t", 0.5) else 0.0
            for symptom in mh_prob
        }
        gi_burden_realized = 1.0 if gi_burden_prob >= exogenous_noise.get("eps::GI::burden_t", 0.5) else 0.0
        mh_burden_realized = 1.0 if mh_burden_prob >= exogenous_noise.get("eps::MH::burden_t", 0.5) else 0.0
        return RiskVector(gi=gi_realized, mh=mh_realized, gi_burden=gi_burden_realized, mh_burden=mh_burden_realized)

    def _predict_structural_response(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        exogenous_noise: dict[str, float] | None = None,
    ) -> RiskVector:
        if self.component_config.use_meta_coupling_policy and self.meta_coupling_policy is not None:
            direction = self._select_meta_coupling_direction(compounds, previous_symptoms, context, history)
            return self._with_coupling_direction(direction).solve_structural_equations(
                compounds,
                previous_symptoms,
                context,
                history=history,
                remove_families=remove_families,
                exogenous_noise=exogenous_noise,
            )
        return self.solve_structural_equations(
            compounds,
            previous_symptoms,
            context,
            history=history,
            remove_families=remove_families,
            exogenous_noise=exogenous_noise,
        )

    def _temporal_proxy_risk(
        self,
        compounds: dict[str, float],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
    ) -> RiskVector | None:
        context_values = context.values if context is not None else {}
        if context_values.get("cohort_ai4fooddb_temporal", 0.0) < 0.5:
            return None

        steps = compounds.get("avg_daily_steps", context_values.get("avg_daily_steps", 0.0))
        calories = compounds.get("avg_daily_calories", 0.0)
        water_liters = compounds.get("water", 0.0) + compounds.get("water_ml", 0.0) / 1000.0
        water_liters += 0.5 * compounds.get("other_beverages_ml", 0.0) / 1000.0
        meals_per_day = compounds.get("meals_per_day", 0.0)
        appetite_score = compounds.get("appetite_score", 0.0)
        sugar = compounds.get("sugar", 0.0)
        fat = compounds.get("total_fat", 0.0)
        alcohol = compounds.get("alcohol", 0.0) + compounds.get("alcohol_units_midpoint", 0.0) / 5.0
        caffeine = compounds.get("caffeine", 0.0)
        fiber = compounds.get("fiber", 0.0)

        stress_norm = _normalize_by(context_values.get("daily_stress_score", 0.0), 100.0)
        sleep_quality = context_values.get("sleep_quality_score", 0.0)
        poor_sleep = 1.0 - _normalize_by(sleep_quality, 100.0) if sleep_quality > 0.0 else 0.6
        sleep_debt = _clip01((420.0 - context_values.get("minutes_asleep", 420.0)) / 180.0)
        low_activity = 1.0 - _normalize_by(steps, 8000.0)
        low_water = 1.0 - _normalize_by(water_liters, 3.0)
        fiber_norm = _normalize_by(fiber, 5.0)
        sugar_norm = _normalize_by(sugar, 5.0)
        fat_norm = _normalize_by(fat, 4.0)
        alcohol_norm = _normalize_by(alcohol, 2.0)
        caffeine_norm = _normalize_by(caffeine, 2.0)
        glucose_variability = _normalize_by(context_values.get("glucose_excursion", 0.0), 80.0)
        meals_irregularity = 1.0 - _normalize_by(meals_per_day, 4.0) if meals_per_day > 0.0 else 0.25
        calorie_load = _normalize_by(calories, 2500.0) if calories > 0.0 else 0.5
        appetite_norm = _normalize_by(appetite_score, 5.0) if appetite_score > 0.0 else 0.5

        constipation = _clip01(
            0.20 * previous_symptoms.gi.get("constipation", 0.0)
            + 0.18 * low_water
            + 0.16 * low_activity
            + 0.14 * (1.0 - fiber_norm)
            + 0.10 * poor_sleep
            + 0.08 * sleep_debt
            + 0.09 * stress_norm
            + 0.05 * meals_irregularity
        )
        diarrhea = _clip01(
            0.20 * previous_symptoms.gi.get("diarrhea", 0.0)
            + 0.20 * stress_norm
            + 0.14 * sugar_norm
            + 0.10 * fat_norm
            + 0.10 * alcohol_norm
            + 0.08 * caffeine_norm
            + 0.08 * glucose_variability
            + 0.05 * calorie_load
            + 0.05 * appetite_norm
        )
        bowel_urgency = _clip01(0.65 * diarrhea + 0.20 * stress_norm + 0.15 * caffeine_norm)
        abnormal_stool = _clip01(max(constipation, diarrhea))
        irregularity = _clip01(
            max(
                0.20 * previous_symptoms.gi.get("bowel_frequency_irregular", 0.0),
                constipation,
                diarrhea,
                abs(constipation - diarrhea),
                meals_irregularity,
            )
        )

        psych_anchor = 0.20 * context_values.get("any_psych_medication", 0.0)
        previous_stress = previous_symptoms.mh.get("stress_level", 0.0)
        stress_level = _clip01(
            0.50 * stress_norm
            + 0.20 * poor_sleep
            + 0.10 * sleep_debt
            + 0.10 * previous_stress
            + 0.05 * glucose_variability
            + 0.05 * psych_anchor
        )
        return RiskVector(
            gi={
                "bowel_urgency": bowel_urgency,
                "constipation": constipation,
                "diarrhea": diarrhea,
                "abnormal_stool_form": abnormal_stool,
                "bowel_frequency_irregular": irregularity,
            },
            mh={"stress_level": stress_level},
            gi_burden=sum((bowel_urgency, constipation, diarrhea, abnormal_stool, irregularity)) / 5.0,
            mh_burden=stress_level,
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

    def predict_mh_given_gi(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        *,
        conditioned_gi: dict[str, float] | None = None,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        remove_families: set[str] | None = None,
        use_predicted_gi: bool = False,
    ) -> RiskVector:
        effective_gi = dict(conditioned_gi or previous_symptoms.gi)
        if use_predicted_gi:
            predicted = self.predict_next_risk(
                food,
                previous_symptoms,
                context=context,
                history=history,
                remove_families=remove_families,
            )
            effective_gi = dict(predicted.gi)
        conditioned_previous = SymptomState(gi=effective_gi, mh=dict(previous_symptoms.mh))
        return self._predict_structural_response(
            food.compounds,
            conditioned_previous,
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
        l1_cross_domain: float = 0.001,
    ) -> "JointSymptomRiskModel":
        trained_parameters = PatientParameters.fit_population(
            trajectories,
            self.knowledge_graph,
            epochs=epochs,
            learning_rate=learning_rate,
            prior_strength=prior_strength,
            l1_cross_domain=l1_cross_domain,
            component_config=self.component_config,
        )
        return replace(self, parameters=trained_parameters)

    def training_loss(
        self,
        trajectories: list[PatientTrajectory],
        *,
        direct_coupling_weight: float = DIRECT_COUPLING_AUX_WEIGHT,
        conditional_mh_coupling_weight: float = CONDITIONAL_MH_COUPLING_AUX_WEIGHT,
    ) -> float:
        losses: list[float] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for index, (previous, current) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
                transition_context = ContextFeatures(
                    values={**_transition_context(previous, current), **_patient_context_values(trajectory.patient_id)}
                )
                history = _HistoryWindow(ordered, index)
                risk = self.estimate_do_risk(
                    current.food,
                    previous.symptoms,
                    transition_context,
                    history=history,
                )
                transition_context = {**_transition_context(previous, current), **_patient_context_values(trajectory.patient_id)}
                gi_weight = _label_weight(transition_context, "gi")
                mh_weight = _label_weight(transition_context, "mh")
                coupling_weight = _coupling_transition_weight(previous.symptoms, current.symptoms) * gi_weight * mh_weight
                for symptom, label in current.symptoms.gi.items():
                    losses.append(gi_weight * _log_loss(label, risk.gi.get(symptom, 0.5)))
                for symptom, label in current.symptoms.mh.items():
                    losses.append(MH_LOSS_WEIGHT * mh_weight * _log_loss(label, risk.mh.get(symptom, 0.5)))
                losses.append(
                    GI_BURDEN_LOSS_WEIGHT
                    * gi_weight
                    * _log_loss(_symptom_burden(current.symptoms.gi), risk.gi_burden if risk.gi_burden is not None else 0.5)
                )
                losses.append(
                    mh_weight * _log_loss(_mh_burden(current.symptoms.mh), risk.mh_burden if risk.mh_burden is not None else 0.5)
                )
                if _symptom_burden(previous.symptoms.gi) <= 1e-12:
                    continue
                ablated_previous = SymptomState(
                    gi={name: 0.0 for name in previous.symptoms.gi},
                    mh=dict(previous.symptoms.mh),
                )
                ablated_risk = self.estimate_do_risk(
                    current.food,
                    ablated_previous,
                    ContextFeatures(values=transition_context),
                    history=_ablate_gi_history(history),
                )
                target_mh_delta = _mh_burden(current.symptoms.mh) - _mh_burden(previous.symptoms.mh)
                predicted_mh_burden = risk.mh_burden if risk.mh_burden is not None else _mh_burden(risk.mh)
                predicted_ablated_burden = (
                    ablated_risk.mh_burden if ablated_risk.mh_burden is not None else _mh_burden(ablated_risk.mh)
                )
                losses.append(
                    direct_coupling_weight
                    * coupling_weight
                    * (predicted_mh_burden - predicted_ablated_burden - target_mh_delta) ** 2
                )
                for symptom, label in current.symptoms.mh.items():
                    target_delta = label - previous.symptoms.mh.get(symptom, 0.0)
                    losses.append(
                        conditional_mh_coupling_weight
                        * coupling_weight
                        * (risk.mh.get(symptom, 0.5) - ablated_risk.mh.get(symptom, 0.5) - target_delta) ** 2
                    )
        return _mean(losses)

    def _preference_candidate_state(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: Sequence[PatientObservation] | None,
    ) -> dict[str, object]:
        compounds = _stabilize_dict(food.compounds)
        base_context_values = _stabilize_dict(context.values) if context is not None else {}
        families = _stabilize_dict(self.parameters.family_exposures_from_compounds(compounds, self.knowledge_graph))
        pathway_values = (
            _stabilize_dict(self.knowledge_graph.pathway_activations_from_families(families))
            if self.component_config.use_pathway_features
            else {}
        )
        pathway_support = (
            _stabilize_dict(self.knowledge_graph.domain_support_from_pathways(pathway_values))
            if self.component_config.use_pathway_features
            else {}
        )
        effective_history = list(history or [])
        if (
            self.component_config.use_symptom_history
            and self.component_config.use_patient_warmup
            and not effective_history
        ):
            effective_history = [
                PatientObservation(
                    time_index=0,
                    food=FoodItem(food_id="history", name="history", compounds={}),
                    symptoms=previous_symptoms,
                    context=context or ContextFeatures(),
                )
            ]
        history_family_values = (
            _history_family_feature_values(
                effective_history,
                self.parameters,
                self.knowledge_graph,
                include_distributed_lags=self.component_config.use_distributed_lag_features,
                include_exposure_history=self.component_config.use_exposure_history,
                rolling_history_window=self.component_config.rolling_history_window,
            )
            if self.component_config.use_symptom_history
            else {}
        )
        gi_context_values = _compose_model_context(
            base_context_values,
            effective_history,
            pathway_support,
            history_family_values=history_family_values,
            use_context_variables=self.component_config.use_context_variables,
            use_symptom_history=self.component_config.use_symptom_history,
            use_pathway_features=self.component_config.use_pathway_features,
            use_latent_patient_state=self.component_config.patient_state_summaries_enabled(),
                use_short_symptom_history=self.component_config.use_short_symptom_history,
                use_time_features=self.component_config.use_time_features,
            target_domain="gi",
        )
        mh_context_values = _compose_model_context(
            base_context_values,
            effective_history,
            pathway_support,
            history_family_values=history_family_values,
            use_context_variables=self.component_config.use_context_variables,
            use_symptom_history=self.component_config.use_symptom_history,
            use_pathway_features=self.component_config.use_pathway_features,
            use_latent_patient_state=self.component_config.patient_state_summaries_enabled(),
                use_short_symptom_history=self.component_config.use_short_symptom_history,
                use_time_features=self.component_config.use_time_features,
            target_domain="mh",
        )
        cohort = _cohort_from_context(base_context_values)
        same_domain_gi = (
            previous_symptoms.gi
            if self.component_config.use_temporal_recurrence
            else {name: 0.0 for name in previous_symptoms.gi}
        )
        same_domain_mh = (
            previous_symptoms.mh
            if self.component_config.use_temporal_recurrence
            else {name: 0.0 for name in previous_symptoms.mh}
        )
        cross_domain_gi = _gi_coupling_state(previous_symptoms.gi) if self.component_config.gi_to_mh_enabled() else {"gi_burden": 0.0}
        cross_domain_mh = _mh_coupling_state(previous_symptoms.mh) if self.component_config.mh_to_gi_enabled() else {"mh_burden": 0.0}
        mediated_cross_domain_gi = (
            _cross_domain_mechanism_state("gi", previous_symptoms.gi, pathway_support)
            if self.component_config.gi_to_mh_enabled()
            else {"gi_burden_x_pathway_support_gi": 0.0, "gi_burden_x_pathway_support_mh": 0.0}
        )
        mediated_cross_domain_mh = (
            _cross_domain_mechanism_state("mh", previous_symptoms.mh, pathway_support)
            if self.component_config.mh_to_gi_enabled()
            else {"mh_burden_x_pathway_support_gi": 0.0, "mh_burden_x_pathway_support_mh": 0.0}
        )
        gi_linear, mh_linear, _gi_burden_linear, _mh_burden_linear = self._structural_logits(
            compounds,
            previous_symptoms,
            context,
            history=history,
        )
        gi_prob = {symptom: _sigmoid(value) for symptom, value in gi_linear.items()}
        mh_prob = {symptom: _sigmoid(value) for symptom, value in mh_linear.items()}
        return {
            "compounds": compounds,
            "families": families,
            "pathway_values": pathway_values,
            "gi_context_values": gi_context_values,
            "mh_context_values": mh_context_values,
            "cohort": cohort,
            "same_domain_gi": same_domain_gi,
            "same_domain_mh": same_domain_mh,
            "cross_domain_gi": cross_domain_gi,
            "cross_domain_mh": cross_domain_mh,
            "mediated_cross_domain_gi": mediated_cross_domain_gi,
            "mediated_cross_domain_mh": mediated_cross_domain_mh,
            "gi_prob": gi_prob,
            "mh_prob": mh_prob,
        }

    @staticmethod
    def _preference_objective_from_state(state: dict[str, object], alpha: float) -> float:
        gi_prob = dict(state["gi_prob"])
        mh_prob = dict(state["mh_prob"])
        gi_total = sum(gi_prob.values()) / max(len(gi_prob), 1)
        mh_total = sum(mh_prob.values()) / max(len(mh_prob), 1)
        return alpha * gi_total + (1.0 - alpha) * mh_total

    def _apply_preference_gradients(
        self,
        state: dict[str, object],
        gi_gradients: dict[str, float],
        mh_gradients: dict[str, float],
        priors: PatientParameters,
        *,
        learning_rate: float,
        prior_strength: float,
        pathway_prior_strength: float,
        pathway_learning_rate: float,
    ) -> None:
        compounds = dict(state["compounds"])
        families = dict(state["families"])
        pathway_values = dict(state["pathway_values"])
        gi_context_values = dict(state["gi_context_values"])
        mh_context_values = dict(state["mh_context_values"])
        cohort = str(state["cohort"])
        cohort_bias_enabled = self.component_config.use_cohort_offsets
        same_domain_gi = dict(state["same_domain_gi"])
        same_domain_mh = dict(state["same_domain_mh"])
        cross_domain_gi = dict(state["cross_domain_gi"])
        cross_domain_mh = dict(state["cross_domain_mh"])
        mediated_cross_domain_gi = dict(state["mediated_cross_domain_gi"])
        mediated_cross_domain_mh = dict(state["mediated_cross_domain_mh"])

        for symptom, gradient in gi_gradients.items():
            if symptom not in self.parameters.intercept_gi:
                continue
            self.parameters.intercept_gi[symptom] -= learning_rate * (
                gradient + prior_strength * (self.parameters.intercept_gi[symptom] - priors.intercept_gi[symptom])
            )
            if cohort_bias_enabled:
                self.parameters.cohort_head_gi[symptom][cohort] -= learning_rate * (
                    gradient + prior_strength * self.parameters.cohort_head_gi[symptom][cohort]
                )
            for compound, value in compounds.items():
                self.parameters.alpha_gi[symptom][compound] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.alpha_gi[symptom][compound] - priors.alpha_gi[symptom][compound])
                )
            for family, value in families.items():
                self.parameters.beta_gi[symptom][family] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.beta_gi[symptom][family] - priors.beta_gi[symptom][family])
                )
            for name, value in same_domain_gi.items():
                self.parameters.gamma[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.gamma[symptom][name] - priors.gamma[symptom][name])
                )
            for name, value in cross_domain_mh.items():
                self.parameters.psi[symptom].setdefault(name, 0.0)
                priors.psi.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.psi[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.psi[symptom][name] - priors.psi[symptom][name])
                )
            for name, value in mediated_cross_domain_mh.items():
                self.parameters.omega_gi[symptom].setdefault(name, 0.0)
                priors.omega_gi.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.omega_gi[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.omega_gi[symptom][name] - priors.omega_gi[symptom][name])
                )
            for name, value in gi_context_values.items():
                self.parameters.delta_gi[symptom].setdefault(name, 0.0)
                priors.delta_gi.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.delta_gi[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.delta_gi[symptom][name] - priors.delta_gi[symptom][name])
                )
            for name, value in pathway_values.items():
                self.parameters.eta_gi[symptom][name] -= pathway_learning_rate * (
                    gradient * value
                    + pathway_prior_strength * (self.parameters.eta_gi[symptom][name] - priors.eta_gi[symptom][name])
                )

        for symptom, gradient in mh_gradients.items():
            if symptom not in self.parameters.intercept_mh:
                continue
            self.parameters.intercept_mh[symptom] -= learning_rate * (
                gradient + prior_strength * (self.parameters.intercept_mh[symptom] - priors.intercept_mh[symptom])
            )
            if cohort_bias_enabled:
                self.parameters.cohort_head_mh[symptom][cohort] -= learning_rate * (
                    gradient + prior_strength * self.parameters.cohort_head_mh[symptom][cohort]
                )
            for compound, value in compounds.items():
                self.parameters.alpha_mh[symptom][compound] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.alpha_mh[symptom][compound] - priors.alpha_mh[symptom][compound])
                )
            for family, value in families.items():
                self.parameters.beta_mh[symptom][family] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.beta_mh[symptom][family] - priors.beta_mh[symptom][family])
                )
            for name, value in same_domain_mh.items():
                self.parameters.lambda_mh[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.lambda_mh[symptom][name] - priors.lambda_mh[symptom][name])
                )
            for name, value in cross_domain_gi.items():
                self.parameters.rho[symptom].setdefault(name, 0.0)
                priors.rho.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.rho[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.rho[symptom][name] - priors.rho[symptom][name])
                )
            for name, value in mediated_cross_domain_gi.items():
                self.parameters.omega_mh[symptom].setdefault(name, 0.0)
                priors.omega_mh.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.omega_mh[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.omega_mh[symptom][name] - priors.omega_mh[symptom][name])
                )
            for name, value in mh_context_values.items():
                self.parameters.delta_mh[symptom].setdefault(name, 0.0)
                priors.delta_mh.setdefault(symptom, {}).setdefault(name, 0.0)
                self.parameters.delta_mh[symptom][name] -= learning_rate * (
                    gradient * value
                    + prior_strength * (self.parameters.delta_mh[symptom][name] - priors.delta_mh[symptom][name])
                )
            for name, value in pathway_values.items():
                self.parameters.eta_mh[symptom][name] -= pathway_learning_rate * (
                    gradient * value
                    + pathway_prior_strength * (self.parameters.eta_mh[symptom][name] - priors.eta_mh[symptom][name])
                )

    def train_preference_epoch(
        self,
        preference_rows: list[tuple[FoodItem, FoodItem, SymptomState, ContextFeatures | None, Sequence[PatientObservation]]],
        priors: PatientParameters,
        *,
        learning_rate: float = 0.01,
        prior_strength: float = 0.02,
        alpha: float = 0.5,
        preference_weight: float = 1.0,
        pathway_prior_strength: float = 0.1,
        pathway_lr_scale: float = 0.25,
    ) -> None:
        if not preference_rows or preference_weight <= 0.0:
            return
        pathway_learning_rate = learning_rate * pathway_lr_scale
        for chosen_food, rejected_food, previous_symptoms, context, history in preference_rows:
            chosen_state = self._preference_candidate_state(chosen_food, previous_symptoms, context, history)
            rejected_state = self._preference_candidate_state(rejected_food, previous_symptoms, context, history)
            chosen_objective = self._preference_objective_from_state(chosen_state, alpha)
            rejected_objective = self._preference_objective_from_state(rejected_state, alpha)
            difference = chosen_objective - rejected_objective
            pair_gradient = preference_weight * _sigmoid(difference)

            gi_count = max(len(dict(chosen_state["gi_prob"])), 1)
            mh_count = max(len(dict(chosen_state["mh_prob"])), 1)
            chosen_gi_gradients = {
                symptom: pair_gradient * alpha / gi_count * probability * (1.0 - probability)
                for symptom, probability in dict(chosen_state["gi_prob"]).items()
            }
            chosen_mh_gradients = {
                symptom: pair_gradient * (1.0 - alpha) / mh_count * probability * (1.0 - probability)
                for symptom, probability in dict(chosen_state["mh_prob"]).items()
            }
            rejected_gi_gradients = {
                symptom: -pair_gradient * alpha / gi_count * probability * (1.0 - probability)
                for symptom, probability in dict(rejected_state["gi_prob"]).items()
            }
            rejected_mh_gradients = {
                symptom: -pair_gradient * (1.0 - alpha) / mh_count * probability * (1.0 - probability)
                for symptom, probability in dict(rejected_state["mh_prob"]).items()
            }
            self._apply_preference_gradients(
                chosen_state,
                chosen_gi_gradients,
                chosen_mh_gradients,
                priors,
                learning_rate=learning_rate,
                prior_strength=prior_strength,
                pathway_prior_strength=pathway_prior_strength,
                pathway_learning_rate=pathway_learning_rate,
            )
            self._apply_preference_gradients(
                rejected_state,
                rejected_gi_gradients,
                rejected_mh_gradients,
                priors,
                learning_rate=learning_rate,
                prior_strength=prior_strength,
                pathway_prior_strength=pathway_prior_strength,
                pathway_learning_rate=pathway_learning_rate,
            )
        self.parameters.l1_shrink_cross_domain(learning_rate * prior_strength)
        self.parameters.clip_cross_domain_coupling()

    def preference_loss(
        self,
        preference_rows: list[tuple[FoodItem, FoodItem, SymptomState, ContextFeatures | None, Sequence[PatientObservation]]],
        *,
        alpha: float = 0.5,
    ) -> float:
        losses: list[float] = []
        for chosen_food, rejected_food, previous_symptoms, context, history in preference_rows:
            chosen_state = self._preference_candidate_state(chosen_food, previous_symptoms, context, history)
            rejected_state = self._preference_candidate_state(rejected_food, previous_symptoms, context, history)
            difference = self._preference_objective_from_state(chosen_state, alpha) - self._preference_objective_from_state(
                rejected_state,
                alpha,
            )
            if difference > 0.0:
                losses.append(difference + log(1.0 + exp(-difference)))
            else:
                losses.append(log(1.0 + exp(difference)))
        return _mean(losses)

    def fit_meta_coupling_policy(
        self,
        validation: list[PatientTrajectory],
        *,
        directions: tuple[str, ...] = ("both", "gi_to_mh", "mh_to_gi", "none"),
    ) -> "JointSymptomRiskModel":
        rows: list[tuple[dict[str, float], str]] = []
        label_counts: dict[str, int] = {direction: 0 for direction in directions}
        for trajectory in validation:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for index, (previous, target) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
                context = ContextFeatures(values=_transition_context(previous, target))
                history = _HistoryWindow(ordered, index)
                losses: dict[str, float] = {}
                for direction in directions:
                    risk = self._with_coupling_direction(direction).predict_next_risk(
                        target.food,
                        previous.symptoms,
                        context,
                        history=history,
                    )
                    gi_prediction = risk.gi_burden if risk.gi_burden is not None else _symptom_burden(risk.gi)
                    mh_prediction = risk.mh_burden if risk.mh_burden is not None else _mh_burden(risk.mh)
                    gi_label = _symptom_burden(target.symptoms.gi)
                    mh_label = _mh_burden(target.symptoms.mh)
                    symptom_loss = sum(
                        _log_loss(label, risk.gi.get(symptom, 0.5))
                        for symptom, label in target.symptoms.gi.items()
                    )
                    symptom_loss += sum(
                        _log_loss(label, risk.mh.get(symptom, 0.5))
                        for symptom, label in target.symptoms.mh.items()
                    )
                    losses[direction] = symptom_loss + abs(gi_prediction - gi_label) + abs(mh_prediction - mh_label)
                best_direction = min(losses, key=losses.get)
                label_counts[best_direction] = label_counts.get(best_direction, 0) + 1
                rows.append(
                    (
                        self._meta_coupling_features(
                            target.food.compounds,
                            previous.symptoms,
                            context,
                            history,
                        ),
                        best_direction,
                    )
                )
        if not rows:
            return replace(
                self,
                component_config=replace(self.component_config, use_meta_coupling_policy=False),
                meta_coupling_policy=None,
            )
        feature_names = sorted({name for features, _label in rows for name in features})
        means = {
            name: sum(features.get(name, 0.0) for features, _label in rows) / len(rows)
            for name in feature_names
        }
        scales: dict[str, float] = {}
        for name in feature_names:
            variance = sum((features.get(name, 0.0) - means[name]) ** 2 for features, _label in rows) / len(rows)
            scales[name] = max(variance ** 0.5, 1.0)
        standardized = [
            (self._standardize_meta_features(features, means, scales), label)
            for features, label in rows
        ]
        centroids: dict[str, dict[str, float]] = {}
        for direction in directions:
            direction_rows = [features for features, label in standardized if label == direction]
            if not direction_rows:
                continue
            centroids[direction] = {
                name: sum(features.get(name, 0.0) for features in direction_rows) / len(direction_rows)
                for name in feature_names
            }
        default_direction = max(label_counts.items(), key=lambda item: item[1])[0]
        return replace(
            self,
            component_config=replace(self.component_config, use_meta_coupling_policy=True),
            meta_coupling_policy={
                "type": "nearest_centroid",
                "directions": list(directions),
                "feature_means": means,
                "feature_scales": scales,
                "centroids": centroids,
                "label_counts": label_counts,
                "default_direction": default_direction,
            },
        )

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parameters": self.parameters.to_dict(),
            "treatment_model": self.treatment_model.to_dict() if self.treatment_model is not None else None,
            "component_config": self.component_config.to_dict(),
           "meta_coupling_policy": self.meta_coupling_policy,
            "transformer_enabled": bool(self.component_config.use_learned_longitudinal_state and self.transformer_encoder is not None),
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
        component_config = ModelComponentConfig.from_dict(payload.get("component_config"))
        return cls(
            knowledge_graph=knowledge_graph,
            parameters=parameters,
            treatment_model=treatment_model,
            component_config=component_config,
           meta_coupling_policy=payload.get("meta_coupling_policy") if isinstance(payload.get("meta_coupling_policy"), dict) else None,
       )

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
            use_neutral_warmup=self.component_config.use_patient_warmup,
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
                    component_config=self.component_config,
                )
        return replace(self, parameters=adapted, treatment_model=self.treatment_model)
