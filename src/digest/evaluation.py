from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, log, sqrt
from random import Random

from .causal import SensitivityResult, r_sensitivity_analysis
from .model import (
    DEFAULT_COUPLING_DEADZONE,
    DEFAULT_COUPLING_HORIZON,
    JointSymptomRiskModel,
    ModelComponentConfig,
    PatientParameters,
    _transition_context,
)
from .recommender import DigestRecommender
from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState

SHORT_HORIZON_MH_ITEMS = (
    "sleep_disturbance",
    "fatigue",
    "appetite_change",
    "concentration_difficulty",
)
SOFT_LABEL_EVENT_THRESHOLD = 0.38
TEMPORAL_ACTION_FOLLOW_SIMILARITY_THRESHOLD = 0.99


def _allocate_split_counts(
    total: int,
    train_ratio: float,
    validation_ratio: float,
) -> tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0
    if total == 1:
        return 1, 0, 0

    test_ratio = max(0.0, 1.0 - train_ratio - validation_ratio)
    desired = {
        "train": max(train_ratio, 0.0) * total,
        "validation": max(validation_ratio, 0.0) * total,
        "test": test_ratio * total,
    }
    counts = {name: int(value) for name, value in desired.items()}
    remainder = total - sum(counts.values())
    priority = {"test": 0, "validation": 1, "train": 2}
    order = sorted(
        desired,
        key=lambda name: (desired[name] - counts[name], -priority[name]),
        reverse=True,
    )
    for name in order[:remainder]:
        counts[name] += 1

    minimums = {
        "train": 1,
        "validation": 1 if total >= 3 and validation_ratio > 0.0 else 0,
        "test": 1 if total >= 2 and test_ratio > 0.0 else 0,
    }
    for name, minimum in minimums.items():
        while counts[name] < minimum:
            donor = next(
                (
                    candidate
                    for candidate in ("train", "validation", "test")
                    if candidate != name and counts[candidate] > minimums[candidate]
                ),
                None,
            )
            if donor is None:
                break
            counts[donor] -= 1
            counts[name] += 1
    return counts["train"], counts["validation"], counts["test"]


def train_test_split_by_patient(
    trajectories: list[PatientTrajectory],
    train_ratio: float = 0.7,
    validation_ratio: float = 0.1,
    *,
    seed: int | None = None,
    stratify_outcomes: bool = False,
) -> tuple[list[PatientTrajectory], list[PatientTrajectory], list[PatientTrajectory]]:
    rng = Random(seed)
    train: list[PatientTrajectory] = []
    validation: list[PatientTrajectory] = []
    test: list[PatientTrajectory] = []
    split_names = ("train", "validation", "test")
    grouped: dict[str, dict[tuple[object, ...], list[PatientTrajectory]]] = {}
    for trajectory in trajectories:
        grouped.setdefault(_split_cohort_key(trajectory), {}).setdefault(
            _trajectory_stratification_key(trajectory) if stratify_outcomes else ("label_blind",),
            [],
        ).append(trajectory)

    for by_signature in grouped.values():
        cohort_total = sum(len(items) for items in by_signature.values())
        target_counts = dict(
            zip(
                split_names,
                _allocate_split_counts(cohort_total, train_ratio, validation_ratio),
                strict=True,
            )
        )
        assigned_counts = {name: 0 for name in split_names}
        split_items = {name: [] for name in split_names}
        groups = list(by_signature.values())
        if seed is not None:
            rng.shuffle(groups)
        groups.sort(key=len)
        for group in groups:
            shuffled = list(group)
            if seed is not None:
                rng.shuffle(shuffled)
            desired_group_counts = _stratified_group_split_counts(
                len(shuffled),
                train_ratio,
                validation_ratio,
                target_counts,
            )
            planned: list[str] = []
            for name in split_names:
                planned.extend([name] * desired_group_counts[name])
            if seed is not None:
                rng.shuffle(planned)
            planned.sort(key=lambda name: (assigned_counts[name] - target_counts[name], assigned_counts[name]))
            for trajectory, planned_name in zip(shuffled, planned, strict=False):
                if assigned_counts[planned_name] < target_counts[planned_name]:
                    chosen = planned_name
                else:
                    eligible = [
                        name
                        for name in split_names
                        if desired_group_counts[name] > 0 and assigned_counts[name] < target_counts[name]
                    ]
                    chosen = (
                        min(eligible, key=lambda name: (assigned_counts[name] / max(target_counts[name], 1), assigned_counts[name]))
                        if eligible
                        else planned_name
                    )
                split_items[chosen].append(trajectory)
                assigned_counts[chosen] += 1
        train.extend(split_items["train"])
        validation.extend(split_items["validation"])
        test.extend(split_items["test"])
    return train, validation, test


def _stratified_group_split_counts(
    total: int,
    train_ratio: float,
    validation_ratio: float,
    cohort_targets: dict[str, int],
) -> dict[str, int]:
    names = ("train", "validation", "test")
    counts = dict(zip(names, _allocate_split_counts(total, train_ratio, validation_ratio), strict=True))
    active = [name for name in names if cohort_targets.get(name, 0) > 0]
    if total >= len(active):
        for name in active:
            if counts[name] == 0:
                donor = max(
                    (candidate for candidate in names if candidate != name and counts[candidate] > 1),
                    key=lambda candidate: counts[candidate],
                    default=None,
                )
                if donor is not None:
                    counts[donor] -= 1
                    counts[name] += 1
    return counts


def _split_cohort_key(trajectory: PatientTrajectory) -> str:
    if trajectory.patient_id.startswith("flaredown::"):
        return "flaredown"
    if trajectory.patient_id.startswith("ibs_multi_omics::"):
        return "ibs_multi_omics"
    if trajectory.patient_id.startswith("ai4fooddb-temporal::"):
        return "ai4fooddb_temporal"
    if trajectory.patient_id.startswith("ai4fooddb::"):
        return "ai4fooddb"
    return "nhanes"


def _event_count(values: dict[str, float], threshold: float = SOFT_LABEL_EVENT_THRESHOLD) -> int:
    return sum(1 for value in values.values() if value >= threshold)


def _trajectory_stratification_key(trajectory: PatientTrajectory) -> tuple[object, ...]:
    observations = trajectory.observations
    previous = observations[0]
    target = observations[1] if len(observations) >= 2 else observations[-1]
    previous_context = previous.context.values
    target_context = target.context.values
    cohort_subtype = (
        "healthy"
        if max(previous_context.get("ibs_healthy", 0.0), target_context.get("ibs_healthy", 0.0)) > 0.5
        else "ibs_c"
        if max(previous_context.get("ibs_c", 0.0), target_context.get("ibs_c", 0.0)) > 0.5
        else "ibs_d"
        if max(previous_context.get("ibs_d", 0.0), target_context.get("ibs_d", 0.0)) > 0.5
        else "generic"
    )
    return (
        _split_cohort_key(trajectory),
        min(len(observations), 4),
        1 if _event_count(target.symptoms.mh) > 0 else 0,
        1 if previous_context.get("ibs_flare", 0.0) >= 0.5 or target_context.get("ibs_flare", 0.0) >= 0.5 else 0,
        cohort_subtype,
    )


def _brier(predictions: list[float], labels: list[float]) -> float:
    if not predictions:
        return 0.0
    return sum((pred - label) ** 2 for pred, label in zip(predictions, labels, strict=False)) / len(predictions)


def _ece(predictions: list[float], labels: list[float], bins: int = 10) -> float:
    if not predictions:
        return 0.0
    total = len(predictions)
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        bucket = [
            (pred, label)
            for pred, label in zip(predictions, labels, strict=False)
            if lower <= pred < upper or (bin_index == bins - 1 and pred == 1.0)
        ]
        if not bucket:
            continue
        confidence = sum(pred for pred, _ in bucket) / len(bucket)
        accuracy = sum(label for _, label in bucket) / len(bucket)
        error += len(bucket) / total * abs(confidence - accuracy)
    return error


def _rankdata(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(indexed):
        end = position
        while end + 1 < len(indexed) and indexed[end + 1][1] == indexed[position][1]:
            end += 1
        average_rank = (position + end + 2) / 2.0
        for idx in range(position, end + 1):
            ranks[indexed[idx][0]] = average_rank
        position = end + 1
    return ranks


def _spearman(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    rank_left = _rankdata(left)
    rank_right = _rankdata(right)
    mean_left = sum(rank_left) / len(rank_left)
    mean_right = sum(rank_right) / len(rank_right)
    cov = sum((a - mean_left) * (b - mean_right) for a, b in zip(rank_left, rank_right, strict=False))
    var_left = sum((a - mean_left) ** 2 for a in rank_left)
    var_right = sum((b - mean_right) ** 2 for b in rank_right)
    if var_left == 0 or var_right == 0:
        return 0.0
    return cov / sqrt(var_left * var_right)


def _auc(predictions: list[float], labels: list[float]) -> float:
    ranking_labels = _ranking_labels(labels)
    positives = [(pred, label) for pred, label in zip(predictions, ranking_labels, strict=False) if label == 1.0]
    negatives = [(pred, label) for pred, label in zip(predictions, ranking_labels, strict=False) if label == 0.0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = 0.0
    for pos_pred, _ in positives:
        for neg_pred, _ in negatives:
            total += 1.0
            if pos_pred > neg_pred:
                wins += 1.0
            elif pos_pred == neg_pred:
                wins += 0.5
    return wins / total if total else 0.5


def _average_precision(predictions: list[float], labels: list[float]) -> float:
    ranking_labels = _ranking_labels(labels)
    pairs = sorted(zip(predictions, ranking_labels, strict=False), key=lambda item: item[0], reverse=True)
    positives = sum(ranking_labels)
    if positives == 0:
        return 0.0
    true_positives = 0.0
    score = 0.0
    for index, (_pred, label) in enumerate(pairs, start=1):
        if label == 1.0:
            true_positives += 1.0
            score += true_positives / index
    return score / positives


def _rmse(predictions: list[float], labels: list[float]) -> float:
    if not predictions:
        return 0.0
    mse = sum((pred - label) ** 2 for pred, label in zip(predictions, labels, strict=False)) / len(predictions)
    return sqrt(mse)


def _mae(predictions: list[float], labels: list[float]) -> float:
    if not predictions:
        return 0.0
    return sum(abs(pred - label) for pred, label in zip(predictions, labels, strict=False)) / len(predictions)

def _regression_slope(predictions: list[float], labels: list[float]) -> float:
    if len(predictions) != len(labels) or len(predictions) < 2:
        return 0.0
    mean_prediction = sum(predictions) / len(predictions)
    mean_label = sum(labels) / len(labels)
    denominator = sum((value - mean_prediction) ** 2 for value in predictions)
    if denominator <= 1e-12:
        return 0.0
    numerator = sum(
        (pred - mean_prediction) * (label - mean_label)
        for pred, label in zip(predictions, labels, strict=False)
    )
    return numerator / denominator


def _ranking_labels(labels: list[float]) -> list[float]:
    if not labels:
        return []
    if all(label in (0.0, 1.0) for label in labels):
        return list(labels)
    return [1.0 if label >= SOFT_LABEL_EVENT_THRESHOLD else 0.0 for label in labels]


def _macro_metric(values_by_symptom: dict[str, tuple[list[float], list[float]]], fn, default: float) -> float:
    metrics = [
        fn(predictions, labels)
        for predictions, labels in values_by_symptom.values()
        if predictions and labels
    ]
    return sum(metrics) / len(metrics) if metrics else default


def _select_short_horizon_mh(values: dict[str, float]) -> dict[str, float]:
    selected = {
        name: values[name]
        for name in SHORT_HORIZON_MH_ITEMS
        if name in values
    }
    return selected or dict(values)


def _burden(values: dict[str, float]) -> float:
    return sum(values.values()) / max(len(values), 1)


@dataclass(slots=True, frozen=True)
class EvaluationSummary:
    method: str
    gi_auc: float
    mh_auc: float
    gi_pr: float
    mh_pr: float
    gi_brier: float
    mh_brier: float
    gi_ece: float
    mh_ece: float
    mh_short_horizon_burden_mae: float
    mh_short_horizon_burden_rmse: float
    mh_short_horizon_delta_mae: float
    mh_short_horizon_delta_rmse: float
    coupling_slope: float
    coupling_spearman: float
    coupling_transition_count: int
    coupling_usable_transition_count: int
    reverse_coupling_slope: float
    reverse_coupling_spearman: float
    reverse_coupling_transition_count: int
    reverse_coupling_usable_transition_count: int
    symptom_reduction_rate: float
    explicit_coupling_slope: float = 0.0
    explicit_coupling_spearman: float = 0.0
    explicit_coupling_transition_count: int = 0
    explicit_coupling_usable_transition_count: int = 0
    direct_gi_to_mh_coupling_slope: float = 0.0
    direct_gi_to_mh_coupling_spearman: float = 0.0
    direct_gi_to_mh_coupling_transition_count: int = 0
    direct_gi_to_mh_coupling_usable_transition_count: int = 0
    mediated_gi_to_mh_coupling_slope: float = 0.0
    mediated_gi_to_mh_coupling_spearman: float = 0.0
    mediated_gi_to_mh_coupling_transition_count: int = 0
    mediated_gi_to_mh_coupling_usable_transition_count: int = 0
    combined_explicit_gi_to_mh_coupling_slope: float = 0.0
    combined_explicit_gi_to_mh_coupling_spearman: float = 0.0
    combined_explicit_gi_to_mh_coupling_transition_count: int = 0
    combined_explicit_gi_to_mh_coupling_usable_transition_count: int = 0
    reverse_explicit_coupling_slope: float = 0.0
    reverse_explicit_coupling_spearman: float = 0.0
    reverse_explicit_coupling_transition_count: int = 0
    reverse_explicit_coupling_usable_transition_count: int = 0
    cross_domain_dependence_slope: float = 0.0
    cross_domain_dependence_spearman: float = 0.0
    cross_domain_dependence_transition_count: int = 0
    cross_domain_dependence_usable_transition_count: int = 0
    reverse_cross_domain_dependence_slope: float = 0.0
    reverse_cross_domain_dependence_spearman: float = 0.0
    reverse_cross_domain_dependence_transition_count: int = 0
    reverse_cross_domain_dependence_usable_transition_count: int = 0
    lagged_direction_coupling_slope: float = 0.0
    lagged_direction_coupling_spearman: float = 0.0
    lagged_direction_coupling_auc: float = 0.5
    lagged_direction_coupling_pr: float = 0.0
    lagged_direction_coupling_transition_count: int = 0
    lagged_direction_coupling_usable_transition_count: int = 0
    gi_burden_mae: float = 0.0
    gi_burden_rmse: float = 0.0
    gi_burden_delta_mae: float = 0.0
    gi_burden_delta_rmse: float = 0.0


@dataclass(slots=True, frozen=True)
class OffPolicyEvaluationSummary:
    direct_method_cost: float
    ips_cost: float
    self_normalized_ips_cost: float
    doubly_robust_cost: float
    effective_sample_size: float
    num_trajectories: int


@dataclass(slots=True, frozen=True)
class RecommendationOutcomeSummary:
    joint_symptom_reduction_rate: float
    gi_symptom_reduction_rate: float
    mh_symptom_reduction_rate: float
    followed_mean_joint_burden: float
    ignored_mean_joint_burden: float
    followed_mean_gi_burden: float
    ignored_mean_gi_burden: float
    followed_mean_mh_burden: float
    ignored_mean_mh_burden: float
    ipw_joint_symptom_reduction_rate: float
    ipw_gi_symptom_reduction_rate: float
    ipw_mh_symptom_reduction_rate: float
    mean_follow_propensity: float
    followed_count: int
    ignored_count: int


@dataclass(slots=True, frozen=True)
class RecommendationOutcomeRecord:
    joint_burden: float
    gi_burden: float
    mh_burden: float
    followed: bool
    propensity: float


@dataclass(slots=True, frozen=True)
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float


@dataclass(slots=True, frozen=True)
class PairedTestResult:
    statistic: float
    p_value: float
    n_pairs: int


@dataclass(slots=True, frozen=True)
class RobustnessRunSummary:
    scenario: str
    seed: int
    proxy_threshold: float
    label_variant: str
    context_dropout_rate: float
    symptom_noise_rate: float
    train_size: int
    validation_size: int
    test_size: int
    evaluation: EvaluationSummary


@dataclass(slots=True, frozen=True)
class RobustnessAggregateSummary:
    scenario: str
    runs: int
    gi_auc_mean: float
    gi_auc_min: float
    gi_auc_max: float
    mh_auc_mean: float
    mh_auc_min: float
    mh_auc_max: float
    gi_pr_mean: float
    mh_pr_mean: float


@dataclass(slots=True, frozen=True)
class PropensityModel:
    weights: dict[str, float]
    means: dict[str, float]
    scales: dict[str, float]


def _iter_evaluation_transitions(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
):
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        if len(ordered) < 2:
            continue
        for index, (previous, target) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            working_model = model
            if adapt_patients and hasattr(model, "adapt_to_patient"):
                cache_key = (trajectory.patient_id, index)
                if adaptation_cache is not None and cache_key in adaptation_cache:
                    working_model = adaptation_cache[cache_key]
                else:
                    working_model = model.adapt_to_patient(
                        PatientTrajectory(patient_id=trajectory.patient_id, observations=ordered[:index])
                    )
                    if adaptation_cache is not None:
                        adaptation_cache[cache_key] = working_model
            yield trajectory, previous, target, ordered[:index], working_model


def _predict_transition_risk(model, previous, target, history, patient_id: str | None = None):
    context_values = _transition_context(previous, target)
    if patient_id is not None:
        context_values[f"patient_id::{patient_id}"] = 1.0
    transition_context = ContextFeatures(values=context_values)
    try:
        return model.predict_next_risk(
            target.food,
            previous.symptoms,
            transition_context,
            history=history,
        )
    except TypeError:
        return model.predict_next_risk(target.food, previous.symptoms, transition_context)


def _ablate_gi_history(history: list[PatientObservation]) -> list[PatientObservation]:
    return [
        replace(
            observation,
            symptoms=SymptomState(
                gi={name: 0.0 for name in observation.symptoms.gi},
                mh=dict(observation.symptoms.mh),
            ),
        )
        for observation in history
    ]


def _ablate_mh_history(history: list[PatientObservation]) -> list[PatientObservation]:
    return [
        replace(
            observation,
            symptoms=SymptomState(
                gi=dict(observation.symptoms.gi),
                mh={name: 0.0 for name in observation.symptoms.mh},
            ),
        )
        for observation in history
    ]


def _family_cosine(food: FoodItem, other: FoodItem, knowledge_graph) -> float:
    left = knowledge_graph.family_exposures(food)
    right = knowledge_graph.family_exposures(other)
    if not left or not right:
        return 1.0 if food.food_id == other.food_id else 0.0
    overlap = set(left).intersection(right)
    if not overlap:
        return 0.0
    dot = sum(left[key] * right[key] for key in overlap)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    return dot / max(left_norm * right_norm, 1e-9)


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    overlap = set(left).intersection(right)
    if not overlap:
        return 1.0 if left == right and left else 0.0
    dot = sum(left[key] * right[key] for key in overlap)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    return dot / max(left_norm * right_norm, 1e-9)


def _food_similarity(food: FoodItem, other: FoodItem, knowledge_graph) -> float:
    left_families = knowledge_graph.family_exposures(food)
    right_families = knowledge_graph.family_exposures(other)
    if left_families and right_families:
        return _cosine_similarity(left_families, right_families)
    if food.compounds and other.compounds:
        return _cosine_similarity(food.compounds, other.compounds)
    return 1.0 if food.food_id == other.food_id else 0.0


def _uses_temporal_action_space(trajectories: list[PatientTrajectory]) -> bool:
    return bool(trajectories) and all(
        trajectory.patient_id.startswith("ai4fooddb-temporal::")
        for trajectory in trajectories
    )


def _observed_food_library(trajectories: list[PatientTrajectory]) -> list[FoodItem]:
    foods: dict[str, FoodItem] = {}
    for trajectory in trajectories:
        for observation in trajectory.observations:
            foods.setdefault(observation.food.food_id, observation.food)
    return list(foods.values())


def _candidate_foods_for_context(
    anchor_food: FoodItem,
    knowledge_graph,
    food_library: list[FoodItem],
    *,
    limit: int = 12,
) -> list[FoodItem]:
    ranked_candidates: list[tuple[float, FoodItem]] = []
    for food in food_library:
        if food.food_id == anchor_food.food_id:
            continue
        ranked_candidates.append((_food_similarity(anchor_food, food, knowledge_graph), food))
    ranked_candidates.sort(key=lambda item: item[0], reverse=True)
    unique: dict[str, FoodItem] = {}
    for _score, food in ranked_candidates:
        unique.setdefault(food.food_id, food)
        if len(unique) >= limit:
            break
    return list(unique.values()) or food_library[:limit] or [anchor_food]


def _softmax_probabilities(logits: dict[str, float], temperature: float = 0.1) -> dict[str, float]:
    if not logits:
        return {}
    scaled = {key: value / max(temperature, 1e-6) for key, value in logits.items()}
    shift = max(scaled.values())
    weights = {key: (2.718281828459045 ** (value - shift)) for key, value in scaled.items()}
    total = sum(weights.values())
    return {key: value / max(total, 1e-12) for key, value in weights.items()}


def _stable_sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + exp(-value))
    positive = exp(value)
    return positive / (1.0 + positive)


def _feature_vector(previous, target, knowledge_graph) -> dict[str, float]:
    gi_burden = sum(previous.symptoms.gi.values()) / max(len(previous.symptoms.gi), 1)
    mh_burden = sum(previous.symptoms.mh.values()) / max(len(previous.symptoms.mh), 1)
    target_similarity = _family_cosine(previous.food, target.food, knowledge_graph)
    features = {
        "bias": 1.0,
        "previous_gi_burden": gi_burden,
        "previous_mh_burden": mh_burden,
        "previous_joint_burden": gi_burden + mh_burden,
        "observed_food_similarity": target_similarity,
        "time_gap_days": float(max(target.time_index - previous.time_index, 0)),
        "previous_food_family_count": float(len(knowledge_graph.family_exposures(previous.food))),
        "target_food_family_count": float(len(knowledge_graph.family_exposures(target.food))),
    }
    features.update(previous.context.values)
    return features


def _standardize_features(
    features: dict[str, float],
    means: dict[str, float],
    scales: dict[str, float],
) -> dict[str, float]:
    standardized = {"bias": 1.0}
    for name, value in features.items():
        if name == "bias":
            continue
        standardized[name] = (value - means.get(name, 0.0)) / max(scales.get(name, 1.0), 1e-6)
    return standardized


def _fit_logistic_propensity(
    rows: list[tuple[dict[str, float], float]],
    *,
    epochs: int = 200,
    learning_rate: float = 0.05,
    l2_strength: float = 0.01,
) -> PropensityModel:
    if not rows:
        return PropensityModel(weights={"bias": 0.0}, means={}, scales={})
    feature_names = sorted({name for features, _label in rows for name in features if name != "bias"})
    means = {
        name: sum(features.get(name, 0.0) for features, _label in rows) / len(rows)
        for name in feature_names
    }
    scales = {}
    for name in feature_names:
        variance = sum((features.get(name, 0.0) - means[name]) ** 2 for features, _label in rows) / len(rows)
        scales[name] = max(variance ** 0.5, 1.0)
    standardized_rows = [(_standardize_features(features, means, scales), label) for features, label in rows]
    positive_rate = sum(label for _features, label in rows) / len(rows)
    bounded_rate = min(max(positive_rate, 1e-3), 1.0 - 1e-3)
    weights: dict[str, float] = {"bias": log(bounded_rate / (1.0 - bounded_rate))}
    positive_weight = 0.5 / max(positive_rate, 1e-3)
    negative_weight = 0.5 / max(1.0 - positive_rate, 1e-3)
    for _ in range(epochs):
        gradient: dict[str, float] = {}
        for features, label in standardized_rows:
            linear = sum(weights.get(name, 0.0) * value for name, value in features.items())
            prediction = _stable_sigmoid(linear)
            sample_weight = positive_weight if label >= 0.5 else negative_weight
            error = sample_weight * (prediction - label)
            for name, value in features.items():
                gradient[name] = gradient.get(name, 0.0) + error * value
        scale = 1.0 / len(standardized_rows)
        for name, value in gradient.items():
            penalty = 0.0 if name == "bias" else l2_strength * weights.get(name, 0.0)
            weights[name] = weights.get(name, 0.0) - learning_rate * (scale * value + penalty)
    return PropensityModel(weights=weights, means=means, scales=scales)


def _predict_logistic(model: PropensityModel, features: dict[str, float]) -> float:
    standardized = _standardize_features(features, model.means, model.scales)
    linear = sum(model.weights.get(name, 0.0) * value for name, value in standardized.items())
    return _stable_sigmoid(linear)


def _weighted_mean(pairs: list[tuple[float, float]]) -> float:
    if not pairs:
        return 0.0
    numerator = sum(weight * value for weight, value in pairs)
    denominator = sum(weight for weight, _value in pairs)
    return numerator / max(denominator, 1e-12)


def _nearest_propensity_differences(records: list[RecommendationOutcomeRecord]) -> list[float]:
    followed = sorted((record for record in records if record.followed), key=lambda item: item.propensity)
    ignored = sorted((record for record in records if not record.followed), key=lambda item: item.propensity)
    if not followed or not ignored:
        return []
    differences: list[float] = []
    for record in followed:
        match = min(ignored, key=lambda candidate: abs(candidate.propensity - record.propensity))
        differences.append(match.joint_burden - record.joint_burden)
    return differences


def _observed_burden(trajectory: PatientTrajectory) -> float | None:
    if len(trajectory.observations) < 2:
        return None
    target = trajectory.observations[1]
    return sum(target.symptoms.gi.values()) + sum(target.symptoms.mh.values())


def _temporal_observed_cost(
    previous,
    target,
    recommender: DigestRecommender,
) -> float:
    scored = recommender.score_candidate(
        target.food,
        previous.symptoms,
        previous.context,
        history=[previous],
    )
    return scored.objective


def _matched_action_id(target_food: FoodItem, candidates: list[FoodItem], knowledge_graph) -> str | None:
    if not candidates:
        return None
    return max(candidates, key=lambda food: _food_similarity(target_food, food, knowledge_graph)).food_id


def _ensure_candidate_foods(candidates: list[FoodItem], *foods: FoodItem) -> list[FoodItem]:
    merged = {food.food_id: food for food in candidates}
    for food in foods:
        merged.setdefault(food.food_id, food)
    return list(merged.values())


def evaluate_recommendation_policy_offline(
    trajectories: list[PatientTrajectory],
    model,
    *,
    behavior_trajectories: list[PatientTrajectory],
    food_library: list[FoodItem],
    candidate_limit: int = 12,
    behavior_smoothing: float = 0.5,
    target_temperature: float = 0.1,
    adapt_patients: bool = False,
) -> OffPolicyEvaluationSummary:
    knowledge_graph = model.knowledge_graph
    temporal_action_space = _uses_temporal_action_space(behavior_trajectories)
    action_food_library = (
        _observed_food_library(behavior_trajectories)
        if temporal_action_space
        else food_library
    )
    dm_terms: list[float] = []
    ips_weighted_costs: list[float] = []
    dr_terms: list[float] = []
    importance_weights: list[float] = []

    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
    ):
        candidates = _ensure_candidate_foods(
            _candidate_foods_for_context(previous.food, knowledge_graph, action_food_library, limit=candidate_limit),
            previous.food,
            target.food,
        )
        if not candidates:
            continue
        logged_action_id = target.food.food_id

        recommender = DigestRecommender(model=working_model)
        scores = [
            recommender.score_candidate(food, previous.symptoms, previous.context, history=[previous])
            for food in candidates
        ]
        action_costs = {
            score.food.food_id: (score.objective if temporal_action_space else sum(score.risk.aggregate()))
            for score in scores
        }
        target_policy = _softmax_probabilities(
            {score.food.food_id: -score.objective for score in scores},
            temperature=target_temperature,
        )
        q_pi = sum(target_policy.get(action_id, 0.0) * cost for action_id, cost in action_costs.items())
        logged_cost = action_costs.get(logged_action_id, q_pi)

        behavior_distribution = working_model.observational_food_distribution(
            candidates,
            previous.symptoms,
            previous.context,
            history=history,
        )
        smoothed_uniform = 1.0 / max(len(candidates), 1)
        behavior_probability = (
            (1.0 - behavior_smoothing) * behavior_distribution.get(logged_action_id, 0.0)
            + behavior_smoothing * smoothed_uniform
        )
        target_probability = target_policy.get(logged_action_id, 0.0)
        weight = target_probability / max(behavior_probability, 1e-12)

        observed_cost = (
            _temporal_observed_cost(previous, target, recommender)
            if temporal_action_space
            else _observed_burden(trajectory)
        )
        if observed_cost is None:
            continue

        dm_terms.append(q_pi)
        ips_weighted_costs.append(weight * observed_cost)
        dr_terms.append(q_pi + weight * (observed_cost - logged_cost))
        importance_weights.append(weight)

    if not dm_terms:
        return OffPolicyEvaluationSummary(
            direct_method_cost=0.0,
            ips_cost=0.0,
            self_normalized_ips_cost=0.0,
            doubly_robust_cost=0.0,
            effective_sample_size=0.0,
            num_trajectories=0,
        )

    total_weight = sum(importance_weights)
    total_weight_sq = sum(weight * weight for weight in importance_weights)
    effective_sample_size = (total_weight * total_weight) / max(total_weight_sq, 1e-12)
    return OffPolicyEvaluationSummary(
        direct_method_cost=sum(dm_terms) / len(dm_terms),
        ips_cost=sum(ips_weighted_costs) / len(ips_weighted_costs),
        self_normalized_ips_cost=sum(ips_weighted_costs) / max(total_weight, 1e-12),
        doubly_robust_cost=sum(dr_terms) / len(dr_terms),
        effective_sample_size=effective_sample_size,
        num_trajectories=len(dm_terms),
    )


def evaluate_recommendation_outcomes(
    trajectories: list[PatientTrajectory],
    model,
    *,
    food_library: list[FoodItem],
    candidate_limit: int = 12,
    follow_similarity_threshold: float = 0.95,
    adapt_patients: bool = False,
) -> tuple[RecommendationOutcomeSummary, list[SensitivityResult]]:
    records: list[RecommendationOutcomeRecord] = []
    propensity_rows: list[tuple[dict[str, float], float]] = []
    action_food_library = _observed_food_library(trajectories) if _uses_temporal_action_space(trajectories) else food_library
    follow_similarity_threshold = (
        TEMPORAL_ACTION_FOLLOW_SIMILARITY_THRESHOLD
        if _uses_temporal_action_space(trajectories)
        else follow_similarity_threshold
    )

    staged: list[tuple[dict[str, float], float, float, float, bool]] = []
    estimated_joint_improvements: list[float] = []
    estimated_gi_improvements: list[float] = []
    estimated_mh_improvements: list[float] = []
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
    ):
        candidates = _ensure_candidate_foods(
            _candidate_foods_for_context(
                previous.food,
                working_model.knowledge_graph,
                action_food_library,
                limit=candidate_limit,
            ),
            previous.food,
            target.food,
        )
        recommender = DigestRecommender(model=working_model)
        recommendation = recommender.recommend(candidates, previous.symptoms, previous.context, history=history)
        followed = _food_similarity(recommendation.chosen_food, target.food, working_model.knowledge_graph) >= follow_similarity_threshold
        gi_burden = sum(target.symptoms.gi.values())
        mh_burden = sum(target.symptoms.mh.values())
        joint_burden = gi_burden + mh_burden
        recommended_score = next(
            (
                score
                for score in recommendation.ranked_candidates
                if score.food.food_id == recommendation.chosen_food.food_id
            ),
            recommendation.ranked_candidates[0],
        )
        logged_score = recommender.score_candidate(
            target.food,
            previous.symptoms,
            previous.context,
            history=history,
        )
        estimated_joint_improvements.append(sum(logged_score.risk.aggregate()) - sum(recommended_score.risk.aggregate()))
        estimated_gi_improvements.append(logged_score.risk.aggregate()[0] - recommended_score.risk.aggregate()[0])
        estimated_mh_improvements.append(logged_score.risk.aggregate()[1] - recommended_score.risk.aggregate()[1])
        features = _feature_vector(previous, target, working_model.knowledge_graph)
        propensity_rows.append((features, 1.0 if followed else 0.0))
        staged.append((features, joint_burden, gi_burden, mh_burden, followed))

    if not staged:
        empty = RecommendationOutcomeSummary(
            joint_symptom_reduction_rate=0.0,
            gi_symptom_reduction_rate=0.0,
            mh_symptom_reduction_rate=0.0,
            followed_mean_joint_burden=0.0,
            ignored_mean_joint_burden=0.0,
            followed_mean_gi_burden=0.0,
            ignored_mean_gi_burden=0.0,
            followed_mean_mh_burden=0.0,
            ignored_mean_mh_burden=0.0,
            ipw_joint_symptom_reduction_rate=0.0,
            ipw_gi_symptom_reduction_rate=0.0,
            ipw_mh_symptom_reduction_rate=0.0,
            mean_follow_propensity=0.0,
            followed_count=0,
            ignored_count=0,
        )
        return empty, r_sensitivity_analysis([])

    propensity_model = _fit_logistic_propensity(propensity_rows)
    followed_joint: list[float] = []
    ignored_joint: list[float] = []
    followed_gi: list[float] = []
    ignored_gi: list[float] = []
    followed_mh: list[float] = []
    ignored_mh: list[float] = []
    ipw_followed_joint: list[tuple[float, float]] = []
    ipw_ignored_joint: list[tuple[float, float]] = []
    ipw_followed_gi: list[tuple[float, float]] = []
    ipw_ignored_gi: list[tuple[float, float]] = []
    ipw_followed_mh: list[tuple[float, float]] = []
    ipw_ignored_mh: list[tuple[float, float]] = []
    propensity_values: list[float] = []

    for features, joint_burden, gi_burden, mh_burden, followed in staged:
        propensity = min(max(_predict_logistic(propensity_model, features), 1e-2), 1.0 - 1e-2)
        propensity_values.append(propensity)
        records.append(
            RecommendationOutcomeRecord(
                joint_burden=joint_burden,
                gi_burden=gi_burden,
                mh_burden=mh_burden,
                followed=followed,
                propensity=propensity,
            )
        )
        if followed:
            followed_joint.append(joint_burden)
            followed_gi.append(gi_burden)
            followed_mh.append(mh_burden)
            ipw_followed_joint.append((1.0 / propensity, joint_burden))
            ipw_followed_gi.append((1.0 / propensity, gi_burden))
            ipw_followed_mh.append((1.0 / propensity, mh_burden))
        else:
            ignored_joint.append(joint_burden)
            ignored_gi.append(gi_burden)
            ignored_mh.append(mh_burden)
            ipw_ignored_joint.append((1.0 / (1.0 - propensity), joint_burden))
            ipw_ignored_gi.append((1.0 / (1.0 - propensity), gi_burden))
            ipw_ignored_mh.append((1.0 / (1.0 - propensity), mh_burden))

    followed_mean_joint = sum(followed_joint) / len(followed_joint) if followed_joint else 0.0
    ignored_mean_joint = sum(ignored_joint) / len(ignored_joint) if ignored_joint else 0.0
    followed_mean_gi = sum(followed_gi) / len(followed_gi) if followed_gi else 0.0
    ignored_mean_gi = sum(ignored_gi) / len(ignored_gi) if ignored_gi else 0.0
    followed_mean_mh = sum(followed_mh) / len(followed_mh) if followed_mh else 0.0
    ignored_mean_mh = sum(ignored_mh) / len(ignored_mh) if ignored_mh else 0.0

    summary = RecommendationOutcomeSummary(
        joint_symptom_reduction_rate=sum(estimated_joint_improvements) / len(estimated_joint_improvements),
        gi_symptom_reduction_rate=sum(estimated_gi_improvements) / len(estimated_gi_improvements),
        mh_symptom_reduction_rate=sum(estimated_mh_improvements) / len(estimated_mh_improvements),
        followed_mean_joint_burden=followed_mean_joint,
        ignored_mean_joint_burden=ignored_mean_joint,
        followed_mean_gi_burden=followed_mean_gi,
        ignored_mean_gi_burden=ignored_mean_gi,
        followed_mean_mh_burden=followed_mean_mh,
        ignored_mean_mh_burden=ignored_mean_mh,
        ipw_joint_symptom_reduction_rate=_weighted_mean(ipw_ignored_joint) - _weighted_mean(ipw_followed_joint),
        ipw_gi_symptom_reduction_rate=_weighted_mean(ipw_ignored_gi) - _weighted_mean(ipw_followed_gi),
        ipw_mh_symptom_reduction_rate=_weighted_mean(ipw_ignored_mh) - _weighted_mean(ipw_followed_mh),
        mean_follow_propensity=sum(propensity_values) / len(propensity_values),
        followed_count=len(followed_joint),
        ignored_count=len(ignored_joint),
    )
    return summary, r_sensitivity_analysis(_nearest_propensity_differences(records))


def _patient_level_scores(
    trajectory: PatientTrajectory,
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
) -> dict[str, float] | None:
    transition_scores: list[dict[str, float]] = []
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        [trajectory],
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
        gi_predictions = [risk.gi.get(symptom, 0.0) for symptom in target.symptoms.gi]
        gi_labels = list(target.symptoms.gi.values())
        mh_predictions = [risk.mh.get(symptom, 0.0) for symptom in target.symptoms.mh]
        mh_labels = list(target.symptoms.mh.values())
        predicted_gi_burden = risk.gi_burden if risk.gi_burden is not None else _burden(risk.gi)
        observed_gi_burden = _burden(target.symptoms.gi)
        previous_gi_burden = _burden(previous.symptoms.gi)
        predicted_gi_delta = predicted_gi_burden - previous_gi_burden
        observed_gi_delta = observed_gi_burden - previous_gi_burden
        target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
        previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
        predicted_short_horizon_mh = {
            symptom: risk.mh.get(symptom, 0.0)
            for symptom in target_short_horizon_mh
        }
        predicted_mh_burden = risk.mh_burden if risk.mh_burden is not None else _burden(predicted_short_horizon_mh)
        observed_mh_burden = _burden(target_short_horizon_mh)
        previous_mh_burden = _burden(previous_short_horizon_mh)
        predicted_mh_delta = predicted_mh_burden - previous_mh_burden
        observed_mh_delta = observed_mh_burden - previous_mh_burden
        coupled_predictions = list(risk.mh.values())
        coupled_observations = list(target.symptoms.mh.values())
        mean_prediction = sum(coupled_predictions) / len(coupled_predictions) if coupled_predictions else 0.0
        mean_observation = sum(coupled_observations) / len(coupled_observations) if coupled_observations else 0.0
        slope_denominator = sum((value - mean_prediction) ** 2 for value in coupled_predictions)
        slope_numerator = sum(
            (pred - mean_prediction) * (obs - mean_observation)
            for pred, obs in zip(coupled_predictions, coupled_observations, strict=False)
        )
        transition_scores.append(
            {
                "gi_auc": _auc(gi_predictions, gi_labels),
                "mh_auc": _auc(mh_predictions, mh_labels),
                "gi_pr": _average_precision(gi_predictions, gi_labels),
                "mh_pr": _average_precision(mh_predictions, mh_labels),
                "gi_brier": _brier(gi_predictions, gi_labels),
                "mh_brier": _brier(mh_predictions, mh_labels),
                "gi_ece": _ece(gi_predictions, gi_labels),
                "mh_ece": _ece(mh_predictions, mh_labels),
                "gi_burden_mae": abs(predicted_gi_burden - observed_gi_burden),
                "gi_burden_rmse": _rmse([predicted_gi_burden], [observed_gi_burden]),
                "gi_burden_delta_mae": abs(predicted_gi_delta - observed_gi_delta),
                "gi_burden_delta_rmse": _rmse([predicted_gi_delta], [observed_gi_delta]),
                "mh_short_horizon_burden_mae": abs(predicted_mh_burden - observed_mh_burden),
                "mh_short_horizon_burden_rmse": _rmse([predicted_mh_burden], [observed_mh_burden]),
                "mh_short_horizon_delta_mae": abs(predicted_mh_delta - observed_mh_delta),
                "mh_short_horizon_delta_rmse": _rmse([predicted_mh_delta], [observed_mh_delta]),
                "coupling_slope": (slope_numerator / slope_denominator if slope_denominator > 1e-12 else 0.0),
                "coupling_spearman": _spearman(coupled_predictions, coupled_observations),
                "symptom_reduction_rate": (
                    sum(previous.symptoms.gi.values()) + sum(previous.symptoms.mh.values())
                    - sum(target.symptoms.gi.values()) - sum(target.symptoms.mh.values())
                ),
            }
        )
    if not transition_scores:
        return None
    return {
        key: sum(score[key] for score in transition_scores) / len(transition_scores)
        for key in transition_scores[0]
    }


def _population_level_predictions(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
) -> dict[str, list[float]]:
    pooled = {
        "gi_predictions": [],
        "gi_labels": [],
        "mh_predictions": [],
        "mh_labels": [],
        "predicted_mh_delta": [],
        "observed_mh_delta": [],
    }
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
        pooled["gi_predictions"].extend(risk.gi.get(symptom, 0.0) for symptom in target.symptoms.gi)
        pooled["gi_labels"].extend(target.symptoms.gi.values())
        pooled["mh_predictions"].extend(risk.mh.get(symptom, 0.0) for symptom in target.symptoms.mh)
        pooled["mh_labels"].extend(target.symptoms.mh.values())
        target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
        previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
        predicted_short_horizon_mh = {
            symptom: risk.mh.get(symptom, 0.0)
            for symptom in target_short_horizon_mh
        }
        predicted_mh_burden = risk.mh_burden if risk.mh_burden is not None else _burden(predicted_short_horizon_mh)
        observed_mh_burden = _burden(target_short_horizon_mh)
        previous_mh_burden = _burden(previous_short_horizon_mh)
        pooled["predicted_mh_delta"].append(predicted_mh_burden - previous_mh_burden)
        pooled["observed_mh_delta"].append(observed_mh_burden - previous_mh_burden)
    return pooled


def _macro_domain_predictions(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
) -> dict[str, dict[str, tuple[list[float], list[float]]]]:
    gi_by_symptom: dict[str, tuple[list[float], list[float]]] = {}
    mh_by_symptom: dict[str, tuple[list[float], list[float]]] = {}
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
        for symptom, label in target.symptoms.gi.items():
            predictions, labels = gi_by_symptom.setdefault(symptom, ([], []))
            predictions.append(risk.gi.get(symptom, 0.0))
            labels.append(label)
        for symptom, label in target.symptoms.mh.items():
            predictions, labels = mh_by_symptom.setdefault(symptom, ([], []))
            predictions.append(risk.mh.get(symptom, 0.0))
            labels.append(label)
    return {"gi": gi_by_symptom, "mh": mh_by_symptom}


def _coupling_pair_metrics(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
    direction: str = "gi_to_mh",
) -> tuple[float, float, int, int]:
    transition_predictions: list[float] = []
    transition_observations: list[float] = []
    transition_count = 0
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        transition_count += 1
        transition_context = ContextFeatures(values=_transition_context(previous, target))
        if direction == "mh_to_gi":
            if _burden(previous.symptoms.mh) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
            predicted_base_burden = _burden(base_risk.gi)
            observed_target_burden = _burden(target.symptoms.gi)
            observed_previous_burden = _burden(previous.symptoms.gi)
            ablated_previous = SymptomState(
                gi=dict(previous.symptoms.gi),
                mh={name: 0.0 for name in previous.symptoms.mh},
            )
            ablated_history = _ablate_mh_history(history)
        else:
            if _burden(previous.symptoms.gi) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
            target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
            previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
            predicted_short_horizon_mh = {
                symptom: base_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_base_burden = (
                base_risk.mh_burden
                if base_risk.mh_burden is not None
                else _burden(predicted_short_horizon_mh)
            )
            observed_target_burden = _burden(target_short_horizon_mh)
            observed_previous_burden = _burden(previous_short_horizon_mh)
            ablated_previous = SymptomState(
                gi={name: 0.0 for name in previous.symptoms.gi},
                mh=dict(previous.symptoms.mh),
            )
            ablated_history = _ablate_gi_history(history)
        try:
            ablated_risk = working_model.predict_next_risk(
                target.food,
                ablated_previous,
                transition_context,
                history=ablated_history,
            )
        except TypeError:
            ablated_risk = working_model.predict_next_risk(target.food, ablated_previous, transition_context)
        if direction == "mh_to_gi":
            predicted_ablated_burden = _burden(ablated_risk.gi)
        else:
            ablated_short_horizon_mh = {
                symptom: ablated_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_ablated_burden = (
                ablated_risk.mh_burden
                if ablated_risk.mh_burden is not None
                else _burden(ablated_short_horizon_mh)
            )
        transition_predictions.append(predicted_base_burden - predicted_ablated_burden)
        # Keep the observed burden change signed: improvements are evidence against
        # the predicted cross-domain coupling effect and should remain in the metric.
        transition_observations.append(observed_target_burden - observed_previous_burden)
    if len(transition_predictions) < 2:
        return 0.0, 0.0, transition_count, len(transition_predictions)
    return (
        _regression_slope(transition_predictions, transition_observations),
        _spearman(transition_predictions, transition_observations),
        transition_count,
        len(transition_predictions),
    )


def _explicit_coupling_ablated_model(model, *, direction: str, mode: str = "combined"):
    if not isinstance(model, JointSymptomRiskModel):
        return None
    params = model.parameters.clone()
    if direction == "mh_to_gi":
        if mode in ("combined", "direct"):
            params.psi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.psi.items()}
        if mode in ("combined", "mediated"):
            params.omega_gi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.omega_gi.items()}
    else:
        if mode in ("combined", "direct"):
            params.rho = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.rho.items()}
            params.rho_mh_burden = {symptom: 0.0 for symptom in params.rho_mh_burden}
        if mode in ("combined", "mediated"):
            params.omega_mh = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.omega_mh.items()}
            params.omega_mh_burden = {symptom: 0.0 for symptom in params.omega_mh_burden}
    return JointSymptomRiskModel(
        knowledge_graph=model.knowledge_graph,
        parameters=params,
        treatment_model=model.treatment_model,
        component_config=model.component_config,
    )


def _explicit_coupling_pair_metrics(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
    direction: str = "gi_to_mh",
    mode: str = "combined",
) -> tuple[float, float, int, int]:
    transition_predictions: list[float] = []
    transition_observations: list[float] = []
    transition_count = 0
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        transition_count += 1
        if direction == "mh_to_gi":
            if _burden(previous.symptoms.mh) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
            predicted_base_burden = _burden(base_risk.gi)
            observed_target_burden = _burden(target.symptoms.gi)
            observed_previous_burden = _burden(previous.symptoms.gi)
        else:
            if _burden(previous.symptoms.gi) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
            target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
            previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
            predicted_short_horizon_mh = {
                symptom: base_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_base_burden = (
                base_risk.mh_burden
                if base_risk.mh_burden is not None
                else _burden(predicted_short_horizon_mh)
            )
            observed_target_burden = _burden(target_short_horizon_mh)
            observed_previous_burden = _burden(previous_short_horizon_mh)

        ablated_model = _explicit_coupling_ablated_model(working_model, direction=direction, mode=mode)
        if ablated_model is None:
            return _coupling_pair_metrics(
                trajectories,
                model,
                adapt_patients=adapt_patients,
                adaptation_cache=adaptation_cache,
                direction=direction,
            )
        ablated_risk = _predict_transition_risk(ablated_model, previous, target, history, patient_id=trajectory.patient_id)
        if direction == "mh_to_gi":
            predicted_ablated_burden = _burden(ablated_risk.gi)
        else:
            ablated_short_horizon_mh = {
                symptom: ablated_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_ablated_burden = (
                ablated_risk.mh_burden
                if ablated_risk.mh_burden is not None
                else _burden(ablated_short_horizon_mh)
            )
        transition_predictions.append(predicted_base_burden - predicted_ablated_burden)
        transition_observations.append(observed_target_burden - observed_previous_burden)
    if len(transition_predictions) < 2:
        return 0.0, 0.0, transition_count, len(transition_predictions)
    return (
        _regression_slope(transition_predictions, transition_observations),
        _spearman(transition_predictions, transition_observations),
        transition_count,
        len(transition_predictions),
    )


def _lagged_mh_burden(
    ordered: list[PatientObservation],
    start_index: int,
    horizon: int,
) -> float:
    window = ordered[start_index : start_index + max(int(horizon), 1)]
    if not window:
        return 0.0
    return sum(_burden(_select_short_horizon_mh(observation.symptoms.mh)) for observation in window) / len(window)


def _lagged_mh_baseline_burden(
    ordered: list[PatientObservation],
    previous_index: int,
    *,
    horizon: int,
    baseline_mode: str,
) -> float:
    if baseline_mode == "past_window_mean":
        start = max(0, previous_index - max(int(horizon), 1) + 1)
        return _lagged_mh_burden(ordered, start, previous_index - start + 1)
    return _burden(_select_short_horizon_mh(ordered[previous_index].symptoms.mh))


def _lagged_direction_explicit_coupling_metrics(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
    horizon: int = DEFAULT_COUPLING_HORIZON,
    deadzone: float = DEFAULT_COUPLING_DEADZONE,
    baseline_mode: str = "current",
    mode: str = "combined",
) -> tuple[float, float, float, float, int, int]:
    transition_predictions: list[float] = []
    signed_future_deltas: list[float] = []
    direction_labels: list[float] = []
    transition_count = 0
    horizon = max(int(horizon), 0)
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        if len(ordered) < 2:
            continue
        for previous_index, (previous, target) in enumerate(zip(ordered, ordered[1:], strict=False)):
            transition_count += 1
            if _burden(previous.symptoms.gi) <= 1e-12:
                continue
            future_window = ordered[previous_index + 1 : previous_index + 1 + horizon]
            if not future_window:
                continue
            future_burden = _lagged_mh_burden(ordered, previous_index + 1, horizon)
            baseline_burden = _lagged_mh_baseline_burden(
                ordered,
                previous_index,
                horizon=horizon,
                baseline_mode=baseline_mode,
            )
            future_delta = future_burden - baseline_burden
            if abs(future_delta) < deadzone:
                continue

            history = ordered[: previous_index + 1]
            working_model = model
            if adapt_patients and hasattr(model, "adapt_to_patient"):
                cache_key = (trajectory.patient_id, previous_index + 1)
                if adaptation_cache is not None and cache_key in adaptation_cache:
                    working_model = adaptation_cache[cache_key]
                else:
                    working_model = model.adapt_to_patient(
                        PatientTrajectory(patient_id=trajectory.patient_id, observations=history)
                    )
                    if adaptation_cache is not None:
                        adaptation_cache[cache_key] = working_model

            base_risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
            ablated_model = _explicit_coupling_ablated_model(working_model, direction="gi_to_mh", mode=mode)
            if ablated_model is None:
                continue
            ablated_risk = _predict_transition_risk(ablated_model, previous, target, history, patient_id=trajectory.patient_id)
            target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
            predicted_short_horizon_mh = {
                symptom: base_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            ablated_short_horizon_mh = {
                symptom: ablated_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_base_burden = (
                base_risk.mh_burden
                if base_risk.mh_burden is not None
                else _burden(predicted_short_horizon_mh)
            )
            predicted_ablated_burden = (
                ablated_risk.mh_burden
                if ablated_risk.mh_burden is not None
                else _burden(ablated_short_horizon_mh)
            )
            transition_predictions.append(predicted_base_burden - predicted_ablated_burden)
            signed_future_deltas.append(future_delta)
            direction_labels.append(1.0 if future_delta > 0.0 else 0.0)

    usable_count = len(transition_predictions)
    if usable_count < 2:
        return 0.0, 0.0, 0.5, 0.0, transition_count, usable_count
    return (
        _regression_slope(transition_predictions, signed_future_deltas),
        _spearman(transition_predictions, signed_future_deltas),
        _auc(transition_predictions, direction_labels),
        _average_precision(transition_predictions, direction_labels),
        transition_count,
        usable_count,
    )


def evaluate_model(
    trajectories: list[PatientTrajectory],
    model,
    method_name: str = "proposed",
    *,
    adapt_patients: bool = False,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_baseline_mode: str = "current",
) -> EvaluationSummary:
    adaptation_cache: dict[tuple[str, int], object] | None = {} if adapt_patients else None
    patient_scores = [
        score
        for score in (
            _patient_level_scores(
                trajectory,
                model,
                adapt_patients=adapt_patients,
                adaptation_cache=adaptation_cache,
            )
            for trajectory in trajectories
        )
        if score is not None
    ]
    pooled = _population_level_predictions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    )
    cross_domain_slope, cross_domain_spearman, cross_domain_transition_count, cross_domain_usable_transition_count = _coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="gi_to_mh",
    )
    reverse_cross_domain_slope, reverse_cross_domain_spearman, reverse_cross_domain_transition_count, reverse_cross_domain_usable_transition_count = _coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="mh_to_gi",
    )
    explicit_coupling_slope, explicit_coupling_spearman, explicit_coupling_transition_count, explicit_coupling_usable_transition_count = _explicit_coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="gi_to_mh",
        mode="combined",
    )
    direct_gi_to_mh_coupling_slope, direct_gi_to_mh_coupling_spearman, direct_gi_to_mh_coupling_transition_count, direct_gi_to_mh_coupling_usable_transition_count = _explicit_coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="gi_to_mh",
        mode="direct",
    )
    mediated_gi_to_mh_coupling_slope, mediated_gi_to_mh_coupling_spearman, mediated_gi_to_mh_coupling_transition_count, mediated_gi_to_mh_coupling_usable_transition_count = _explicit_coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="gi_to_mh",
        mode="mediated",
    )
    reverse_explicit_coupling_slope, reverse_explicit_coupling_spearman, reverse_explicit_coupling_transition_count, reverse_explicit_coupling_usable_transition_count = _explicit_coupling_pair_metrics(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
        direction="mh_to_gi",
        mode="combined",
    )
    lagged_direction_coupling_slope = 0.0
    lagged_direction_coupling_spearman = 0.0
    lagged_direction_coupling_auc = 0.5
    lagged_direction_coupling_pr = 0.0
    lagged_direction_coupling_transition_count = 0
    lagged_direction_coupling_usable_transition_count = 0
    coupling_slope = explicit_coupling_slope
    coupling_spearman = explicit_coupling_spearman
    coupling_transition_count = explicit_coupling_transition_count
    coupling_usable_transition_count = explicit_coupling_usable_transition_count
    if coupling_target_mode == "lagged_direction":
        (
            lagged_direction_coupling_slope,
            lagged_direction_coupling_spearman,
            lagged_direction_coupling_auc,
            lagged_direction_coupling_pr,
            lagged_direction_coupling_transition_count,
            lagged_direction_coupling_usable_transition_count,
        ) = _lagged_direction_explicit_coupling_metrics(
            trajectories,
            model,
            adapt_patients=adapt_patients,
            adaptation_cache=adaptation_cache,
            horizon=coupling_horizon,
            deadzone=coupling_deadzone,
            baseline_mode=coupling_baseline_mode,
            mode="combined",
        )
        coupling_slope = lagged_direction_coupling_slope
        coupling_spearman = lagged_direction_coupling_spearman
        coupling_transition_count = lagged_direction_coupling_transition_count
        coupling_usable_transition_count = lagged_direction_coupling_usable_transition_count
    burden_errors = _population_level_burden_errors(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    )
    if not patient_scores:
        return EvaluationSummary(
            method=method_name,
            gi_auc=0.5,
            mh_auc=0.5,
            gi_pr=0.0,
            mh_pr=0.0,
            gi_brier=0.0,
            mh_brier=0.0,
            gi_ece=0.0,
            mh_ece=0.0,
            gi_burden_mae=burden_errors["gi_burden_mae"],
            gi_burden_rmse=burden_errors["gi_burden_rmse"],
            gi_burden_delta_mae=burden_errors["gi_burden_delta_mae"],
            gi_burden_delta_rmse=burden_errors["gi_burden_delta_rmse"],
            mh_short_horizon_burden_mae=burden_errors["mh_short_horizon_burden_mae"],
            mh_short_horizon_burden_rmse=burden_errors["mh_short_horizon_burden_rmse"],
            mh_short_horizon_delta_mae=burden_errors["mh_short_horizon_delta_mae"],
            mh_short_horizon_delta_rmse=burden_errors["mh_short_horizon_delta_rmse"],
            coupling_slope=coupling_slope,
            coupling_spearman=coupling_spearman,
            coupling_transition_count=coupling_transition_count,
            coupling_usable_transition_count=coupling_usable_transition_count,
            reverse_coupling_slope=reverse_explicit_coupling_slope,
            reverse_coupling_spearman=reverse_explicit_coupling_spearman,
            reverse_coupling_transition_count=reverse_explicit_coupling_transition_count,
            reverse_coupling_usable_transition_count=reverse_explicit_coupling_usable_transition_count,
            symptom_reduction_rate=0.0,
            explicit_coupling_slope=explicit_coupling_slope,
            explicit_coupling_spearman=explicit_coupling_spearman,
            explicit_coupling_transition_count=explicit_coupling_transition_count,
            explicit_coupling_usable_transition_count=explicit_coupling_usable_transition_count,
            direct_gi_to_mh_coupling_slope=direct_gi_to_mh_coupling_slope,
            direct_gi_to_mh_coupling_spearman=direct_gi_to_mh_coupling_spearman,
            direct_gi_to_mh_coupling_transition_count=direct_gi_to_mh_coupling_transition_count,
            direct_gi_to_mh_coupling_usable_transition_count=direct_gi_to_mh_coupling_usable_transition_count,
            mediated_gi_to_mh_coupling_slope=mediated_gi_to_mh_coupling_slope,
            mediated_gi_to_mh_coupling_spearman=mediated_gi_to_mh_coupling_spearman,
            mediated_gi_to_mh_coupling_transition_count=mediated_gi_to_mh_coupling_transition_count,
            mediated_gi_to_mh_coupling_usable_transition_count=mediated_gi_to_mh_coupling_usable_transition_count,
            combined_explicit_gi_to_mh_coupling_slope=explicit_coupling_slope,
            combined_explicit_gi_to_mh_coupling_spearman=explicit_coupling_spearman,
            combined_explicit_gi_to_mh_coupling_transition_count=explicit_coupling_transition_count,
            combined_explicit_gi_to_mh_coupling_usable_transition_count=explicit_coupling_usable_transition_count,
            reverse_explicit_coupling_slope=reverse_explicit_coupling_slope,
            reverse_explicit_coupling_spearman=reverse_explicit_coupling_spearman,
            reverse_explicit_coupling_transition_count=reverse_explicit_coupling_transition_count,
            reverse_explicit_coupling_usable_transition_count=reverse_explicit_coupling_usable_transition_count,
            cross_domain_dependence_slope=cross_domain_slope,
            cross_domain_dependence_spearman=cross_domain_spearman,
            cross_domain_dependence_transition_count=cross_domain_transition_count,
            cross_domain_dependence_usable_transition_count=cross_domain_usable_transition_count,
            reverse_cross_domain_dependence_slope=reverse_cross_domain_slope,
            reverse_cross_domain_dependence_spearman=reverse_cross_domain_spearman,
            reverse_cross_domain_dependence_transition_count=reverse_cross_domain_transition_count,
            reverse_cross_domain_dependence_usable_transition_count=reverse_cross_domain_usable_transition_count,
            lagged_direction_coupling_slope=lagged_direction_coupling_slope,
            lagged_direction_coupling_spearman=lagged_direction_coupling_spearman,
            lagged_direction_coupling_auc=lagged_direction_coupling_auc,
            lagged_direction_coupling_pr=lagged_direction_coupling_pr,
            lagged_direction_coupling_transition_count=lagged_direction_coupling_transition_count,
            lagged_direction_coupling_usable_transition_count=lagged_direction_coupling_usable_transition_count,
        )

    return EvaluationSummary(
        method=method_name,
        gi_auc=_auc(pooled["gi_predictions"], pooled["gi_labels"]),
        mh_auc=_auc(pooled["mh_predictions"], pooled["mh_labels"]),
        gi_pr=_average_precision(pooled["gi_predictions"], pooled["gi_labels"]),
        mh_pr=_average_precision(pooled["mh_predictions"], pooled["mh_labels"]),
        gi_brier=sum(score["gi_brier"] for score in patient_scores) / len(patient_scores),
        mh_brier=sum(score["mh_brier"] for score in patient_scores) / len(patient_scores),
        gi_ece=sum(score["gi_ece"] for score in patient_scores) / len(patient_scores),
        mh_ece=sum(score["mh_ece"] for score in patient_scores) / len(patient_scores),
        gi_burden_mae=burden_errors["gi_burden_mae"],
        gi_burden_rmse=burden_errors["gi_burden_rmse"],
        gi_burden_delta_mae=burden_errors["gi_burden_delta_mae"],
        gi_burden_delta_rmse=burden_errors["gi_burden_delta_rmse"],
        mh_short_horizon_burden_mae=burden_errors["mh_short_horizon_burden_mae"],
        mh_short_horizon_burden_rmse=burden_errors["mh_short_horizon_burden_rmse"],
        mh_short_horizon_delta_mae=burden_errors["mh_short_horizon_delta_mae"],
        mh_short_horizon_delta_rmse=burden_errors["mh_short_horizon_delta_rmse"],
        coupling_slope=coupling_slope,
        coupling_spearman=coupling_spearman,
        coupling_transition_count=coupling_transition_count,
        coupling_usable_transition_count=coupling_usable_transition_count,
        reverse_coupling_slope=reverse_explicit_coupling_slope,
        reverse_coupling_spearman=reverse_explicit_coupling_spearman,
        reverse_coupling_transition_count=reverse_explicit_coupling_transition_count,
        reverse_coupling_usable_transition_count=reverse_explicit_coupling_usable_transition_count,
        symptom_reduction_rate=sum(score["symptom_reduction_rate"] for score in patient_scores) / len(patient_scores),
        explicit_coupling_slope=explicit_coupling_slope,
        explicit_coupling_spearman=explicit_coupling_spearman,
        explicit_coupling_transition_count=explicit_coupling_transition_count,
        explicit_coupling_usable_transition_count=explicit_coupling_usable_transition_count,
        direct_gi_to_mh_coupling_slope=direct_gi_to_mh_coupling_slope,
        direct_gi_to_mh_coupling_spearman=direct_gi_to_mh_coupling_spearman,
        direct_gi_to_mh_coupling_transition_count=direct_gi_to_mh_coupling_transition_count,
        direct_gi_to_mh_coupling_usable_transition_count=direct_gi_to_mh_coupling_usable_transition_count,
        mediated_gi_to_mh_coupling_slope=mediated_gi_to_mh_coupling_slope,
        mediated_gi_to_mh_coupling_spearman=mediated_gi_to_mh_coupling_spearman,
        mediated_gi_to_mh_coupling_transition_count=mediated_gi_to_mh_coupling_transition_count,
        mediated_gi_to_mh_coupling_usable_transition_count=mediated_gi_to_mh_coupling_usable_transition_count,
        combined_explicit_gi_to_mh_coupling_slope=explicit_coupling_slope,
        combined_explicit_gi_to_mh_coupling_spearman=explicit_coupling_spearman,
        combined_explicit_gi_to_mh_coupling_transition_count=explicit_coupling_transition_count,
        combined_explicit_gi_to_mh_coupling_usable_transition_count=explicit_coupling_usable_transition_count,
        reverse_explicit_coupling_slope=reverse_explicit_coupling_slope,
        reverse_explicit_coupling_spearman=reverse_explicit_coupling_spearman,
        reverse_explicit_coupling_transition_count=reverse_explicit_coupling_transition_count,
        reverse_explicit_coupling_usable_transition_count=reverse_explicit_coupling_usable_transition_count,
        cross_domain_dependence_slope=cross_domain_slope,
        cross_domain_dependence_spearman=cross_domain_spearman,
        cross_domain_dependence_transition_count=cross_domain_transition_count,
        cross_domain_dependence_usable_transition_count=cross_domain_usable_transition_count,
        reverse_cross_domain_dependence_slope=reverse_cross_domain_slope,
        reverse_cross_domain_dependence_spearman=reverse_cross_domain_spearman,
        reverse_cross_domain_dependence_transition_count=reverse_cross_domain_transition_count,
        reverse_cross_domain_dependence_usable_transition_count=reverse_cross_domain_usable_transition_count,
        lagged_direction_coupling_slope=lagged_direction_coupling_slope,
        lagged_direction_coupling_spearman=lagged_direction_coupling_spearman,
        lagged_direction_coupling_auc=lagged_direction_coupling_auc,
        lagged_direction_coupling_pr=lagged_direction_coupling_pr,
        lagged_direction_coupling_transition_count=lagged_direction_coupling_transition_count,
        lagged_direction_coupling_usable_transition_count=lagged_direction_coupling_usable_transition_count,
    )


def coupling_prediction_contribution(
    trajectories: list[PatientTrajectory],
    model: JointSymptomRiskModel,
    *,
    adapt_patients: bool = False,
) -> dict[str, object]:
    """Compare a fitted model with the same frozen parameters and coupling removed."""
    coupled = evaluate_model(
        trajectories,
        model,
        method_name="coupling_on",
        adapt_patients=adapt_patients,
    )
    ablated_model = ablate_joint_model(model, no_gba_coupling=True)
    uncoupled = evaluate_model(
        trajectories,
        ablated_model,
        method_name="coupling_off_frozen_ablation",
        adapt_patients=adapt_patients,
    )
    higher_is_better = ("gi_auc", "mh_auc", "gi_pr", "mh_pr")
    lower_is_better = (
        "gi_brier",
        "mh_brier",
        "gi_ece",
        "mh_ece",
        "gi_burden_mae",
        "gi_burden_rmse",
        "mh_short_horizon_burden_mae",
        "mh_short_horizon_burden_rmse",
    )
    deltas: dict[str, float] = {}
    for metric in higher_is_better:
        deltas[metric] = float(getattr(coupled, metric) - getattr(uncoupled, metric))
    for metric in lower_is_better:
        deltas[metric] = float(getattr(uncoupled, metric) - getattr(coupled, metric))
    return {
        "enabled": model.component_config.use_cross_domain_coupling,
        "direction": model.component_config.cross_domain_direction,
        "comparison": "same fitted parameters; positive delta means coupling improves the metric",
        "coupling_on": {metric: float(getattr(coupled, metric)) for metric in higher_is_better + lower_is_better},
        "coupling_off_frozen_ablation": {
            metric: float(getattr(uncoupled, metric)) for metric in higher_is_better + lower_is_better
        },
        "signed_improvement": deltas,
    }


def residual_coupling_diagnostic(
    trajectories: list[PatientTrajectory],
    model: JointSymptomRiskModel,
) -> dict[str, object]:
    """Estimate directional association on residuals from a coupling-free frozen model."""
    baseline = ablate_joint_model(model, no_gba_coupling=True)
    by_patient: dict[str, list[tuple[float, float, float, float]]] = {}
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda item: item.time_index)
        rows: list[tuple[float, float, float, float]] = []
        for index in range(2, len(ordered)):
            prior = ordered[index - 2]
            previous = ordered[index - 1]
            target = ordered[index]
            previous_risk = _predict_transition_risk(
                baseline, prior, previous, ordered[: index - 1], patient_id=trajectory.patient_id
            )
            target_risk = _predict_transition_risk(
                baseline, previous, target, ordered[:index], patient_id=trajectory.patient_id
            )
            previous_gi_residual = _burden(previous.symptoms.gi) - (
                previous_risk.gi_burden if previous_risk.gi_burden is not None else _burden(previous_risk.gi)
            )
            previous_mh_residual = _burden(_select_short_horizon_mh(previous.symptoms.mh)) - (
                previous_risk.mh_burden if previous_risk.mh_burden is not None else _burden(previous_risk.mh)
            )
            target_gi_residual = _burden(target.symptoms.gi) - (
                target_risk.gi_burden if target_risk.gi_burden is not None else _burden(target_risk.gi)
            )
            target_mh_residual = _burden(_select_short_horizon_mh(target.symptoms.mh)) - (
                target_risk.mh_burden if target_risk.mh_burden is not None else _burden(target_risk.mh)
            )
            rows.append((
                previous_gi_residual,
                target_mh_residual,
                previous_mh_residual,
                target_gi_residual,
            ))
        if rows:
            by_patient[trajectory.patient_id] = rows

    gi_predictors: list[float] = []
    mh_residuals: list[float] = []
    mh_predictors: list[float] = []
    gi_residuals: list[float] = []
    for rows in by_patient.values():
        means = [sum(row[column] for row in rows) / len(rows) for column in range(4)]
        for row in rows:
            gi_predictors.append(row[0] - means[0])
            mh_residuals.append(row[1] - means[1])
            mh_predictors.append(row[2] - means[2])
            gi_residuals.append(row[3] - means[3])
    return {
        "definition": (
            "within-patient residual-on-residual association after coupling-free "
            "population, temporal, pathway, and optional hierarchical patient controls"
        ),
        "equations": {
            "gi_to_mh": "r_mh[i,t+1] = rho_gi_to_mh * r_gi[i,t] + patient_intercept[i] + error[i,t]",
            "mh_to_gi": "r_gi[i,t+1] = rho_mh_to_gi * r_mh[i,t] + patient_intercept[i] + error[i,t]",
        },
        "patient_effects_in_baseline": baseline.component_config.use_patient_effects,
        "gi_to_mh": {
            "slope": _regression_slope(gi_predictors, mh_residuals),
            "spearman": _spearman(gi_predictors, mh_residuals),
            "transition_count": len(gi_predictors),
        },
        "mh_to_gi": {
            "slope": _regression_slope(mh_predictors, gi_residuals),
            "spearman": _spearman(mh_predictors, gi_residuals),
            "transition_count": len(mh_predictors),
        },
    }


def bootstrap_evaluate_model(
    trajectories: list[PatientTrajectory],
    model,
    method_name: str = "proposed",
    *,
    resamples: int = 200,
    seed: int = 0,
    adapt_patients: bool = False,
) -> dict[str, ConfidenceInterval]:
    rng = Random(seed)
    summaries: list[EvaluationSummary] = []
    eligible = [trajectory for trajectory in trajectories if len(trajectory.observations) >= 2]
    if not eligible:
        base = evaluate_model(trajectories, model, method_name=method_name, adapt_patients=adapt_patients)
        return {
            field: ConfidenceInterval(mean=getattr(base, field), lower=getattr(base, field), upper=getattr(base, field))
            for field in EvaluationSummary.__dataclass_fields__
            if field != "method"
        }
    for _ in range(resamples):
        sample = [eligible[rng.randrange(len(eligible))] for _ in range(len(eligible))]
        summaries.append(evaluate_model(sample, model, method_name=method_name, adapt_patients=adapt_patients))

    intervals: dict[str, ConfidenceInterval] = {}
    for field_name in EvaluationSummary.__dataclass_fields__:
        if field_name == "method":
            continue
        values = sorted(getattr(summary, field_name) for summary in summaries)
        lower_index = max(0, int(0.025 * (len(values) - 1)))
        upper_index = min(len(values) - 1, int(0.975 * (len(values) - 1)))
        intervals[field_name] = ConfidenceInterval(
            mean=sum(values) / len(values),
            lower=values[lower_index],
            upper=values[upper_index],
        )
    return intervals


def paired_wilcoxon_signed_rank(left: list[float], right: list[float]) -> PairedTestResult:
    differences = [a - b for a, b in zip(left, right, strict=False) if a != b]
    if not differences:
        return PairedTestResult(statistic=0.0, p_value=1.0, n_pairs=0)
    ranked = sorted(((abs(value), 1.0 if value > 0 else -1.0) for value in differences), key=lambda item: item[0])
    positive_rank_sum = 0.0
    negative_rank_sum = 0.0
    index = 0
    while index < len(ranked):
        end = index
        while end + 1 < len(ranked) and ranked[end + 1][0] == ranked[index][0]:
            end += 1
        average_rank = (index + end + 2) / 2.0
        for position in range(index, end + 1):
            if ranked[position][1] > 0:
                positive_rank_sum += average_rank
            else:
                negative_rank_sum += average_rank
        index = end + 1
    statistic = min(positive_rank_sum, negative_rank_sum)
    n = len(differences)
    mean = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    z_score = abs((statistic - mean) / sqrt(variance)) if variance else 0.0
    p_value = min(1.0, 2.0 * (1.0 - 0.5 * (1.0 + _normal_cdf(z_score))))
    return PairedTestResult(statistic=statistic, p_value=p_value, n_pairs=n)


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + _erf(value / sqrt(2.0)))


def _erf(value: float) -> float:
    sign = 1.0 if value >= 0 else -1.0
    x = abs(value)
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * (2.718281828459045 ** (-(x * x))))
    return sign * y


def compare_models(
    trajectories: list[PatientTrajectory],
    models: dict[str, object],
    *,
    adapt_patients: bool = False,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_baseline_mode: str = "current",
) -> dict[str, EvaluationSummary]:
    return {
        name: evaluate_model(
            trajectories,
            model,
            method_name=name,
            adapt_patients=adapt_patients,
            coupling_target_mode=coupling_target_mode,
            coupling_horizon=coupling_horizon,
            coupling_deadzone=coupling_deadzone,
            coupling_baseline_mode=coupling_baseline_mode,
        )
        for name, model in models.items()
    }


def _benchmark_metric_vectors(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    score_cache: dict[tuple[int, bool], dict[str, list[float]]] | None = None,
) -> dict[str, list[float]]:
    cache_key = (id(model), adapt_patients)
    if score_cache is not None and cache_key in score_cache:
        return score_cache[cache_key]

    metric_vectors: dict[str, list[float]] = {}
    adaptation_cache: dict[tuple[str, int], object] | None = {} if adapt_patients else None
    for trajectory in trajectories:
        scores = _patient_level_scores(
            trajectory,
            model,
            adapt_patients=adapt_patients,
            adaptation_cache=adaptation_cache,
        )
        if scores is None:
            continue
        for metric_name, value in scores.items():
            metric_vectors.setdefault(metric_name, []).append(value)

    if score_cache is not None:
        score_cache[cache_key] = metric_vectors
    return metric_vectors


def benchmark_significance(
    trajectories: list[PatientTrajectory],
    left_model,
    right_model,
    *,
    metric: str = "gi_auc",
    adapt_patients: bool = False,
    score_cache: dict[tuple[int, bool], dict[str, list[float]]] | None = None,
) -> PairedTestResult:
    left_scores = _benchmark_metric_vectors(
        trajectories,
        left_model,
        adapt_patients=adapt_patients,
        score_cache=score_cache,
    ).get(metric, [])
    right_scores = _benchmark_metric_vectors(
        trajectories,
        right_model,
        adapt_patients=adapt_patients,
        score_cache=score_cache,
    ).get(metric, [])
    return paired_wilcoxon_signed_rank(left_scores, right_scores)


def _transform_label(value: float, *, threshold: float, variant: str) -> float:
    bounded = min(max(value, 0.0), 1.0)
    if variant == "identity":
        return bounded
    if variant == "hard":
        return 1.0 if bounded >= threshold else 0.0
    if variant == "margin_soft":
        if bounded >= threshold + 0.1:
            return 1.0
        if bounded <= threshold - 0.1:
            return 0.0
        return 0.5
    if variant == "smooth":
        scale = max(threshold * (1.0 - threshold), 1e-3)
        adjusted = 0.5 + (bounded - threshold) / (4.0 * scale)
        return min(max(adjusted, 0.0), 1.0)
    raise ValueError(f"Unsupported label variant: {variant}")


def _perturb_value(value: float, *, rng: Random, noise_rate: float) -> float:
    if noise_rate <= 0.0 or rng.random() >= noise_rate:
        return value
    if value in (0.0, 1.0):
        return 1.0 - value
    jitter = (rng.random() - 0.5) * min(0.5, noise_rate)
    return min(max(value + jitter, 0.0), 1.0)


def _perturb_trajectories(
    trajectories: list[PatientTrajectory],
    *,
    seed: int,
    proxy_threshold: float,
    label_variant: str,
    context_dropout_rate: float = 0.0,
    symptom_noise_rate: float = 0.0,
) -> list[PatientTrajectory]:
    rng = Random(seed)
    perturbed: list[PatientTrajectory] = []
    for trajectory in trajectories:
        observations: list[PatientObservation] = []
        for observation in trajectory.observations:
            context_values: dict[str, float] = {}
            for name, value in observation.context.values.items():
                if context_dropout_rate > 0.0 and rng.random() < context_dropout_rate:
                    context_values[name] = 0.0
                    if not name.endswith("_missing"):
                        context_values[f"{name}_missing"] = 1.0
                else:
                    context_values[name] = value
            gi = {
                name: _perturb_value(
                    _transform_label(value, threshold=proxy_threshold, variant=label_variant),
                    rng=rng,
                    noise_rate=symptom_noise_rate,
                )
                for name, value in observation.symptoms.gi.items()
            }
            mh = {
                name: _perturb_value(
                    _transform_label(value, threshold=proxy_threshold, variant=label_variant),
                    rng=rng,
                    noise_rate=symptom_noise_rate,
                )
                for name, value in observation.symptoms.mh.items()
            }
            observations.append(
                PatientObservation(
                    time_index=observation.time_index,
                    food=observation.food,
                    symptoms=SymptomState(gi=gi, mh=mh),
                    context=ContextFeatures(values=context_values),
                )
            )
        perturbed.append(PatientTrajectory(patient_id=trajectory.patient_id, observations=observations))
    return perturbed


def ablate_joint_model(
    model: JointSymptomRiskModel,
    *,
    no_gba_coupling: bool = False,
    cross_domain_direction: str | None = None,
    no_temporal_dependencies: bool = False,
    no_pathway_features: bool = False,
    no_symptom_history: bool = False,
    no_context_variables: bool = False,
    no_cohort_offsets: bool = False,
    no_temporal_proxy: bool = False,
    no_warmup_or_engineered_coupling: bool = False,
    gi_only: bool = False,
    mh_only: bool = False,
) -> JointSymptomRiskModel:
    params = model.parameters.clone()
    config = replace(model.component_config)
    knowledge_graph = model.knowledge_graph
    if no_gba_coupling:
        params.rho = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.rho.items()}
        params.psi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.psi.items()}
        params.rho_mh_burden = {symptom: 0.0 for symptom in params.rho_mh_burden}
        config = replace(config, use_cross_domain_coupling=False, cross_domain_direction="none")
    elif cross_domain_direction is not None:
        direction = str(cross_domain_direction)
        if direction == "none":
            params.rho = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.rho.items()}
            params.psi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.psi.items()}
            params.rho_mh_burden = {symptom: 0.0 for symptom in params.rho_mh_burden}
            config = replace(config, use_cross_domain_coupling=False, cross_domain_direction="none")
        elif direction == "gi_to_mh":
            params.psi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.psi.items()}
            config = replace(config, use_cross_domain_coupling=True, cross_domain_direction="gi_to_mh")
        elif direction == "mh_to_gi":
            params.rho = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.rho.items()}
            params.rho_mh_burden = {symptom: 0.0 for symptom in params.rho_mh_burden}
            config = replace(config, use_cross_domain_coupling=True, cross_domain_direction="mh_to_gi")
        elif direction == "both":
            config = replace(config, use_cross_domain_coupling=True, cross_domain_direction="both")
        else:
            raise ValueError(f"Unsupported cross_domain_direction: {direction}")
    if no_temporal_dependencies:
        params.gamma = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.gamma.items()}
        params.lambda_mh = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.lambda_mh.items()}
        params.lambda_mh_burden = {symptom: 0.0 for symptom in params.lambda_mh_burden}
        config = replace(config, use_temporal_recurrence=False)
    if no_pathway_features:
        params.eta_gi = {symptom: {} for symptom in params.gi_symptoms}
        params.eta_mh = {symptom: {} for symptom in params.mh_symptoms}
        params.eta_mh_burden = {}
        config = replace(config, use_pathway_features=False)
        knowledge_graph = replace(
            model.knowledge_graph,
            family_to_pathway={},
            pathway_to_domain={},
        )
    if no_symptom_history:
        config = replace(config, use_symptom_history=False)
    if no_context_variables:
        config = replace(config, use_context_variables=False)
    if no_cohort_offsets:
        config = replace(config, use_cohort_offsets=False)
    if no_temporal_proxy:
        config = replace(config, use_temporal_proxy=False)
    if no_warmup_or_engineered_coupling:
        params.rho = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.rho.items()}
        params.psi = {symptom: {other: 0.0 for other in weights} for symptom, weights in params.psi.items()}
        params.rho_mh_burden = {symptom: 0.0 for symptom in params.rho_mh_burden}
        config = replace(config, use_cross_domain_coupling=False, use_patient_warmup=False)
    if gi_only:
        params.mh_symptoms = []
        params.beta_mh = {}
        params.lambda_mh = {}
        params.rho = {}
        params.delta_mh = {}
        params.intercept_mh = {}
        params.psi = {symptom: {} for symptom in params.gi_symptoms}
    if mh_only:
        params.gi_symptoms = []
        params.beta_gi = {}
        params.gamma = {}
        params.psi = {}
        params.delta_gi = {}
        params.intercept_gi = {}
        params.rho = {symptom: {} for symptom in params.mh_symptoms}
    return JointSymptomRiskModel(
        knowledge_graph=knowledge_graph,
        parameters=params,
        treatment_model=model.treatment_model,
        component_config=config,
    )


def run_ablation_suite(
    trajectories: list[PatientTrajectory],
    model: JointSymptomRiskModel,
) -> dict[str, EvaluationSummary]:
    variants = {
        "proposed": model,
        "no_gba_coupling": ablate_joint_model(model, no_gba_coupling=True),
        "no_temporal_dependencies": ablate_joint_model(model, no_temporal_dependencies=True),
        "no_pathway_features": ablate_joint_model(model, no_pathway_features=True),
        "no_symptom_history": ablate_joint_model(model, no_symptom_history=True),
        "no_context_variables": ablate_joint_model(model, no_context_variables=True),
        "no_cohort_offsets": ablate_joint_model(model, no_cohort_offsets=True),
        "no_temporal_proxy": ablate_joint_model(model, no_temporal_proxy=True),
        "no_warmup_or_engineered_coupling": ablate_joint_model(model, no_warmup_or_engineered_coupling=True),
        "gi_only": ablate_joint_model(model, gi_only=True),
        "mh_only": ablate_joint_model(model, mh_only=True),
    }
    return compare_models(trajectories, variants)


def run_proxy_robustness_suite(
    trajectories: list[PatientTrajectory],
    knowledge_graph,
    food_library: list[FoodItem] | None = None,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    split_seeds: tuple[int, ...] = (0, 11, 23),
    proxy_thresholds: tuple[float, ...] = (0.3, 0.38, 0.5),
    label_variants: tuple[str, ...] = ("identity", "hard", "margin_soft"),
    missingness_settings: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.1, 0.0), (0.0, 0.1), (0.15, 0.1)),
    epochs: int = 80,
    learning_rate: float = 0.01,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.002,
    component_config: ModelComponentConfig | None = None,
) -> tuple[list[RobustnessRunSummary], dict[str, RobustnessAggregateSummary]]:
    runs: list[RobustnessRunSummary] = []
    for split_seed in split_seeds:
        train, validation, test = train_test_split_by_patient(trajectories, seed=split_seed)
        del validation
        if not train or not test:
            continue
        for seed in seeds:
            for threshold in proxy_thresholds:
                for label_variant in label_variants:
                    for context_dropout_rate, symptom_noise_rate in missingness_settings:
                        scenario = (
                            f"split={split_seed}|seed={seed}|threshold={threshold:.2f}|"
                            f"labels={label_variant}|dropout={context_dropout_rate:.2f}|noise={symptom_noise_rate:.2f}"
                        )
                        train_variant = _perturb_trajectories(
                            train,
                            seed=seed,
                            proxy_threshold=threshold,
                            label_variant=label_variant,
                            context_dropout_rate=context_dropout_rate,
                            symptom_noise_rate=symptom_noise_rate,
                        )
                        test_variant = _perturb_trajectories(
                            test,
                            seed=seed + 10_000,
                            proxy_threshold=threshold,
                            label_variant=label_variant,
                            context_dropout_rate=context_dropout_rate,
                            symptom_noise_rate=symptom_noise_rate,
                        )
                        model = build_population_model(
                            train_variant,
                            knowledge_graph,
                            food_library=food_library,
                            epochs=epochs,
                            learning_rate=learning_rate,
                            prior_strength=prior_strength,
                            l1_cross_domain=l1_cross_domain,
                            component_config=component_config,
                        )
                        evaluation = evaluate_model(test_variant, model, method_name=scenario)
                        runs.append(
                            RobustnessRunSummary(
                                scenario=scenario,
                                seed=seed,
                                proxy_threshold=threshold,
                                label_variant=label_variant,
                                context_dropout_rate=context_dropout_rate,
                                symptom_noise_rate=symptom_noise_rate,
                                train_size=len(train_variant),
                                validation_size=0,
                                test_size=len(test_variant),
                                evaluation=evaluation,
                            )
                        )

    aggregates: dict[str, RobustnessAggregateSummary] = {}
    if not runs:
        return runs, aggregates
    gi_auc_values = [run.evaluation.gi_auc for run in runs]
    mh_auc_values = [run.evaluation.mh_auc for run in runs]
    gi_pr_values = [run.evaluation.gi_pr for run in runs]
    mh_pr_values = [run.evaluation.mh_pr for run in runs]
    aggregates["proxy_robustness"] = RobustnessAggregateSummary(
        scenario="proxy_robustness",
        runs=len(runs),
        gi_auc_mean=sum(gi_auc_values) / len(gi_auc_values),
        gi_auc_min=min(gi_auc_values),
        gi_auc_max=max(gi_auc_values),
        mh_auc_mean=sum(mh_auc_values) / len(mh_auc_values),
        mh_auc_min=min(mh_auc_values),
        mh_auc_max=max(mh_auc_values),
        gi_pr_mean=sum(gi_pr_values) / len(gi_pr_values),
        mh_pr_mean=sum(mh_pr_values) / len(mh_pr_values),
    )
    return runs, aggregates


def build_population_model(
    trajectories: list[PatientTrajectory],
    knowledge_graph,
    food_library: list[FoodItem] | None = None,
    *,
    epochs: int = 120,
    learning_rate: float = 0.01,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.002,
    component_config: ModelComponentConfig | None = None,
) -> JointSymptomRiskModel:
    parameters = PatientParameters.fit_population(
        trajectories,
        knowledge_graph,
        epochs=epochs,
        learning_rate=learning_rate,
        prior_strength=prior_strength,
        l1_cross_domain=l1_cross_domain,
        component_config=component_config,
    )
    return JointSymptomRiskModel(
        knowledge_graph=knowledge_graph,
        parameters=parameters,
        component_config=component_config or ModelComponentConfig(),
    ).fit_treatment_assignment(
        trajectories,
        candidate_foods=food_library,
    )
def _population_level_burden_errors(
    trajectories: list[PatientTrajectory],
    model,
    *,
    adapt_patients: bool = False,
    adaptation_cache: dict[tuple[str, int], object] | None = None,
) -> dict[str, float]:
    pooled = {
        "gi_burden_predictions": [],
        "gi_burden_labels": [],
        "gi_burden_delta_predictions": [],
        "gi_burden_delta_labels": [],
        "mh_burden_predictions": [],
        "mh_burden_labels": [],
        "mh_burden_delta_predictions": [],
        "mh_burden_delta_labels": [],
    }
    for trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
        adaptation_cache=adaptation_cache,
    ):
        risk = _predict_transition_risk(working_model, previous, target, history, patient_id=trajectory.patient_id)
        predicted_gi_burden = risk.gi_burden if risk.gi_burden is not None else _burden(risk.gi)
        observed_gi_burden = _burden(target.symptoms.gi)
        previous_gi_burden = _burden(previous.symptoms.gi)
        predicted_gi_delta = predicted_gi_burden - previous_gi_burden
        observed_gi_delta = observed_gi_burden - previous_gi_burden

        target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
        previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
        predicted_short_horizon_mh = {
            symptom: risk.mh.get(symptom, 0.0)
            for symptom in target_short_horizon_mh
        }
        predicted_mh_burden = risk.mh_burden if risk.mh_burden is not None else _burden(predicted_short_horizon_mh)
        observed_mh_burden = _burden(target_short_horizon_mh)
        previous_mh_burden = _burden(previous_short_horizon_mh)
        predicted_mh_delta = predicted_mh_burden - previous_mh_burden
        observed_mh_delta = observed_mh_burden - previous_mh_burden

        pooled["gi_burden_predictions"].append(predicted_gi_burden)
        pooled["gi_burden_labels"].append(observed_gi_burden)
        pooled["gi_burden_delta_predictions"].append(predicted_gi_delta)
        pooled["gi_burden_delta_labels"].append(observed_gi_delta)
        pooled["mh_burden_predictions"].append(predicted_mh_burden)
        pooled["mh_burden_labels"].append(observed_mh_burden)
        pooled["mh_burden_delta_predictions"].append(predicted_mh_delta)
        pooled["mh_burden_delta_labels"].append(observed_mh_delta)

    return {
        "gi_burden_mae": _mae(pooled["gi_burden_predictions"], pooled["gi_burden_labels"]),
        "gi_burden_rmse": _rmse(pooled["gi_burden_predictions"], pooled["gi_burden_labels"]),
        "gi_burden_delta_mae": _mae(pooled["gi_burden_delta_predictions"], pooled["gi_burden_delta_labels"]),
        "gi_burden_delta_rmse": _rmse(pooled["gi_burden_delta_predictions"], pooled["gi_burden_delta_labels"]),
        "mh_short_horizon_burden_mae": _mae(pooled["mh_burden_predictions"], pooled["mh_burden_labels"]),
        "mh_short_horizon_burden_rmse": _rmse(pooled["mh_burden_predictions"], pooled["mh_burden_labels"]),
        "mh_short_horizon_delta_mae": _mae(pooled["mh_burden_delta_predictions"], pooled["mh_burden_delta_labels"]),
        "mh_short_horizon_delta_rmse": _rmse(pooled["mh_burden_delta_predictions"], pooled["mh_burden_delta_labels"]),
    }
