from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import exp, log, sqrt, tanh

from .knowledge_graph import MechanisticKnowledgeGraph
from .schemas import ContextFeatures, FoodItem, PatientTrajectory, RiskVector, SymptomState


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + exp(-value))
    positive = exp(value)
    return positive / (1.0 + positive)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _copy_nested_dict(value: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {key: dict(inner) for key, inner in value.items()}


def _food_features(food: FoodItem) -> dict[str, float]:
    features = {f"compound::{name}": value for name, value in food.compounds.items()}
    for key, value in food.metadata.items():
        if isinstance(value, (int, float)):
            features[f"meta::{key}"] = float(value)
    return features


def _logit(probability: float) -> float:
    bounded = min(max(probability, 1e-6), 1.0 - 1e-6)
    return log(bounded / (1.0 - bounded))


def _feature_quantiles(values: list[float], bins: int = 5) -> list[float]:
    if not values:
        return [0.0]
    ordered = sorted(values)
    thresholds: list[float] = []
    for index in range(1, bins):
        position = int(index * (len(ordered) - 1) / bins)
        thresholds.append(ordered[position])
    return sorted(set(thresholds or [ordered[0]]))


def _stump_features(
    food: FoodItem,
    knowledge_graph: MechanisticKnowledgeGraph,
    previous_symptoms: SymptomState,
    context: ContextFeatures | None = None,
) -> dict[str, float]:
    features: dict[str, float] = {}
    family_exposures = knowledge_graph.family_exposures(food)
    pathway_activations = knowledge_graph.pathway_activations(food)
    features.update({f"family::{name}": value for name, value in family_exposures.items()})
    features.update({f"pathway::{name}": value for name, value in pathway_activations.items()})
    features.update({f"prev_gi::{name}": value for name, value in previous_symptoms.gi.items()})
    features.update({f"prev_mh::{name}": value for name, value in previous_symptoms.mh.items()})
    if context is not None:
        for name, value in context.values.items():
            features[f"context::{name}"] = value
            features[f"context_sq::{name}"] = value * value
    return features


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    shared_keys = set(left).intersection(right)
    return sum(left[key] * right[key] for key in shared_keys)


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    shared_keys = set(left).intersection(right)
    if not shared_keys:
        return 1.0 if left == right and left else 0.0
    dot = sum(left[key] * right[key] for key in shared_keys)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    return dot / max(left_norm * right_norm, 1e-9)


def _symptom_features(previous_symptoms: SymptomState) -> dict[str, float]:
    return {
        **{f"prev_gi::{key}": value for key, value in previous_symptoms.gi.items()},
        **{f"prev_mh::{key}": value for key, value in previous_symptoms.mh.items()},
        "prev_gi_burden": _mean(list(previous_symptoms.gi.values())),
        "prev_mh_burden": _mean(list(previous_symptoms.mh.values())),
    }


def _context_features(context: ContextFeatures | None) -> dict[str, float]:
    if context is None:
        return {}
    return {f"context::{key}": value for key, value in context.values.items()}


def _family_features(food: FoodItem, knowledge_graph: MechanisticKnowledgeGraph) -> dict[str, float]:
    families = knowledge_graph.family_exposures(food)
    pathways = knowledge_graph.pathway_activations_from_families(families)
    support = knowledge_graph.domain_support_from_pathways(pathways)
    return {
        **{f"family::{key}": value for key, value in families.items()},
        **{f"pathway::{key}": value for key, value in pathways.items()},
        "pathway_support::gi": support.get("gi", 0.0),
        "pathway_support::mh": support.get("mh", 0.0),
    }


@dataclass(slots=True)
class PopulationLinearBaseline:
    """Regularized multi-label logistic baseline without mechanistic KG structure."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    weights_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    weights_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    use_previous_gi: bool = True
    use_previous_mh: bool = True
    use_context: bool = True
    l1_penalty: float = 0.0
    patient_bias_gi: dict[str, float] = field(default_factory=dict)
    patient_bias_mh: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_trajectories(
        cls,
        trajectories: list[PatientTrajectory],
        *,
        use_previous_gi: bool = True,
        use_previous_mh: bool = True,
        use_context: bool = True,
        l1_penalty: float = 0.0,
    ) -> "PopulationLinearBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(
            gi_symptoms=gi_symptoms,
            mh_symptoms=mh_symptoms,
            use_previous_gi=use_previous_gi,
            use_previous_mh=use_previous_mh,
            use_context=use_context,
            l1_penalty=l1_penalty,
        )

    def clone(self) -> "PopulationLinearBaseline":
        return PopulationLinearBaseline(
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            weights_gi=_copy_nested_dict(self.weights_gi),
            weights_mh=_copy_nested_dict(self.weights_mh),
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            use_previous_gi=self.use_previous_gi,
            use_previous_mh=self.use_previous_mh,
            use_context=self.use_context,
            l1_penalty=self.l1_penalty,
            patient_bias_gi=dict(self.patient_bias_gi),
            patient_bias_mh=dict(self.patient_bias_mh),
        )

    def fit(
        self,
        trajectories: list[PatientTrajectory],
        *,
        epochs: int = 80,
        learning_rate: float = 0.05,
    ) -> "PopulationLinearBaseline":
        feature_space: set[str] = set()
        for trajectory in trajectories:
            for observation in trajectory.observations:
                feature_space.update(_food_features(observation.food))
                if self.use_context:
                    feature_space.update(f"context::{key}" for key in observation.context.values)
                if self.use_previous_gi:
                    feature_space.update(f"prev_gi::{key}" for key in observation.symptoms.gi)
                if self.use_previous_mh:
                    feature_space.update(f"prev_mh::{key}" for key in observation.symptoms.mh)

        for symptom in self.gi_symptoms:
            self.weights_gi.setdefault(symptom, {})
            for feature in feature_space:
                self.weights_gi[symptom].setdefault(feature, 0.0)
            self.intercept_gi.setdefault(symptom, 0.0)

        for symptom in self.mh_symptoms:
            self.weights_mh.setdefault(symptom, {})
            for feature in feature_space:
                self.weights_mh[symptom].setdefault(feature, 0.0)
            self.intercept_mh.setdefault(symptom, 0.0)

        transitions: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                features = _food_features(current.food)
                if self.use_context:
                    features.update({f"context::{k}": v for k, v in previous.context.values.items()})
                if self.use_previous_gi:
                    features.update({f"prev_gi::{k}": v for k, v in previous.symptoms.gi.items()})
                if self.use_previous_mh:
                    features.update({f"prev_mh::{k}": v for k, v in previous.symptoms.mh.items()})
                labels = {
                    **{f"gi::{name}": value for name, value in current.symptoms.gi.items()},
                    **{f"mh::{name}": value for name, value in current.symptoms.mh.items()},
                }
                transitions.append((features, labels, {"gi": _mean(list(previous.symptoms.gi.values())), "mh": _mean(list(previous.symptoms.mh.values()))}))

        for _ in range(epochs):
            for features, labels, _history in transitions:
                for symptom in self.gi_symptoms:
                    linear = self.intercept_gi[symptom] + _dot(self.weights_gi[symptom], features)
                    prediction = _sigmoid(linear)
                    error = prediction - labels.get(f"gi::{symptom}", 0.0)
                    self.intercept_gi[symptom] -= learning_rate * error
                    for feature, value in features.items():
                        updated = self.weights_gi[symptom][feature] - learning_rate * error * value
                        if self.l1_penalty:
                            if updated > learning_rate * self.l1_penalty:
                                updated -= learning_rate * self.l1_penalty
                            elif updated < -learning_rate * self.l1_penalty:
                                updated += learning_rate * self.l1_penalty
                            else:
                                updated = 0.0
                        self.weights_gi[symptom][feature] = updated

                for symptom in self.mh_symptoms:
                    linear = self.intercept_mh[symptom] + _dot(self.weights_mh[symptom], features)
                    prediction = _sigmoid(linear)
                    error = prediction - labels.get(f"mh::{symptom}", 0.0)
                    self.intercept_mh[symptom] -= learning_rate * error
                    for feature, value in features.items():
                        updated = self.weights_mh[symptom][feature] - learning_rate * error * value
                        if self.l1_penalty:
                            if updated > learning_rate * self.l1_penalty:
                                updated -= learning_rate * self.l1_penalty
                            elif updated < -learning_rate * self.l1_penalty:
                                updated += learning_rate * self.l1_penalty
                            else:
                                updated = 0.0
                        self.weights_mh[symptom][feature] = updated
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.3,
    ) -> "PopulationLinearBaseline":
        adapted = self.clone()
        adapted.patient_bias_gi = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.gi_symptoms
        }
        adapted.patient_bias_mh = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del remove_families
        features = _food_features(food)
        if self.use_context and context is not None:
            features.update({f"context::{k}": v for k, v in context.values.items()})
        if self.use_previous_gi:
            features.update({f"prev_gi::{k}": v for k, v in previous_symptoms.gi.items()})
        if self.use_previous_mh:
            features.update({f"prev_mh::{k}": v for k, v in previous_symptoms.mh.items()})

        gi = {
            symptom: _sigmoid(
                self.intercept_gi.get(symptom, 0.0)
                + self.patient_bias_gi.get(symptom, 0.0)
                + _dot(self.weights_gi.get(symptom, {}), features)
            )
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: _sigmoid(
                self.intercept_mh.get(symptom, 0.0)
                + self.patient_bias_mh.get(symptom, 0.0)
                + _dot(self.weights_mh.get(symptom, {}), features)
            )
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class PersonalizedCollaborativeFilteringBaseline:
    """Memorize food-symptom co-occurrence with patient-specific warm-up adaptation."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    global_food_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    global_food_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    patient_seen_gi: dict[str, float] = field(default_factory=dict)
    patient_seen_mh: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_trajectories(cls, trajectories: list[PatientTrajectory]) -> "PersonalizedCollaborativeFilteringBaseline":
        return cls(
            gi_symptoms=sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi}),
            mh_symptoms=sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh}),
        )

    def fit(self, trajectories: list[PatientTrajectory]) -> "PersonalizedCollaborativeFilteringBaseline":
        gi_values: dict[str, dict[str, list[float]]] = {}
        mh_values: dict[str, dict[str, list[float]]] = {}
        for trajectory in trajectories:
            for observation in trajectory.observations:
                gi_values.setdefault(observation.food.food_id, {})
                mh_values.setdefault(observation.food.food_id, {})
                for symptom, value in observation.symptoms.gi.items():
                    gi_values[observation.food.food_id].setdefault(symptom, []).append(value)
                for symptom, value in observation.symptoms.mh.items():
                    mh_values[observation.food.food_id].setdefault(symptom, []).append(value)
        self.global_food_gi = {
            food_id: {symptom: _mean(values) for symptom, values in symptom_values.items()}
            for food_id, symptom_values in gi_values.items()
        }
        self.global_food_mh = {
            food_id: {symptom: _mean(values) for symptom, values in symptom_values.items()}
            for food_id, symptom_values in mh_values.items()
        }
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.5,
    ) -> "PersonalizedCollaborativeFilteringBaseline":
        adapted = replace(self)
        adapted.patient_seen_gi = {
            symptom: learning_rate * _mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations])
            for symptom in self.gi_symptoms
        }
        adapted.patient_seen_mh = {
            symptom: learning_rate * _mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations])
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del previous_symptoms, context, remove_families
        gi = {
            symptom: min(
                1.0,
                max(0.0, self.global_food_gi.get(food.food_id, {}).get(symptom, 0.5) + self.patient_seen_gi.get(symptom, 0.0)),
            )
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: min(
                1.0,
                max(0.0, self.global_food_mh.get(food.food_id, {}).get(symptom, 0.5) + self.patient_seen_mh.get(symptom, 0.0)),
            )
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True, frozen=True)
class DecisionStump:
    feature: str
    threshold: float
    left_value: float
    right_value: float

    def predict(self, features: dict[str, float]) -> float:
        value = features.get(self.feature, 0.0)
        return self.left_value if value <= self.threshold else self.right_value


@dataclass(slots=True)
class GradientBoostedTabularBaseline:
    """Nonlinear tabular baseline using gradient-boosted decision stumps."""

    knowledge_graph: MechanisticKnowledgeGraph
    gi_symptoms: list[str]
    mh_symptoms: list[str]
    stumps_gi: dict[str, list[DecisionStump]] = field(default_factory=dict)
    stumps_mh: dict[str, list[DecisionStump]] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    patient_bias_gi: dict[str, float] = field(default_factory=dict)
    patient_bias_mh: dict[str, float] = field(default_factory=dict)
    max_rounds: int = 24
    learning_rate: float = 0.2
    max_features: int = 24

    @classmethod
    def from_trajectories(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
        *,
        max_rounds: int = 24,
        learning_rate: float = 0.2,
        max_features: int = 24,
    ) -> "GradientBoostedTabularBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(
            knowledge_graph=knowledge_graph,
            gi_symptoms=gi_symptoms,
            mh_symptoms=mh_symptoms,
            max_rounds=max_rounds,
            learning_rate=learning_rate,
            max_features=max_features,
        )

    def clone(self) -> "GradientBoostedTabularBaseline":
        return GradientBoostedTabularBaseline(
            knowledge_graph=self.knowledge_graph,
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            stumps_gi={key: list(value) for key, value in self.stumps_gi.items()},
            stumps_mh={key: list(value) for key, value in self.stumps_mh.items()},
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            patient_bias_gi=dict(self.patient_bias_gi),
            patient_bias_mh=dict(self.patient_bias_mh),
            max_rounds=self.max_rounds,
            learning_rate=self.learning_rate,
            max_features=self.max_features,
        )

    def _fit_domain(
        self,
        feature_rows: list[dict[str, float]],
        labels: dict[str, list[float]],
        symptoms: list[str],
    ) -> tuple[dict[str, float], dict[str, list[DecisionStump]]]:
        feature_scores: dict[str, float] = {}
        for features in feature_rows:
            for feature, value in features.items():
                feature_scores[feature] = feature_scores.get(feature, 0.0) + abs(value)
        top_features = {
            feature
            for feature, _score in sorted(feature_scores.items(), key=lambda item: item[1], reverse=True)[: self.max_features]
        }
        filtered_rows = [{key: value for key, value in row.items() if key in top_features} for row in feature_rows]
        thresholds_by_feature = {
            feature: _feature_quantiles([row.get(feature, 0.0) for row in filtered_rows])
            for feature in top_features
        }

        intercepts = {symptom: _logit(_mean(labels[symptom])) for symptom in symptoms}
        ensembles = {symptom: [] for symptom in symptoms}
        raw_scores = {symptom: [intercepts[symptom]] * len(filtered_rows) for symptom in symptoms}

        for symptom in symptoms:
            targets = labels[symptom]
            for _ in range(self.max_rounds):
                residuals = [target - _sigmoid(score) for target, score in zip(targets, raw_scores[symptom], strict=False)]
                best_stump: DecisionStump | None = None
                best_error = float("inf")
                for feature in top_features:
                    thresholds = thresholds_by_feature.get(feature, [0.0])
                    for threshold in thresholds:
                        left = [residual for row, residual in zip(filtered_rows, residuals, strict=False) if row.get(feature, 0.0) <= threshold]
                        right = [residual for row, residual in zip(filtered_rows, residuals, strict=False) if row.get(feature, 0.0) > threshold]
                        left_value = _mean(left)
                        right_value = _mean(right)
                        error = 0.0
                        for row, residual in zip(filtered_rows, residuals, strict=False):
                            prediction = left_value if row.get(feature, 0.0) <= threshold else right_value
                            error += (residual - prediction) ** 2
                        if error < best_error:
                            best_error = error
                            best_stump = DecisionStump(
                                feature=feature,
                                threshold=threshold,
                                left_value=left_value,
                                right_value=right_value,
                            )
                if best_stump is None:
                    break
                ensembles[symptom].append(best_stump)
                for index, row in enumerate(filtered_rows):
                    raw_scores[symptom][index] += self.learning_rate * best_stump.predict(row)
        return intercepts, ensembles

    def fit(self, trajectories: list[PatientTrajectory]) -> "GradientBoostedTabularBaseline":
        feature_rows: list[dict[str, float]] = []
        gi_labels = {symptom: [] for symptom in self.gi_symptoms}
        mh_labels = {symptom: [] for symptom in self.mh_symptoms}
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                features = _stump_features(current.food, self.knowledge_graph, previous.symptoms, previous.context)
                feature_rows.append(features)
                for symptom in self.gi_symptoms:
                    gi_labels[symptom].append(current.symptoms.gi.get(symptom, 0.0))
                for symptom in self.mh_symptoms:
                    mh_labels[symptom].append(current.symptoms.mh.get(symptom, 0.0))
        self.intercept_gi, self.stumps_gi = self._fit_domain(feature_rows, gi_labels, self.gi_symptoms)
        self.intercept_mh, self.stumps_mh = self._fit_domain(feature_rows, mh_labels, self.mh_symptoms)
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.3,
    ) -> "GradientBoostedTabularBaseline":
        adapted = self.clone()
        adapted.patient_bias_gi = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.gi_symptoms
        }
        adapted.patient_bias_mh = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del remove_families
        features = _stump_features(food, self.knowledge_graph, previous_symptoms, context)
        gi = {}
        for symptom in self.gi_symptoms:
            score = self.intercept_gi.get(symptom, 0.0) + self.patient_bias_gi.get(symptom, 0.0)
            for stump in self.stumps_gi.get(symptom, []):
                score += self.learning_rate * stump.predict(features)
            gi[symptom] = _sigmoid(score)
        mh = {}
        for symptom in self.mh_symptoms:
            score = self.intercept_mh.get(symptom, 0.0) + self.patient_bias_mh.get(symptom, 0.0)
            for stump in self.stumps_mh.get(symptom, []):
                score += self.learning_rate * stump.predict(features)
            mh[symptom] = _sigmoid(score)
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class KnowledgeGraphRuleBaseline:
    """Rule-based pathway scoring baseline without patient-specific causal parameters."""

    knowledge_graph: MechanisticKnowledgeGraph
    gi_symptoms: list[str]
    mh_symptoms: list[str]
    gi_prevalence: dict[str, float] = field(default_factory=dict)
    mh_prevalence: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_trajectories(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> "KnowledgeGraphRuleBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(knowledge_graph=knowledge_graph, gi_symptoms=gi_symptoms, mh_symptoms=mh_symptoms)

    def fit(self, trajectories: list[PatientTrajectory]) -> "KnowledgeGraphRuleBaseline":
        self.gi_prevalence = {
            symptom: _mean([o.symptoms.gi.get(symptom, 0.0) for t in trajectories for o in t.observations])
            for symptom in self.gi_symptoms
        }
        self.mh_prevalence = {
            symptom: _mean([o.symptoms.mh.get(symptom, 0.0) for t in trajectories for o in t.observations])
            for symptom in self.mh_symptoms
        }
        return self

    def adapt_to_patient(self, trajectory: PatientTrajectory, learning_rate: float = 0.0) -> "KnowledgeGraphRuleBaseline":
        del trajectory, learning_rate
        return self

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del previous_symptoms, context
        families = self.knowledge_graph.family_exposures(food, remove_families=remove_families)
        support = self.knowledge_graph.domain_support_from_pathways(
            self.knowledge_graph.pathway_activations_from_families(families)
        )
        gi = {
            symptom: min(max(self.gi_prevalence.get(symptom, 0.5) + 0.05 * support["gi"], 0.0), 1.0)
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: min(max(self.mh_prevalence.get(symptom, 0.5) + 0.05 * support["mh"], 0.0), 1.0)
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class AutoregressivePatientBaseline:
    """Per-patient autoregressive baseline used as an oracle-style ceiling proxy."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    gi_intercept: dict[str, float] = field(default_factory=dict)
    mh_intercept: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_trajectories(cls, trajectories: list[PatientTrajectory]) -> "AutoregressivePatientBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(gi_symptoms=gi_symptoms, mh_symptoms=mh_symptoms)

    def fit(self, trajectories: list[PatientTrajectory]) -> "AutoregressivePatientBaseline":
        del trajectories
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 1.0,
    ) -> "AutoregressivePatientBaseline":
        adapted = replace(self)
        adapted.gi_intercept = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.gi_symptoms
        }
        adapted.mh_intercept = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del food, context, remove_families
        gi = {
            symptom: _sigmoid(self.gi_intercept.get(symptom, 0.0) + 1.5 * previous_symptoms.gi.get(symptom, 0.0))
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: _sigmoid(self.mh_intercept.get(symptom, 0.0) + 1.5 * previous_symptoms.mh.get(symptom, 0.0))
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class PatientConditionedGRUBaseline:
    """Lightweight GRU-style sequence baseline without mechanistic causal structure."""

    gi_symptoms: list[str]
    mh_symptoms: list[str]
    feature_weights_gi: dict[str, float] = field(default_factory=dict)
    feature_weights_mh: dict[str, float] = field(default_factory=dict)
    output_weights_gi: dict[str, float] = field(default_factory=dict)
    output_weights_mh: dict[str, float] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    patient_bias_gi: dict[str, float] = field(default_factory=dict)
    patient_bias_mh: dict[str, float] = field(default_factory=dict)
    update_bias_gi: float = 0.0
    update_bias_mh: float = 0.0
    carry_weight_gi: float = 0.4
    carry_weight_mh: float = 0.4

    @classmethod
    def from_trajectories(cls, trajectories: list[PatientTrajectory]) -> "PatientConditionedGRUBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(gi_symptoms=gi_symptoms, mh_symptoms=mh_symptoms)

    def clone(self) -> "PatientConditionedGRUBaseline":
        return PatientConditionedGRUBaseline(
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            feature_weights_gi=dict(self.feature_weights_gi),
            feature_weights_mh=dict(self.feature_weights_mh),
            output_weights_gi=dict(self.output_weights_gi),
            output_weights_mh=dict(self.output_weights_mh),
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            patient_bias_gi=dict(self.patient_bias_gi),
            patient_bias_mh=dict(self.patient_bias_mh),
            update_bias_gi=self.update_bias_gi,
            update_bias_mh=self.update_bias_mh,
            carry_weight_gi=self.carry_weight_gi,
            carry_weight_mh=self.carry_weight_mh,
        )

    def _sequence_features(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
    ) -> dict[str, float]:
        return {
            **_food_features(food),
            **_context_features(context),
            **_symptom_features(previous_symptoms),
        }

    @staticmethod
    def _hidden_step(
        features: dict[str, float],
        weights: dict[str, float],
        previous_hidden: float,
        *,
        update_bias: float,
        carry_weight: float,
    ) -> tuple[float, float]:
        feature_score = _dot(weights, features)
        update_gate = _sigmoid(update_bias + 0.5 * feature_score + 0.5 * previous_hidden)
        candidate = tanh(feature_score + carry_weight * previous_hidden)
        hidden = (1.0 - update_gate) * previous_hidden + update_gate * candidate
        dh_df = (
            0.5 * update_gate * (1.0 - update_gate) * (candidate - previous_hidden)
            + update_gate * (1.0 - candidate * candidate)
        )
        return hidden, dh_df

    def fit(
        self,
        trajectories: list[PatientTrajectory],
        *,
        epochs: int = 60,
        learning_rate: float = 0.03,
    ) -> "PatientConditionedGRUBaseline":
        feature_names: set[str] = set()
        transitions: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                features = self._sequence_features(current.food, previous.symptoms, previous.context)
                feature_names.update(features)
                transitions.append((features, dict(current.symptoms.gi), dict(current.symptoms.mh)))
        self.feature_weights_gi = {name: self.feature_weights_gi.get(name, 0.0) for name in feature_names}
        self.feature_weights_mh = {name: self.feature_weights_mh.get(name, 0.0) for name in feature_names}
        for symptom in self.gi_symptoms:
            self.output_weights_gi.setdefault(symptom, 0.5)
            self.intercept_gi.setdefault(symptom, 0.0)
        for symptom in self.mh_symptoms:
            self.output_weights_mh.setdefault(symptom, 0.5)
            self.intercept_mh.setdefault(symptom, 0.0)
        if not transitions:
            return self

        for _ in range(epochs):
            hidden_gi = 0.0
            hidden_mh = 0.0
            for features, gi_labels, mh_labels in transitions:
                hidden_gi, dh_df_gi = self._hidden_step(
                    features,
                    self.feature_weights_gi,
                    hidden_gi,
                    update_bias=self.update_bias_gi,
                    carry_weight=self.carry_weight_gi,
                )
                hidden_mh, dh_df_mh = self._hidden_step(
                    features,
                    self.feature_weights_mh,
                    hidden_mh,
                    update_bias=self.update_bias_mh,
                    carry_weight=self.carry_weight_mh,
                )

                dloss_dhidden_gi = 0.0
                for symptom in self.gi_symptoms:
                    prediction = _sigmoid(self.intercept_gi[symptom] + self.output_weights_gi[symptom] * hidden_gi)
                    error = prediction - gi_labels.get(symptom, 0.0)
                    self.intercept_gi[symptom] -= learning_rate * error
                    self.output_weights_gi[symptom] -= learning_rate * error * hidden_gi
                    dloss_dhidden_gi += error * self.output_weights_gi[symptom]
                for name, value in features.items():
                    self.feature_weights_gi[name] -= learning_rate * dloss_dhidden_gi * dh_df_gi * value

                dloss_dhidden_mh = 0.0
                for symptom in self.mh_symptoms:
                    prediction = _sigmoid(self.intercept_mh[symptom] + self.output_weights_mh[symptom] * hidden_mh)
                    error = prediction - mh_labels.get(symptom, 0.0)
                    self.intercept_mh[symptom] -= learning_rate * error
                    self.output_weights_mh[symptom] -= learning_rate * error * hidden_mh
                    dloss_dhidden_mh += error * self.output_weights_mh[symptom]
                for name, value in features.items():
                    self.feature_weights_mh[name] -= learning_rate * dloss_dhidden_mh * dh_df_mh * value
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.4,
    ) -> "PatientConditionedGRUBaseline":
        adapted = self.clone()
        adapted.patient_bias_gi = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.gi_symptoms
        }
        adapted.patient_bias_mh = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.mh_symptoms
        }
        return adapted

    def _hidden_from_history(
        self,
        history: list[PatientObservation] | None,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        food: FoodItem,
    ) -> tuple[float, float]:
        hidden_gi = 0.0
        hidden_mh = 0.0
        for observation in history or []:
            features = self._sequence_features(observation.food, observation.symptoms, observation.context)
            hidden_gi, _ = self._hidden_step(
                features,
                self.feature_weights_gi,
                hidden_gi,
                update_bias=self.update_bias_gi,
                carry_weight=self.carry_weight_gi,
            )
            hidden_mh, _ = self._hidden_step(
                features,
                self.feature_weights_mh,
                hidden_mh,
                update_bias=self.update_bias_mh,
                carry_weight=self.carry_weight_mh,
            )
        current_features = self._sequence_features(food, previous_symptoms, context)
        hidden_gi, _ = self._hidden_step(
            current_features,
            self.feature_weights_gi,
            hidden_gi,
            update_bias=self.update_bias_gi,
            carry_weight=self.carry_weight_gi,
        )
        hidden_mh, _ = self._hidden_step(
            current_features,
            self.feature_weights_mh,
            hidden_mh,
            update_bias=self.update_bias_mh,
            carry_weight=self.carry_weight_mh,
        )
        return hidden_gi, hidden_mh

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
        history: list[PatientObservation] | None = None,
    ) -> RiskVector:
        del remove_families
        hidden_gi, hidden_mh = self._hidden_from_history(history, previous_symptoms, context, food)
        gi = {
            symptom: _sigmoid(self.intercept_gi.get(symptom, 0.0) + self.patient_bias_gi.get(symptom, 0.0) + self.output_weights_gi.get(symptom, 0.0) * hidden_gi)
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: _sigmoid(self.intercept_mh.get(symptom, 0.0) + self.patient_bias_mh.get(symptom, 0.0) + self.output_weights_mh.get(symptom, 0.0) * hidden_mh)
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class Food4HealthKGRetrievalBaseline:
    """KG retrieval baseline using nearest historical transitions in family/pathway space."""

    knowledge_graph: MechanisticKnowledgeGraph
    gi_symptoms: list[str]
    mh_symptoms: list[str]
    exemplars: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = field(default_factory=list)
    gi_prevalence: dict[str, float] = field(default_factory=dict)
    mh_prevalence: dict[str, float] = field(default_factory=dict)
    patient_bias_gi: dict[str, float] = field(default_factory=dict)
    patient_bias_mh: dict[str, float] = field(default_factory=dict)
    top_k: int = 12

    @classmethod
    def from_trajectories(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
        *,
        top_k: int = 12,
    ) -> "Food4HealthKGRetrievalBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(knowledge_graph=knowledge_graph, gi_symptoms=gi_symptoms, mh_symptoms=mh_symptoms, top_k=top_k)

    def _retrieval_query(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
    ) -> dict[str, float]:
        return {
            **_family_features(food, self.knowledge_graph),
            **_symptom_features(previous_symptoms),
            **_context_features(context),
        }

    def fit(self, trajectories: list[PatientTrajectory]) -> "Food4HealthKGRetrievalBaseline":
        gi_values = {symptom: [] for symptom in self.gi_symptoms}
        mh_values = {symptom: [] for symptom in self.mh_symptoms}
        exemplars: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                query = self._retrieval_query(current.food, previous.symptoms, previous.context)
                next_gi = dict(current.symptoms.gi)
                next_mh = dict(current.symptoms.mh)
                exemplars.append((query, next_gi, next_mh))
                for symptom in self.gi_symptoms:
                    gi_values[symptom].append(next_gi.get(symptom, 0.0))
                for symptom in self.mh_symptoms:
                    mh_values[symptom].append(next_mh.get(symptom, 0.0))
        self.exemplars = exemplars
        self.gi_prevalence = {symptom: _mean(values) for symptom, values in gi_values.items()}
        self.mh_prevalence = {symptom: _mean(values) for symptom, values in mh_values.items()}
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.3,
    ) -> "Food4HealthKGRetrievalBaseline":
        adapted = replace(self)
        adapted.patient_bias_gi = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - self.gi_prevalence.get(symptom, 0.5))
            for symptom in self.gi_symptoms
        }
        adapted.patient_bias_mh = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - self.mh_prevalence.get(symptom, 0.5))
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del remove_families
        query = self._retrieval_query(food, previous_symptoms, context)
        ranked = sorted(
            (
                (_cosine_similarity(query, exemplar_query), next_gi, next_mh)
                for exemplar_query, next_gi, next_mh in self.exemplars
            ),
            key=lambda item: item[0],
            reverse=True,
        )[: self.top_k]
        support = self.knowledge_graph.domain_support_from_pathways(
            self.knowledge_graph.pathway_activations_from_families(self.knowledge_graph.family_exposures(food))
        )
        if not ranked:
            gi = {
                symptom: min(max(self.gi_prevalence.get(symptom, 0.5) + 0.05 * support.get("gi", 0.0) + self.patient_bias_gi.get(symptom, 0.0), 0.0), 1.0)
                for symptom in self.gi_symptoms
            }
            mh = {
                symptom: min(max(self.mh_prevalence.get(symptom, 0.5) + 0.05 * support.get("mh", 0.0) + self.patient_bias_mh.get(symptom, 0.0), 0.0), 1.0)
                for symptom in self.mh_symptoms
            }
            return RiskVector(gi=gi, mh=mh)
        weighted_total = sum(max(score, 0.0) + 1e-6 for score, _next_gi, _next_mh in ranked)
        gi = {}
        mh = {}
        for symptom in self.gi_symptoms:
            weighted = sum((max(score, 0.0) + 1e-6) * next_gi.get(symptom, 0.0) for score, next_gi, _next_mh in ranked) / weighted_total
            gi[symptom] = min(max(weighted + self.patient_bias_gi.get(symptom, 0.0), 0.0), 1.0)
        for symptom in self.mh_symptoms:
            weighted = sum((max(score, 0.0) + 1e-6) * next_mh.get(symptom, 0.0) for score, _next_gi, next_mh in ranked) / weighted_total
            mh[symptom] = min(max(weighted + self.patient_bias_mh.get(symptom, 0.0), 0.0), 1.0)
        return RiskVector(gi=gi, mh=mh)


@dataclass(slots=True)
class PersonalizedCausalGraphBaseline:
    """Simplified personalized causal competitor with direct family/context coupling."""

    knowledge_graph: MechanisticKnowledgeGraph
    gi_symptoms: list[str]
    mh_symptoms: list[str]
    weights_gi: dict[str, dict[str, float]] = field(default_factory=dict)
    weights_mh: dict[str, dict[str, float]] = field(default_factory=dict)
    intercept_gi: dict[str, float] = field(default_factory=dict)
    intercept_mh: dict[str, float] = field(default_factory=dict)
    patient_bias_gi: dict[str, float] = field(default_factory=dict)
    patient_bias_mh: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_trajectories(
        cls,
        trajectories: list[PatientTrajectory],
        knowledge_graph: MechanisticKnowledgeGraph,
    ) -> "PersonalizedCausalGraphBaseline":
        gi_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.gi})
        mh_symptoms = sorted({name for t in trajectories for o in t.observations for name in o.symptoms.mh})
        return cls(knowledge_graph=knowledge_graph, gi_symptoms=gi_symptoms, mh_symptoms=mh_symptoms)

    def clone(self) -> "PersonalizedCausalGraphBaseline":
        return PersonalizedCausalGraphBaseline(
            knowledge_graph=self.knowledge_graph,
            gi_symptoms=list(self.gi_symptoms),
            mh_symptoms=list(self.mh_symptoms),
            weights_gi=_copy_nested_dict(self.weights_gi),
            weights_mh=_copy_nested_dict(self.weights_mh),
            intercept_gi=dict(self.intercept_gi),
            intercept_mh=dict(self.intercept_mh),
            patient_bias_gi=dict(self.patient_bias_gi),
            patient_bias_mh=dict(self.patient_bias_mh),
        )

    def _features(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
    ) -> dict[str, float]:
        return {
            **_family_features(food, self.knowledge_graph),
            **_symptom_features(previous_symptoms),
            **_context_features(context),
        }

    def fit(
        self,
        trajectories: list[PatientTrajectory],
        *,
        epochs: int = 80,
        learning_rate: float = 0.05,
        l2_penalty: float = 0.01,
    ) -> "PersonalizedCausalGraphBaseline":
        feature_space: set[str] = set()
        transitions: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = []
        for trajectory in trajectories:
            ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
            for previous, current in zip(ordered, ordered[1:], strict=False):
                features = self._features(current.food, previous.symptoms, previous.context)
                feature_space.update(features)
                transitions.append((features, dict(current.symptoms.gi), dict(current.symptoms.mh)))
        for symptom in self.gi_symptoms:
            self.weights_gi.setdefault(symptom, {})
            for feature in feature_space:
                self.weights_gi[symptom].setdefault(feature, 0.0)
            self.intercept_gi.setdefault(symptom, 0.0)
        for symptom in self.mh_symptoms:
            self.weights_mh.setdefault(symptom, {})
            for feature in feature_space:
                self.weights_mh[symptom].setdefault(feature, 0.0)
            self.intercept_mh.setdefault(symptom, 0.0)

        for _ in range(epochs):
            for features, gi_labels, mh_labels in transitions:
                for symptom in self.gi_symptoms:
                    linear = self.intercept_gi[symptom] + _dot(self.weights_gi[symptom], features)
                    prediction = _sigmoid(linear)
                    error = prediction - gi_labels.get(symptom, 0.0)
                    self.intercept_gi[symptom] -= learning_rate * error
                    for feature, value in features.items():
                        self.weights_gi[symptom][feature] -= learning_rate * (
                            error * value + l2_penalty * self.weights_gi[symptom][feature]
                        )
                for symptom in self.mh_symptoms:
                    linear = self.intercept_mh[symptom] + _dot(self.weights_mh[symptom], features)
                    prediction = _sigmoid(linear)
                    error = prediction - mh_labels.get(symptom, 0.0)
                    self.intercept_mh[symptom] -= learning_rate * error
                    for feature, value in features.items():
                        self.weights_mh[symptom][feature] -= learning_rate * (
                            error * value + l2_penalty * self.weights_mh[symptom][feature]
                        )
        return self

    def adapt_to_patient(
        self,
        trajectory: PatientTrajectory,
        learning_rate: float = 0.4,
    ) -> "PersonalizedCausalGraphBaseline":
        adapted = self.clone()
        adapted.patient_bias_gi = {
            symptom: learning_rate * (_mean([obs.symptoms.gi.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.gi_symptoms
        }
        adapted.patient_bias_mh = {
            symptom: learning_rate * (_mean([obs.symptoms.mh.get(symptom, 0.0) for obs in trajectory.observations]) - 0.5)
            for symptom in self.mh_symptoms
        }
        return adapted

    def predict_next_risk(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        remove_families: set[str] | None = None,
    ) -> RiskVector:
        del remove_families
        features = self._features(food, previous_symptoms, context)
        gi = {
            symptom: _sigmoid(
                self.intercept_gi.get(symptom, 0.0)
                + self.patient_bias_gi.get(symptom, 0.0)
                + _dot(self.weights_gi.get(symptom, {}), features)
            )
            for symptom in self.gi_symptoms
        }
        mh = {
            symptom: _sigmoid(
                self.intercept_mh.get(symptom, 0.0)
                + self.patient_bias_mh.get(symptom, 0.0)
                + _dot(self.weights_mh.get(symptom, {}), features)
            )
            for symptom in self.mh_symptoms
        }
        return RiskVector(gi=gi, mh=mh)


def make_proposal_baselines(
    trajectories: list[PatientTrajectory],
    knowledge_graph: MechanisticKnowledgeGraph,
) -> dict[str, object]:
    lr_fg = PopulationLinearBaseline.from_trajectories(
        trajectories,
        use_previous_gi=False,
        use_previous_mh=False,
        use_context=False,
    ).fit(trajectories)
    lasso_ml = PopulationLinearBaseline.from_trajectories(
        trajectories,
        use_previous_gi=False,
        use_previous_mh=False,
        use_context=True,
        l1_penalty=0.01,
    ).fit(trajectories)
    pcf = PersonalizedCollaborativeFilteringBaseline.from_trajectories(trajectories).fit(trajectories)
    pseq = PopulationLinearBaseline.from_trajectories(
        trajectories,
        use_previous_gi=True,
        use_previous_mh=True,
        use_context=True,
    ).fit(trajectories)
    gbt_tabular = GradientBoostedTabularBaseline.from_trajectories(
        trajectories,
        knowledge_graph,
    ).fit(trajectories)
    kg_rule = KnowledgeGraphRuleBaseline.from_trajectories(trajectories, knowledge_graph).fit(trajectories)
    ar_ps = AutoregressivePatientBaseline.from_trajectories(trajectories).fit(trajectories)
    elastic_net = PopulationLinearBaseline.from_trajectories(
        trajectories,
        use_previous_gi=True,
        use_previous_mh=True,
        use_context=True,
        l1_penalty=0.01,
    ).fit(trajectories)
    pgru = PatientConditionedGRUBaseline.from_trajectories(trajectories).fit(trajectories)
    food4healthkg = Food4HealthKGRetrievalBaseline.from_trajectories(trajectories, knowledge_graph).fit(trajectories)
    pcgr = PersonalizedCausalGraphBaseline.from_trajectories(trajectories, knowledge_graph).fit(trajectories)
    return {
        "lr_fg": lr_fg,
        "lasso_ml": lasso_ml,
        "pcf": pcf,
        "pseq": pseq,
        "gbt_tabular": gbt_tabular,
        "kg_rule": kg_rule,
        "ar_ps": ar_ps,
        "elastic_net": elastic_net,
        "pgru": pgru,
        "food4healthkg": food4healthkg,
        "pcgr": pcgr,
    }
