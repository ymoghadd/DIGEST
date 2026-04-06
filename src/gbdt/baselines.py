from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import exp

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
        elif isinstance(value, str) and value:
            features[f"meta::{key}::{value}"] = 1.0
    return features


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    shared_keys = set(left).intersection(right)
    return sum(left[key] * right[key] for key in shared_keys)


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
                    features.update({f"context::{k}": v for k, v in current.context.values.items()})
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
    kg_rule = KnowledgeGraphRuleBaseline.from_trajectories(trajectories, knowledge_graph).fit(trajectories)
    ar_ps = AutoregressivePatientBaseline.from_trajectories(trajectories).fit(trajectories)
    return {
        "lr_fg": lr_fg,
        "lasso_ml": lasso_ml,
        "pcf": pcf,
        "pseq": pseq,
        "kg_rule": kg_rule,
        "ar_ps": ar_ps,
    }
