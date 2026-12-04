from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class FoodItem:
    """Food represented as compound exposures."""

    food_id: str
    name: str
    compounds: dict[str, float]
    metadata: dict[str, float | str] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class SymptomState:
    """Binary or scalar symptom state keyed by symptom name."""

    gi: dict[str, float] = field(default_factory=dict)
    mh: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ContextFeatures:
    """Observed context at a decision point."""

    values: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class PatientObservation:
    """One longitudinal observation for a patient."""

    time_index: int
    food: FoodItem
    symptoms: SymptomState
    context: ContextFeatures = field(default_factory=ContextFeatures)


@dataclass(slots=True, frozen=True)
class PatientTrajectory:
    """Ordered observations for a single patient."""

    patient_id: str
    observations: list[PatientObservation]


@dataclass(slots=True, frozen=True)
class RiskVector:
    """Predicted joint risk for the next step."""

    gi: dict[str, float]
    mh: dict[str, float]
    gi_burden: float | None = None
    mh_burden: float | None = None

    def aggregate(self) -> tuple[float, float]:
        gi_total = self.gi_burden if self.gi_burden is not None else sum(self.gi.values()) / max(len(self.gi), 1)
        mh_total = self.mh_burden if self.mh_burden is not None else sum(self.mh.values()) / max(len(self.mh), 1)
        return gi_total, mh_total


@dataclass(slots=True, frozen=True)
class CandidateFoodScore:
    """Rankable score for one candidate food."""

    food: FoodItem
    risk: RiskVector
    objective: float
    family_exposures: dict[str, float]
    pathway_activations: dict[str, float]


@dataclass(slots=True, frozen=True)
class FoodSubstitution:
    """Candidate substitution from a higher-risk food to a lower-risk alternative."""

    source_food: FoodItem
    alternative_food: FoodItem
    removed_families: list[str]
    gi_risk_delta: float
    mh_risk_delta: float
    rationale: str


@dataclass(slots=True, frozen=True)
class Recommendation:
    """Final recommendation output."""

    chosen_food: FoodItem
    ranked_candidates: list[CandidateFoodScore]
    explanation: str
    substitutions: list[FoodSubstitution] = field(default_factory=list)
    selection_source: str = "model"
    llm_rationale: str | None = None
