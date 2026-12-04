"""Oracle-only state and independent structural equations. No fitted-model imports."""
from dataclasses import dataclass
from math import exp, sqrt

import numpy as np

RECOMMENDATION_LABEL_VERSION = "expected_joint_burden_v2"
_NOISE_NODES, _NOISE_WEIGHTS = np.polynomial.hermite.hermgauss(64)
_NOISE_WEIGHTS = _NOISE_WEIGHTS / sqrt(np.pi)

from ..schemas import FoodItem, SymptomState
from .config import SimulatorConfig
from .foods import food_graph


@dataclass(frozen=True, slots=True)
class PatientOracle:
    baseline_gi: float
    baseline_mh: float
    gi_persistence: float
    mh_persistence: float
    food_sensitivity: float
    noise_scale: float
    context_sensitivity: float
    preference: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TransitionOracle:
    patient_id: str
    target_index: int
    previous_gi: float
    previous_mh: float
    context: float
    noise_gi: float
    noise_mh: float
    action_id: str
    behavior_probabilities: dict[str, float]
    selected_probability: float


def _structural_logits(config: SimulatorConfig, patient: PatientOracle,
                       transition: TransitionOracle, food: FoodItem):
    """Conditional means before future Gaussian logit noise."""
    p = food_graph().pathway_activations(food)
    p1, p2 = p["synthetic_p1"], p["synthetic_p2"]
    g, m, c = transition.previous_gi, transition.previous_mh, config.coupling
    gi = (patient.baseline_gi + patient.gi_persistence * g
          + patient.food_sensitivity * (config.food_effect_gi[0] * p1 + config.food_effect_gi[1] * p2)
          + patient.context_sensitivity * transition.context
          + c.mh_to_gi_direct * m + c.mh_to_gi_mediated * m * p1)
    mh = (patient.baseline_mh + patient.mh_persistence * m
          + patient.food_sensitivity * (config.food_effect_mh[0] * p1 + config.food_effect_mh[1] * p2)
          + patient.context_sensitivity * transition.context
          + c.gi_to_mh_direct * g + c.gi_to_mh_mediated * g * p2)
    return gi, mh


def structural_outcome(config: SimulatorConfig, patient: PatientOracle,
                       transition: TransitionOracle, food: FoodItem) -> SymptomState:
    """Soft symptom severities with the recorded realized Gaussian noise."""
    gi, mh = _structural_logits(config, patient, transition, food)
    gi += transition.noise_gi
    mh += transition.noise_mh
    sigmoid = lambda x: 1.0 / (1.0 + exp(-max(-700.0, min(700.0, x))))
    return SymptomState(gi={"abdominal_pain": sigmoid(gi)}, mh={"fatigue": sigmoid(mh)})


def counterfactual(config: SimulatorConfig, patient: PatientOracle,
                   transition: TransitionOracle, alternative_food: FoodItem) -> SymptomState:
    """Change only food. Immutable oracle record retains both realized noises.

    The MVP is first-order Markov: earlier history has no additional structural
    effect conditional on the stored previous state; no history is resimulated.
    """
    return structural_outcome(config, patient, transition, alternative_food)


def oracle_recommendation_label(config: SimulatorConfig, patient: PatientOracle,
                               transition: TransitionOracle, foods: list[FoodItem],
                               alpha: float = 0.5, *,
                               noise_mode: str = "expected") -> dict[str, object]:
    """Minimize expected joint burden conditional on the pre-decision state.

    Integrate each sigmoid over future Gaussian noise using deterministic
    64-point Gauss-Hermite quadrature. Setting noise to zero is not equivalent.
    ``realized`` retains the historical hindsight oracle for diagnostics only.
    """
    if noise_mode not in ("expected", "realized"):
        raise ValueError("noise_mode must be expected or realized")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    scores = {}
    outcomes = {}
    for food in foods:
        if noise_mode == "realized":
            outcome = counterfactual(config, patient, transition, food)
            gi = sum(outcome.gi.values()) / max(len(outcome.gi), 1)
            mh = sum(outcome.mh.values()) / max(len(outcome.mh), 1)
        else:
            logits = np.asarray(_structural_logits(config, patient, transition, food))
            draws = logits[:, None] + sqrt(2.0) * patient.noise_scale * _NOISE_NODES
            gi, mh = (1.0 / (1.0 + np.exp(-np.clip(draws, -700, 700)))) @ _NOISE_WEIGHTS
            gi, mh = float(gi), float(mh)
        outcomes[food.food_id] = {"gi_burden": gi, "mh_burden": mh}
        scores[food.food_id] = alpha * gi + (1.0 - alpha) * mh
    chosen = min(scores, key=lambda food_id: (scores[food_id], food_id))
    return {"objective": "weighted_joint_burden", "alpha": alpha,
            "label_version": RECOMMENDATION_LABEL_VERSION if noise_mode == "expected" else "realized_joint_burden_v1",
            "noise_mode": noise_mode,
            "candidate_objectives": scores, "candidate_outcomes": outcomes,
            "optimal_food_id": chosen, "optimal_objective": scores[chosen]}
