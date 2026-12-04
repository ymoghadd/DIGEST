"""Small global calibration gates for hierarchical residual objectives."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .foods import food_library
from .oracle import oracle_recommendation_label


FOOD_IDS = tuple(food.food_id for food in food_library())


def _logit(x: float) -> float:
    x = min(max(float(x), 1e-6), 1 - 1e-6)
    return math.log(x / (1 - x))


def feature_vector(food_id, previous, prefix_length, population, correction):
    gi = float(previous.symptoms.gi.get("abdominal_pain", 0.0))
    mh = float(previous.symptoms.mh.get("fatigue", 0.0))
    pop = float(population)
    corr = float(correction)
    return np.asarray([gi, mh, gi - mh, math.log1p(prefix_length), pop, corr,
                       *[float(food_id == candidate) for candidate in FOOD_IDS]], dtype=float)


@dataclass
class GlobalResidualGate:
    """Linear sigmoid gate shared by all patients and posterior adapters."""

    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    regularization: float
    lower: float = 0.75
    upper: float = 1.25
    version: str = "global_residual_gate_v1"

    def gate(self, features):
        x = (np.asarray(features, dtype=float) - self.mean) / self.scale
        return self.lower + (self.upper - self.lower) / (1.0 + np.exp(-np.clip(float(x @ self.weights), -40, 40)))

    def calibrated(self, population, adapted, features):
        correction = float(adapted) - float(population)
        return float(population) + self.gate(features) * correction

    def to_dict(self):
        return {"version": self.version, "weights": self.weights.tolist(),
                "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "regularization": float(self.regularization),
                "lower": float(self.lower), "upper": float(self.upper)}


def _huber(error, delta=1.0):
    value = abs(error)
    return (0.5 * error * error, error) if value <= delta else (delta * (value - 0.5 * delta), delta * (1 if error > 0 else -1))


def fit_global_gate(examples, regularization=0.1, steps=20, learning_rate=0.03, lower=0.75, upper=1.25):
    """Fit a train-only gate to oracle pair margins using Huber loss."""
    if not examples:
        raise ValueError("Global residual gate requires training examples")
    raw = np.asarray([features for e in examples for pair in e["pairs"]
                      for features in (pair["alternative_features"], pair["preferred_features"])], dtype=float)
    mean = raw.mean(axis=0); scale = raw.std(axis=0); scale[scale < 1e-6] = 1.0
    x = (raw - mean) / scale
    # sigmoid(0)=1/2 gives the requested initial gate of one.
    weights = np.zeros(x.shape[1], dtype=float)
    order = np.arange(len(examples))
    for _ in range(steps):
        gradient = np.zeros_like(weights)
        offset = 0
        for idx in order:
            ex = examples[idx]
            local_pairs = ex["pairs"]
            gates = []
            pair_x = []
            for pair in local_pairs:
                alt_x, pref_x = x[offset:offset + 2]
                offset += 2
                pair_x.append((alt_x, pref_x))
                gates.append((lower + (upper - lower) / (1 + np.exp(-np.clip(float(alt_x @ weights), -40, 40))),
                              lower + (upper - lower) / (1 + np.exp(-np.clip(float(pref_x @ weights), -40, 40)))))
            margins = []
            for pair, (alt_gate, pref_gate) in zip(local_pairs, gates):
                margins.append(pair["population_margin"] + alt_gate * pair["alternative_residual"] - pref_gate * pair["preferred_residual"])
            hardest = int(np.argmin(margins))
            selected = list(range(len(local_pairs))) + [hardest]
            local = np.zeros_like(weights)
            for j in selected:
                pair = local_pairs[j]; (alt_gate, pref_gate) = gates[j]; alt_x, pref_x = pair_x[j]
                error = pair["population_margin"] + alt_gate * pair["alternative_residual"] - pref_gate * pair["preferred_residual"] - pair["oracle_margin"]
                _, derivative = _huber(error)
                alt_dg = (upper - lower) * ((alt_gate - lower) / (upper - lower)) * (1 - (alt_gate - lower) / (upper - lower)) * alt_x
                pref_dg = (upper - lower) * ((pref_gate - lower) / (upper - lower)) * (1 - (pref_gate - lower) / (upper - lower)) * pref_x
                local += derivative * (pair["alternative_residual"] * alt_dg - pair["preferred_residual"] * pref_dg) / len(selected)
                local += 2 * regularization * ((alt_gate - 1.0) * alt_x + (pref_gate - 1.0) * pref_x) / len(selected)
            gradient += local
        gradient /= len(order)
        weights -= learning_rate * gradient
    return GlobalResidualGate(weights=weights, mean=mean, scale=scale, regularization=regularization, lower=lower, upper=upper, version=("context_residual_gate_v1" if (lower, upper) == (0.5, 1.5) else "global_residual_gate_v1"))


def train_examples(dataset, train, model, prior):
    """Build oracle pair-margin examples using only training patients."""
    from . import hierarchical_residual as residual
    examples = []
    foods = food_library()
    for trajectory in train:
        for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
            previous = trajectory.observations[index - 1]
            prefix = trajectory.observations[:index]
            adapted = residual.adapt(model, type(trajectory)(trajectory.patient_id, prefix), prior)
            population_values = model.rollout_do_risk(foods, previous.symptoms, previous.context, history=prefix)
            adapted_values = adapted.predict if hasattr(adapted, "predict") else adapted.rollout_do_risk
            label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, foods)
            pop_obj = {}; adapted_obj = {}; features = {}
            from digest.recommender import DigestRecommender
            pop_scores = DigestRecommender(model=model, alpha=0.5, rollout_horizon=1, use_anchor_delta_objective=False).recommend(foods, previous.symptoms, previous.context, history=prefix)
            adapt_scores = DigestRecommender(model=adapted, alpha=0.5, rollout_horizon=1, use_anchor_delta_objective=False).recommend(foods, previous.symptoms, previous.context, history=prefix)
            pop_obj = {s.food.food_id: s.objective for s in pop_scores.ranked_candidates}
            adapted_obj = {s.food.food_id: s.objective for s in adapt_scores.ranked_candidates}
            for food in foods:
                fid = food.food_id
                features[fid] = feature_vector(fid, previous, index, pop_obj[fid], adapted_obj[fid] - pop_obj[fid])
            preferred = label["optimal_food_id"]
            pairs = []
            for alternative in foods:
                if alternative.food_id == preferred: continue
                aid = alternative.food_id
                pairs.append({"population_margin": pop_obj[aid] - pop_obj[preferred],
                              "alternative_residual": adapted_obj[aid] - pop_obj[aid],
                              "preferred_residual": adapted_obj[preferred] - pop_obj[preferred],
                              "oracle_margin": label["candidate_objectives"][aid] - label["candidate_objectives"][preferred],
                              "preferred": preferred, "alternative": aid,
                              "alternative_features": features[aid], "preferred_features": features[preferred]})
            examples.append({"feature_map": features, "pairs": pairs})
    return examples
