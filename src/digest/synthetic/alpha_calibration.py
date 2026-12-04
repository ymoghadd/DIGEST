"""Optional train-only global GI/MH objective-weight fitting."""
from __future__ import annotations

import numpy as np

from ..recommender import DigestRecommender
from .foods import food_library
from .oracle import oracle_recommendation_label
from . import hierarchical_residual


def _huber(x, delta=1.0):
    return 0.5 * x * x if abs(x) <= delta else delta * (abs(x) - 0.5 * delta)


def _training_pairs(dataset, train, model, prior, oracle_alpha=0.5):
    foods = food_library()
    pairs = []
    for trajectory in train:
        for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
            previous = trajectory.observations[index - 1]
            prefix = trajectory.observations[:index]
            adapted = hierarchical_residual.adapt(model, type(trajectory)(trajectory.patient_id, prefix), prior)
            gi = {}; mh = {}
            for food in foods:
                risk = adapted.rollout_do_risk([food], previous.symptoms, previous.context, history=prefix)[0]
                gi[food.food_id] = sum(risk.gi.values()) / max(len(risk.gi), 1)
                mh[food.food_id] = sum(risk.mh.values()) / max(len(risk.mh), 1)
            label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, foods, oracle_alpha)
            preferred = label["optimal_food_id"]
            for food in foods:
                if food.food_id == preferred:
                    continue
                pairs.append((gi[food.food_id] - gi[preferred], mh[food.food_id] - mh[preferred],
                              label["candidate_objectives"][food.food_id] - label["candidate_objectives"][preferred]))
    return np.asarray(pairs, dtype=float)


def fit_global_alpha(dataset, train, model, prior, regularization=0.1, oracle_alpha=0.5):
    """Fit one shared alpha on train-patient pair margins; default is exactly .5."""
    pairs = _training_pairs(dataset, train, model, prior, oracle_alpha)
    if not len(pairs):
        return 0.5
    # Small deterministic grid avoids an optimizer becoming another model.
    candidates = np.linspace(0.0, 1.0, 101)
    losses = []
    for alpha in candidates:
        margins = alpha * pairs[:, 0] + (1 - alpha) * pairs[:, 1]
        loss = np.mean([_huber(m - target) for m, target in zip(margins, pairs[:, 2])])
        loss += regularization * (alpha - 0.5) ** 2
        losses.append(loss)
    return float(candidates[int(np.argmin(losses))])
