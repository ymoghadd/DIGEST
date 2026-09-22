"""Low-rank shared-plus-candidate counterfactual response heads."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..schemas import RiskVector
from .foods import food_library
from .oracle import oracle_recommendation_label

FOODS = food_library()
FOOD_IDS = tuple(f.food_id for f in FOODS)

def design(food, previous, base, prefix_length):
    previous = getattr(previous, "symptoms", previous)
    gi = float(previous.gi.get("abdominal_pain", 0.0))
    mh = float(previous.mh.get("fatigue", 0.0))
    return np.asarray([1.0, gi, mh, gi - mh, math.log1p(prefix_length),
                       food.compounds.get("synthetic_c1", 0.0),
                       food.compounds.get("synthetic_c2", 0.0),
                       float(base.gi.get("abdominal_pain", 0.5)),
                       float(base.mh.get("fatigue", 0.5))], dtype=float)

@dataclass
class CounterfactualHeadModel:
    base_model: object
    shared: np.ndarray
    interaction: np.ndarray
    embedding: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    version: str = "counterfactual_heads_v1"

    def __getattr__(self, name):
        return getattr(self.base_model, name)

    def _correction(self, food_index, x):
        z = (np.asarray(x) - self.feature_mean) / self.feature_scale
        return z @ self.shared + np.einsum("f,frd,r->d", z, self.interaction, self.embedding[food_index])

    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
        base = self.base_model.rollout_do_risk(foods, previous_symptoms, context, history=history)
        values = []
        for food, risk in zip(foods, base):
            correction = self._correction(FOOD_IDS.index(food.food_id), design(food, previous_symptoms, risk, len(history or [])))
            gi = dict(risk.gi); mh = dict(risk.mh)
            gi["abdominal_pain"] = float(np.clip(gi["abdominal_pain"] + correction[0], 0.0, 1.0))
            mh["fatigue"] = float(np.clip(mh["fatigue"] + correction[1], 0.0, 1.0))
            values.append(RiskVector(gi=gi, mh=mh))
        return values

def fit_counterfactual_heads(dataset, train, model, ridge=0.1, steps=80, learning_rate=0.02):
    """Fit all-food oracle response heads on training patients only."""
    rows = []
    for trajectory in train:
        for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
            previous = trajectory.observations[index - 1]
            history = trajectory.observations[:index]
            base = model.rollout_do_risk(FOODS, previous.symptoms, previous.context, history=history)
            label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, FOODS, 0.5)
            for j, (food, risk) in enumerate(zip(FOODS, base)):
                x = design(food, previous, risk, index)
                target = np.asarray([label["candidate_outcomes"][food.food_id]["gi_burden"] - risk.gi["abdominal_pain"],
                                     label["candidate_outcomes"][food.food_id]["mh_burden"] - risk.mh["fatigue"]])
                rows.append((j, x, target))
    raw = np.asarray([row[1] for row in rows])
    mean = raw.mean(axis=0); scale = raw.std(axis=0); scale[scale < 1e-6] = 1.0
    X = (raw - mean) / scale
    shared = np.zeros((X.shape[1], 2)); interaction = np.zeros((X.shape[1], 2, 2))
    embedding = np.random.default_rng(314159).normal(0.0, 0.05, (len(FOODS), 2))
    for _ in range(steps):
        gs = np.zeros_like(shared); gu = np.zeros_like(interaction); ge = np.zeros_like(embedding)
        for n, (j, _, target) in enumerate(rows):
            z = X[n]
            pred = z @ shared + np.einsum("f,frd,r->d", z, interaction, embedding[j])
            deriv = np.clip(pred - target, -1.0, 1.0)
            gs += np.outer(z, deriv)
            gu += np.einsum("f,r,d->frd", z, embedding[j], deriv)
            ge[j] += np.einsum("f,frd,d->r", z, interaction, deriv)
        n = max(len(rows), 1)
        shared -= learning_rate * (gs / n + ridge * shared)
        interaction -= learning_rate * (gu / n + ridge * interaction)
        embedding -= learning_rate * (ge / n + ridge * embedding)
    return CounterfactualHeadModel(model, shared, interaction, embedding, mean, scale)
