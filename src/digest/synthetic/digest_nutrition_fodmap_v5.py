"""DIGEST model used by the 1,000-patient nutrition/FODMAP v5 runs.

The population transition has 147 coefficients per outcome: 11 shared
state/context/baseline features, 16 menu-centered food descriptors, and 120
pairwise food terms. A factual-prefix online ridge model adapts the 16 food
responses for each patient. Fitting and selection use factual outcomes only.
"""
from __future__ import annotations

import numpy as np

POPULATION_FEATURE_COUNT = 147
PATIENT_FEATURE_COUNT = 16
PATIENT_METHODS = ("online_ridge", "none")
DEFAULT_PATIENT_METHOD = "online_ridge"
POPULATION_RIDGES = (10.0, 100.0)
ONLINE_RIDGE_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def logit(x):
    p = np.clip(np.asarray(x, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def catalog_features(catalog):
    """Return 16 centered, non-aggregate food descriptors and their names."""
    names = list(catalog["feature_names"])
    features = np.asarray(catalog["standardized_features"], dtype=float)[:, :-1]
    if features.shape[1] != PATIENT_FEATURE_COUNT:
        raise ValueError(f"Expected 16 named food descriptors, got {features.shape}")
    return features - features.mean(axis=0, keepdims=True), names[:-1]


def design(state, context, drivers, foods):
    """Build the 147 candidate-food features for one decision."""
    state_logit = logit(state)
    common = np.r_[1.0, state_logit, np.tanh(state_logit),
                   state_logit[0] * state_logit[1], float(context), drivers]
    foods = np.asarray(foods, dtype=float)
    pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
    food_terms = np.concatenate((foods, foods[:, pair_i] * foods[:, pair_j]), axis=1)
    food_terms -= food_terms.mean(axis=0, keepdims=True)
    result = np.c_[np.broadcast_to(common, (len(foods), len(common))), food_terms]
    if result.shape[1] != POPULATION_FEATURE_COUNT:
        raise ValueError(f"Expected 147 design columns, got {result.shape[1]}")
    return result


def fit_population(raw, contexts, actions, train_ids, foods, ridge):
    """Fit population ridge on factual transitions from training patients."""
    rows, targets = [], []
    for patient in train_ids:
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        for t in range(raw.shape[1] - 1):
            x = design(raw[patient, t, -2:], contexts[patient, t, 0],
                       drivers, foods)[int(actions[patient, t + 1])]
            rows.append(x)
            targets.append(logit(raw[patient, t + 1, -2:]))
    x, y = np.asarray(rows), np.asarray(targets)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    xs = (x - center) / scale
    penalty = np.eye(xs.shape[1]) * float(ridge)
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(xs.T @ xs + penalty, xs.T @ y)
    noise = np.maximum((y - xs @ weights).var(axis=0), 0.03)
    return {"center": center, "scale": scale, "weights": weights,
            "noise": noise, "ridge": float(ridge), "train_rows": int(len(y)),
            "feature_count": int(xs.shape[1])}


def predict(raw, contexts, actions, ids, foods, fit, patient_lambda,
            method=DEFAULT_PATIENT_METHOD):
    """Predict candidates before adding each patient's current outcome."""
    if method not in PATIENT_METHODS:
        raise ValueError(f"Unknown patient adaptation method: {method}")
    out = np.empty((len(ids), raw.shape[1] - 1, len(foods), 2), dtype=np.float32)
    for row, patient in enumerate(ids):
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        history_x, history_y = [], []
        for t in range(raw.shape[1] - 1):
            d = design(raw[patient, t, -2:], contexts[patient, t, 0], drivers, foods)
            population = ((d - fit["center"]) / fit["scale"]) @ fit["weights"]
            correction = np.zeros((len(foods), 2))
            if method == "online_ridge" and history_x:
                fx, fy = np.asarray(history_x), np.asarray(history_y)
                coef = np.linalg.solve(
                    fx.T @ fx + patient_lambda * np.eye(foods.shape[1]), fx.T @ fy)
                correction = foods @ coef
            out[row, t] = sigmoid(
                (population + correction) /
                np.sqrt(1 + np.pi * fit["noise"][None, :] / 8))
            action = int(actions[patient, t + 1])
            if method == "online_ridge":
                history_x.append(foods[action].copy())
                history_y.append(logit(raw[patient, t + 1, -2:]) - population[action])
    return out


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None],
                    np.arange(pred.shape[1])[None, :],
                    actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))


def predict_population_only(raw, contexts, actions, ids, foods, fit):
    """Apply the fitted DIGEST population heads without patient adaptation."""
    return predict(raw, contexts, actions, ids, foods, fit, patient_lambda=1.0,
                   method="none")
