"""Paper-associated 195-feature DIGEST transition model for nutrition/FODMAP v5.

This is the model architecture associated with the paper's reported 39.5%
Top-1 oracle agreement result (mean top-1 regret 0.02132), documented in the
archived comparison at
``comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5_1000_patients/all_models/``.
Its population transition has 195 features and uses factual-prefix online
ridge personalization. It is retained as the explicit paper/reproduction
implementation. The current trimmed 147-feature implementation is in
:mod:`digest_nutrition_fodmap_v5`; that is a later code version and is not the
architecture associated with the paper results. Both models fit from factual
transitions only.
"""
from __future__ import annotations

import numpy as np

PATIENT_METHODS = ("online_ridge", "none")
DEFAULT_PATIENT_METHOD = "online_ridge"
POPULATION_RIDGES = (10.0, 100.0)
ONLINE_RIDGE_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
POPULATION_FEATURE_COUNT = 195
PATIENT_FEATURE_COUNT = 16
MODEL_VARIANT = "paper_associated_195_feature_digest"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def logit(x):
    p = np.clip(np.asarray(x, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def catalog_features(catalog):
    """Return the 16 non-aggregate food descriptors, centered over the menu."""
    names = list(catalog["feature_names"])
    features = np.asarray(catalog["standardized_features"], dtype=float)[:, :-1]
    if features.shape[1] != PATIENT_FEATURE_COUNT:
        raise ValueError(f"Expected 16 named food descriptors, got {features.shape}")
    return features - features.mean(axis=0, keepdims=True), names[:-1]


def make_design(state, context, drivers, foods):
    """Build 195 shared and candidate-food features for one decision."""
    state = np.asarray(state, dtype=float)
    state_logit = logit(state)
    common = np.r_[1.0, state_logit, np.tanh(state_logit),
                   state_logit[0] * state_logit[1], float(context), drivers]
    foods = np.asarray(foods, dtype=float)
    pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
    # Retained food terms: linear, positive-part, squared, food-by-context,
    # and pairwise products. Food-by-state and exposure-memory terms are absent.
    food_features = np.concatenate([
        foods,
        np.maximum(foods, 0.0),
        foods * foods,
        foods * float(context),
        foods[:, pair_i] * foods[:, pair_j],
    ], axis=1)
    food_features -= food_features.mean(axis=0, keepdims=True)
    design = np.c_[np.broadcast_to(common, (len(foods), len(common))), food_features]
    if design.shape[1] != POPULATION_FEATURE_COUNT:
        raise ValueError(f"Expected 195 design columns, got {design.shape[1]}")
    return design


def _drivers(contexts, patient):
    # GI pain, GI bloating, depressed mood, and stress in the v5 context row.
    return np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]


def fit_population(raw, contexts, actions, train_ids, foods, ridge):
    """Fit the shared population transition using factual training rows."""
    rows, targets = [], []
    for patient in train_ids:
        drivers = _drivers(contexts, patient)
        for t in range(raw.shape[1] - 1):
            action = int(actions[patient, t + 1])
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods)
            rows.append(design[action])
            targets.append(logit(raw[patient, t + 1, -2:]))
    x, y = np.asarray(rows), np.asarray(targets)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    x_std = (x - center) / scale
    penalty = np.eye(x_std.shape[1]) * float(ridge)
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(x_std.T @ x_std + penalty, x_std.T @ y)
    residual = y - x_std @ weights
    noise = np.maximum(residual.var(axis=0), 0.03)
    return {"weights": weights, "center": center, "scale": scale,
            "noise": noise, "ridge": float(ridge),
            "train_rows": int(len(y)), "feature_count": int(x_std.shape[1])}


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None],
                    np.arange(pred.shape[1])[None, :],
                    actions[ids, 1:pred.shape[1] + 1]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))


def predict(raw, contexts, actions, ids, foods, model, patient_lambda=10.0,
            method=DEFAULT_PATIENT_METHOD):
    """Score all candidates before adding each transition to the ridge prefix."""
    if method not in PATIENT_METHODS:
        raise ValueError(f"Unknown patient adaptation method: {method}")
    if not np.isfinite(patient_lambda) or patient_lambda <= 0:
        raise ValueError("patient_lambda must be finite and positive")
    foods = np.asarray(foods, dtype=float)
    n_steps, n_foods = raw.shape[1] - 1, len(foods)
    output = np.empty((len(ids), n_steps, n_foods, 2), dtype=np.float32)
    for row, patient in enumerate(ids):
        drivers = _drivers(contexts, int(patient))
        history_x, history_y = [], []
        for t in range(n_steps):
            design = make_design(raw[patient, t, -2:], contexts[patient, t, 0],
                                 drivers, foods)
            x_std = (design - model["center"]) / model["scale"]
            population_logits = x_std @ model["weights"]
            if method == "online_ridge" and history_x:
                fx, fy = np.asarray(history_x), np.asarray(history_y)
                patient_coef = np.linalg.solve(
                    fx.T @ fx + patient_lambda * np.eye(foods.shape[1]), fx.T @ fy)
                patient_logits = foods @ patient_coef
            else:
                patient_logits = np.zeros((n_foods, 2), dtype=float)
            # Online ridge is a point estimate: only pooled population residual
            # variance enters the probability-scale correction.
            variance = model["noise"][None, :]
            output[row, t] = sigmoid(
                (population_logits + patient_logits) /
                np.sqrt(1.0 + np.pi * variance / 8.0))

            # Update only after predictions; current outcome cannot affect them.
            action = int(actions[patient, t + 1])
            if method == "online_ridge":
                history_x.append(foods[action].copy())
                target = logit(raw[patient, t + 1, -2:])
                history_y.append(target - population_logits[action])
    return output


def predict_population_only(raw, contexts, actions, ids, foods, model):
    """Use the same population model without patient-specific food correction."""
    return predict(raw, contexts, actions, ids, foods, model,
                   patient_lambda=1.0, method="none")
