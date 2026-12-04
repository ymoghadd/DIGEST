"""Historical full-basis Selected 2D implementation for v5 ablations.

The 16-dimensional personalized response basis has one coefficient for each
non-aggregate nutritional exposure and each individually represented FODMAP
component.  The aggregate FODMAP load is excluded from that basis to avoid
duplicating the sum of its component channels.  Population food terms are
menu-centered, nonlinear, and interacted with current state, context, and
decaying exposure summaries. This module is retained for reproducing earlier
v5 development comparisons and full-basis ablations. The current trimmed DIGEST
model is implemented in :mod:`digest_nutrition_fodmap_v5`.
"""
from __future__ import annotations

import numpy as np

PATIENT_METHODS = ("online_ridge", "ekf", "none")
DEFAULT_PATIENT_METHOD = "online_ridge"
ONLINE_RIDGE_LAMBDAS = (1.0, 10.0, 100.0, 1000.0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def logit(x):
    p = np.clip(np.asarray(x, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def catalog_features(catalog):
    names = list(catalog["feature_names"])
    # The last catalog column is a partial sum of the component columns.  It
    # remains available to other models but is omitted here to avoid a
    # duplicated patient-response direction.
    response_names = names[:-1]
    features = np.asarray(catalog["standardized_features"], dtype=float)[:, :-1]
    if features.shape[1] != 16:
        raise ValueError(f"Expected 16 named response directions, got {features.shape}")
    features = features - features.mean(axis=0, keepdims=True)
    return features, response_names


def _food_block(food, state, context, memory):
    # 9 standard nutrient features then 7 explicit FODMAP component features.
    nutrient, fodmap = food[:9], food[9:]
    pairs = np.asarray([food[i] * food[j] for i in range(16) for j in range(i + 1, 16)])
    return np.r_[food, np.maximum(food, 0.0), food * food,
                 np.outer(food, state).ravel(), food * context,
                 np.outer(food, memory).ravel(), pairs,
                 np.outer(fodmap, state).ravel()]


def _design_all(state, context, drivers, memory, foods):
    state = np.asarray(state, dtype=float)
    state_logit = logit(state)
    centered_state = state - 0.5
    common = np.r_[1.0, state_logit, np.tanh(state_logit),
                   state_logit[0] * state_logit[1], context, memory, drivers]
    # Vectorize across candidate foods. This is algebraically the same basis
    # as _food_block, but avoids 36 Python calls for every patient-time step.
    foods = np.asarray(foods, dtype=float)
    pair_i, pair_j = np.triu_indices(foods.shape[1], 1)
    food_state = (foods[:, :, None] * centered_state[None, None, :]).reshape(len(foods), -1)
    food_memory = (foods[:, :, None] * np.asarray(memory)[None, None, :]).reshape(len(foods), -1)
    fodmap_state = (foods[:, 9:, None] * centered_state[None, None, :]).reshape(len(foods), -1)
    blocks = np.concatenate([
        foods, np.maximum(foods, 0.0), foods * foods, food_state,
        foods * context, food_memory,
        foods[:, pair_i] * foods[:, pair_j], fodmap_state,
    ], axis=1)
    blocks -= blocks.mean(axis=0, keepdims=True)
    return np.c_[np.broadcast_to(common, (len(foods), len(common))), blocks]


def _memory_update(memory, state, food):
    # Two interpretable exposure summaries: non-FODMAP nutrient density and
    # reported FODMAP component density. These are histories, not meal totals.
    return 0.7 * memory + 0.3 * np.asarray([
        np.mean(food[:9]), np.mean(food[9:])
    ])


def _rows(raw, contexts, actions, ids, foods, decay):
    x_rows, targets, logged, response = [], [], [], []
    for p in ids:
        memory = np.zeros(2)
        for t in range(raw.shape[1] - 1):
            action = int(actions[p, t + 1])
            drivers = np.asarray(contexts[p, 0, -20:])[[0, 1, 7, 9]]
            x_all = _design_all(raw[p, t, -2:], contexts[p, t, 0], drivers,
                                memory, foods)
            x_rows.append(x_all[action])
            targets.append(logit(raw[p, t + 1, -2:]))
            logged.append(action)
            response.append(foods[action])
            memory = decay * memory + (1 - decay) * np.asarray([
                np.mean(foods[action, :9]), np.mean(foods[action, 9:])
            ])
    return np.asarray(x_rows), np.asarray(targets), np.asarray(logged), np.asarray(response)


def fit_population(raw, contexts, actions, train_ids, foods, decay, ridge):
    x, y, logged, response = _rows(raw, contexts, actions, train_ids, foods, decay)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    z = (x - center) / scale
    penalty = np.eye(z.shape[1]) * ridge
    penalty[0, 0] = 1e-6
    weights = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    residual = y - z @ weights
    noise = np.maximum(residual.var(axis=0), 0.03)
    return {"weights": weights, "center": center, "scale": scale,
            "noise": noise, "decay": float(decay), "ridge": float(ridge),
            "train_rows": int(len(y)), "response_feature_names": None}


def _predict_patient(raw, contexts, actions, patient, foods, model, prior_var,
                     method=DEFAULT_PATIENT_METHOD, patient_lambda=10.0):
    if method not in PATIENT_METHODS:
        raise ValueError(f"Unknown patient adaptation method: {method}")
    if not np.isfinite(patient_lambda) or patient_lambda <= 0:
        raise ValueError("patient_lambda must be finite and positive")
    n_steps, n_foods = raw.shape[1] - 1, len(foods)
    n_response = foods.shape[1]
    pred = np.empty((n_steps, n_foods, 2), dtype=float)
    means = np.zeros((2, n_response), dtype=float)
    covs = [np.eye(n_response) * prior_var for _ in range(2)]
    ridge_x, ridge_y = [], []
    memory = np.zeros(2)
    for t in range(n_steps):
        state = raw[patient, t, -2:]
        drivers = np.asarray(contexts[patient, 0, -20:])[[0, 1, 7, 9]]
        design = _design_all(state, contexts[patient, t, 0], drivers, memory, foods)
        z = (design - model["center"]) / model["scale"]
        population_logits = z @ model["weights"]
        if method == "online_ridge" and ridge_x:
            bx = np.asarray(ridge_x, dtype=float)
            by = np.asarray(ridge_y, dtype=float)
            patient_coef = np.linalg.solve(
                bx.T @ bx + patient_lambda * np.eye(n_response), bx.T @ by)
        else:
            patient_coef = None
        for h in range(2):
            if method == "ekf":
                patient_logits = foods @ means[h]
                patient_var = np.einsum("fi,ij,fj->f", foods, covs[h], foods)
            elif method == "online_ridge" and patient_coef is not None:
                patient_logits = foods @ patient_coef[:, h]
                patient_var = 0.0
            else:
                patient_logits = 0.0
                patient_var = 0.0
            total_var = model["noise"][h] + np.maximum(patient_var, 0.0)
            # Logistic-normal approximation; the population-only policy keeps
            # the same predictive noise correction but removes patient updates.
            pred[t, :, h] = sigmoid((population_logits[:, h] + patient_logits) /
                                     np.sqrt(1.0 + np.pi * total_var / 8.0))
        action = int(actions[patient, t + 1])
        b = foods[action]
        target = logit(raw[patient, t + 1, -2:])
        factual_pop = population_logits[action]
        if method == "ekf":
            for h in range(2):
                obs_var = max(float(model["noise"][h]), 0.03)
                prior_cov = covs[h]
                innovation_var = obs_var + b @ prior_cov @ b
                gain = prior_cov @ b / max(innovation_var, 1e-9)
                means[h] += gain * (target[h] - factual_pop[h] - b @ means[h])
                covs[h] = prior_cov - np.outer(gain, b @ prior_cov)
                covs[h] = 0.5 * (covs[h] + covs[h].T)
        elif method == "online_ridge":
            # Add the completed factual transition only after all candidate
            # predictions at this decision have already been produced.
            ridge_x.append(b.copy())
            ridge_y.append(target - factual_pop)
        memory = model["decay"] * memory + (1 - model["decay"]) * np.asarray([
            np.mean(foods[action, :9]), np.mean(foods[action, 9:])
        ])
    return pred


def predict(raw, contexts, actions, ids, foods, model, prior_var=0.0,
            method=DEFAULT_PATIENT_METHOD, patient_lambda=10.0):
    return np.asarray([_predict_patient(raw, contexts, actions, int(p), foods,
                                        model, prior_var, method, patient_lambda)
                        for p in ids])


def predict_population_only(raw, contexts, actions, ids, foods, model):
    """Predict with the fitted population transition and factual exposure memory.

    This reference uses the same fitted population coefficients and logistic-
    normal noise correction as Selected 2D, but never updates or applies the
    patient-specific response coefficients.
    """
    return np.asarray([
        _predict_patient(raw, contexts, actions, int(p), foods, model,
                         prior_var=0.0, method="none")
        for p in ids
    ])


def factual_mse(pred, raw, actions, ids):
    factual = pred[np.arange(len(ids))[:, None],
                    np.arange(pred.shape[1])[None, :], actions[ids, 1:]]
    target = raw[ids, 1:pred.shape[1] + 1, -2:]
    return float(np.mean((factual - target) ** 2))
