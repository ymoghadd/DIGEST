"""Selected 2D action-centered population transition for serving-scaled v4.

This is the canonical implementation of the synthetic-benchmark DIGEST
population model. It fits two joint GI/MH transition heads with a shared,
menu-centered food-effect block, decaying nutrient exposure memory, and a
factual-prefix Bayesian filter over patient food-response directions.

The decay parameter is an AR(1) coefficient on nutrient exposure memory. It
is distinct from the optional post-fit AR(1) innovation correction studied in
``comparisons/food_recommendation_augmented/run_innovation_ar_v4.py``. The
fresh confirmatory run selected this model without that innovation correction.
"""
import numpy as np
from .serving_scaled_alignment import observation_action, transition_action


SCENARIOS = ("no_predictive", "weak", "moderate")
SETTINGS = tuple((decay, ridge, prior_multiplier)
                 for decay in (0.45, 0.7) for ridge in (10.0, 100.0)
                 for prior_multiplier in (1.0, 50.0))
BASELINE_DRIVER_INDICES = (0, 1, 7, 9)
QUADRATURE_NODES, QUADRATURE_WEIGHTS = np.polynomial.hermite.hermgauss(7)
QUADRATURE_WEIGHTS /= np.sqrt(np.pi)

def logit(x):
    x = np.clip(x, 1e-5, 1 - 1e-5)
    return np.log(x / (1 - x))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def expected_sigmoid(mean, variance):
    draws = mean[..., None] + np.sqrt(2 * np.maximum(variance, 0))[..., None] * QUADRATURE_NODES
    return np.sum(sigmoid(draws) * QUADRATURE_WEIGHTS, axis=-1)


def catalog_features(catalog):
    doses = np.asarray([food["normalized_doses"] for food in catalog["foods"]], float)
    families = np.asarray([food["fodmap_annotation"]["family_vector"][:-1]
                           for food in catalog["foods"]], float)
    high_family = (families.sum(axis=1) > 0).astype(float)
    response = np.c_[doses, high_family]
    response = (response - response.mean(0)) / np.maximum(response.std(0), 0.25)
    return doses, families, response


def fixed_fourier():
    rng = np.random.default_rng(114729)
    return rng.normal(0, 1.0, (16, 9)), rng.uniform(-np.pi, np.pi, 16)


def legendre_unit(value, degree):
    """Legendre P1..P_degree for an input normalized to [0,1]."""
    z = 2 * np.clip(value, 0, 1) - 1
    values = [z]
    if degree >= 2:
        values.append((3 * z * z - 1) / 2)
    if degree >= 3:
        values.append((5 * z ** 3 - 3 * z) / 2)
    if degree >= 4:
        values.append((35 * z ** 4 - 30 * z * z + 3) / 8)
    return values


def polynomial_feature(x, exposure, food, context, drivers, doses, families):
    d = doses[food]
    family = families[food]
    symptoms = sigmoid(x)
    bounded_exposure = np.r_[exposure[:2] + 0.5, exposure[2:]]
    return np.r_[1.0,
                 [term for value in symptoms for term in legendre_unit(value, 4)],
                 np.tanh(context / 2),
                 [term for value in bounded_exposure for term in legendre_unit(value, 2)],
                 np.clip(drivers, 0, 1),
                 [term for value in d for term in legendre_unit(value, 4)],
                 family,
                 np.outer(d, symptoms - 0.5).ravel(),
                 np.outer(d, exposure[:2]).ravel(),
                 np.outer(d, drivers).ravel(),
                 [d[i] * d[j] for i in range(4) for j in range(i + 1, 4)],
                 np.outer(family, symptoms - 0.5).ravel(),
                 d * np.tanh(context / 2)]


def polynomial_penalties():
    """Relative ridge precision; higher polynomial degree shrinks more."""
    values = [1e-6]
    values.extend(degree ** 2 for _ in range(2) for degree in range(1, 5))
    values.append(1.0)  # bounded context
    values.extend(degree ** 2 for _ in range(6) for degree in range(1, 3))
    values.extend([1.0] * 4)  # baseline drivers
    values.extend(degree ** 2 for _ in range(4) for degree in range(1, 5))
    values.extend([1.0] * 6)  # known families
    values.extend([2.0] * (8 + 8 + 16 + 6 + 12 + 4))  # explicit interactions
    assert len(values) == 102
    return np.asarray(values)


def polynomial_curves(model):
    """Population additive nutrient-logit curves, relative to zero dose."""
    assert len(model["weights"]) == 102
    grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    dose_start = 1 + 8 + 1 + 12 + 4
    curves = []
    for nutrient in range(4):
        columns = np.arange(dose_start + 4 * nutrient,
                            dose_start + 4 * (nutrient + 1))
        reference = np.asarray(legendre_unit(0.0, 4))
        values = []
        for dose in grid:
            basis = np.asarray(legendre_unit(dose, 4))
            contribution = ((basis - reference) / model["scale"][columns]) @ model["weights"][columns]
            values.append(contribution.tolist())
        curves.append({"nutrient_index": nutrient, "dose_grid": grid,
                       "GI_MH_logit_contribution_vs_zero": values})
    return curves


def feature(x, exposure, food, context, drivers, doses, families, frequency, phase,
            use_fourier=True):
    if use_fourier == "polynomial":
        return polynomial_feature(x, exposure, food, context, drivers, doses,
                                  families)
    d = doses[food]
    family = families[food]
    symptoms = sigmoid(x)
    hinges = np.concatenate([np.maximum(d - knot, 0) for knot in (0.25, 0.5, 0.75)])
    structured = np.r_[1.0, x, np.tanh(x), x[0] * x[1], context, exposure,
                       drivers, d, hinges, family,
                       np.outer(d, symptoms).ravel(),
                       np.outer(d, exposure[:2]).ravel(),
                       np.outer(d, drivers).ravel()]
    if use_fourier in ("structured", "structured_history", "structured_true_memory",
                       "structured_action_centered"):
        half_hinges = np.maximum(d - 0.5, 0)
        centered_symptoms = symptoms - 0.5
        dose_pairs = [d[i] * d[j] for i in range(4) for j in range(i + 1, 4)]
        result = np.r_[structured,
                       np.outer(half_hinges, centered_symptoms).ravel(),
                       np.outer(half_hinges, exposure[:2]).ravel(),
                       dose_pairs,
                       np.outer(family, centered_symptoms).ravel(),
                       d * context]
        if use_fourier in ("structured_history", "structured_true_memory"):
            result = np.r_[result, np.outer(d, exposure[6:8]).ravel()]
        return result
    if not use_fourier:
        return structured
    fourier_input = np.r_[d, symptoms, context, exposure[:2]]
    angle = frequency @ fourier_input + phase
    return np.r_[structured, np.sin(angle), np.cos(angle)]


def action_centered_feature(x, exposure, food, context, drivers, doses, families,
                            frequency, phase, rolling_history=None,
                            menu_center=True):
    """Combine shared state features with food features centered over the menu."""
    all_features = np.asarray([
        feature(x, exposure, candidate, context, drivers, doses, families,
                frequency, phase, "structured")
        for candidate in range(len(doses))
    ])
    common_width = 13 + len(drivers)
    common = all_features[food, :common_width]
    centered_food_terms = all_features[:, common_width:]
    if menu_center:
        centered_food_terms = centered_food_terms - centered_food_terms.mean(axis=0)
    if rolling_history is None or not len(rolling_history):
        return np.r_[common, centered_food_terms[food]]
    rolling = np.asarray(rolling_history, float).reshape(-1)
    # Add ordered historical doses/symptoms/context to the shared transition,
    # plus centered candidate-dose/family interactions with every lag.
    interaction_rows = np.asarray([
        np.r_[np.outer(doses[candidate], rolling).ravel(),
              np.outer(families[candidate], rolling).ravel()]
        for candidate in range(len(doses))
    ])
    centered_history_effect = interaction_rows - interaction_rows.mean(axis=0)
    return np.r_[common, rolling, centered_food_terms[food], centered_history_effect[food]]


def action_centered_catalog_transition(x, exposure, context, drivers, model,
                                      doses, families, rolling_history=None,
                                      menu_center=True, feature_ablation=None):
    """Evaluate all foods together, preserving the zero-mean decomposition."""
    raw = np.asarray([
        feature(x, exposure, food, context, drivers, doses, families,
                model["frequency"], model["phase"], "structured")
        for food in range(len(doses))
    ])
    common_width = 13 + len(drivers)
    common = raw[0, :common_width]
    centered = raw[:, common_width:]
    if menu_center:
        centered = centered - centered.mean(axis=0)
    if rolling_history is None or not len(rolling_history):
        values = np.c_[np.broadcast_to(common, (len(doses), len(common))), centered]
    else:
        rolling = np.asarray(rolling_history, float).reshape(-1)
        interactions = np.asarray([
            np.r_[np.outer(doses[food], rolling).ravel(),
                  np.outer(families[food], rolling).ravel()]
            for food in range(len(doses))
        ])
        if menu_center:
            interactions -= interactions.mean(axis=0)
        values = np.c_[np.broadcast_to(common, (len(doses), len(common))),
                       np.broadcast_to(rolling, (len(doses), len(rolling))),
                       centered, interactions]
    # Optional, explicit diagnostic masks. Defaults preserve the official
    # Selected 2D design exactly; ablation runs retain the original dimensions.
    ablation = feature_ablation or {}
    common_width = 13 + len(drivers)
    food_width = values.shape[1] - common_width
    keep = np.ones(values.shape[1], dtype=bool)
    if ablation.get("linear_food_only"):
        keep[common_width:] = False
        keep[common_width:common_width + 4] = True  # linear nutrient doses
        fam_start = common_width + 4 + 12
        keep[fam_start:fam_start + families.shape[1]] = True
    elif ablation.get("no_food_state_interactions"):
        # Layout after the common block: dose(4), hinge(12), family(6),
        # dose×state(8), dose×exposure(8), dose×driver(16),
        # half-hinge×state(8), half-hinge×exposure(8), dose-pair(6),
        # family×state(12), dose×context(4).
        for lo, hi in ((22, 30), (30, 38), (38, 54), (54, 62),
                       (62, 70), (76, 88), (88, 92)):
            keep[common_width + lo:common_width + hi] = False
    if ablation.get("no_baseline_history"):
        keep[1:common_width] = False
    standardized = (values - model["center"]) / model["scale"]
    standardized[:, ~keep] = 0.0
    mean = standardized @ model["weights"]
    return mean, standardized


def action_centered_penalties(background, nutrient, interaction):
    """Separate ridge precisions for the three population logit components.

    Columns 0:17 are food invariant; 17:39 are centered dose, hinge and
    family terms; the remaining columns are centered food-state interactions.
    The intercept is effectively unpenalized.
    """
    values = np.r_[np.full(17, background), np.full(22, nutrient),
                   np.full(70, interaction)]
    values[0] = 1e-6
    return values


def _action_centered_keep_mask(width, common_width, family_width, options):
    keep = np.ones(width, dtype=bool)
    options = options or {}
    if options.get("linear_food_only"):
        keep[common_width:] = False
        keep[common_width:common_width + 4] = True
        family_start = common_width + 4 + 12
        keep[family_start:family_start + family_width] = True
    elif options.get("no_food_state_interactions"):
        for lo, hi in ((22, 30), (30, 38), (38, 54), (54, 62),
                       (62, 70), (76, 88), (88, 92)):
            keep[common_width + lo:common_width + hi] = False
    if options.get("no_baseline_history"):
        keep[1:common_width] = False
    return keep


def factual_design(raw, contexts, actions, indices, decay, doses, families,
                   frequency, phase, use_fourier=True, memories=None,
                   rolling_history_window=0, context_feature_indices=None,
                   design_options=None):
    rows, targets, response_rows = [], [], []
    for patient in indices:
        exposure = np.zeros(12 if use_fourier == "structured_history" else
                            8 if use_fourier == "structured_true_memory" else 6)
        for step in range(raw.shape[1] - 1):
            if context_feature_indices is None:
                drivers = contexts[patient, 0, -20:][list(BASELINE_DRIVER_INDICES)]
            else:
                drivers = contexts[patient, step, context_feature_indices]
            if use_fourier == "structured_true_memory":
                exposure[6:8] = memories[patient, step]
            food = transition_action(actions, patient, step)
            current = raw[patient, step, -2:]
            if use_fourier == "structured_action_centered":
                if (design_options or {}).get("no_exposure_memory"):
                    exposure[:] = 0.0
                rolling = _rolling_observed_history(raw, contexts, actions,
                    patient, step, rolling_history_window, doses)
                row = action_centered_feature(logit(current), exposure, food,
                    contexts[patient, step, 0], drivers, doses, families,
                    frequency, phase, rolling,
                    menu_center=not (design_options or {}).get("no_menu_centering", False))
                keep = _action_centered_keep_mask(len(row), 13 + len(drivers),
                                                   families.shape[1], design_options)
                row = row.copy(); row[~keep] = 0.0
            else:
                row = feature(logit(current), exposure, food,
                              contexts[patient, step, 0], drivers,
                              doses, families, frequency, phase, use_fourier)
            rows.append(row)
            targets.append(logit(raw[patient, step + 1, -2:]))
            response_rows.append(food)
            observed_exposure = np.r_[current - 0.5, doses[food]]
            if not (design_options or {}).get("no_exposure_memory"):
                exposure[:6] = decay * exposure[:6] + (1 - decay) * observed_exposure
            if use_fourier == "structured_history":
                exposure[6:] = .9 * exposure[6:] + .1 * observed_exposure
    return np.asarray(rows), np.asarray(targets), np.asarray(response_rows)


def _rolling_observed_history(raw, contexts, actions, patient, step, window, doses):
    """Flatten the last observations, newest first, with zero-padded early lags."""
    if window <= 0:
        return np.empty(0, dtype=float)
    blocks = []
    for lag in range(window):
        index = step - lag
        if index < 0:
            blocks.append(np.zeros(len(doses[0]) + 4, dtype=float))
        else:
            food = observation_action(actions, patient, index)
            symptoms = raw[patient, index, -2:]
            context = float(contexts[patient, index, 0])
            blocks.append(np.r_[doses[food], symptoms, context, 1.0])
    return np.asarray(blocks).reshape(-1)


def empirical_prior_variance(residuals, foods, response, residual_variance, patients):
    """Empirical Bayes marginal likelihood for a shared patient-effect scale."""
    records = residuals.reshape(patients, -1, 2)
    logged = response[foods.reshape(patients, -1)]
    candidates = (0.001, 0.01, 0.05, 0.1, 0.3)
    best = None
    for variance in candidates:
        objective = 0.0
        for patient in range(patients):
            b = logged[patient]
            for head in range(2):
                covariance = (variance * (b @ b.T) +
                              residual_variance[head] * np.eye(len(b)))
                sign, determinant = np.linalg.slogdet(covariance)
                assert sign > 0
                r = records[patient, :, head]
                objective += determinant + r @ np.linalg.solve(covariance, r)
        if best is None or objective < best[0]:
            best = (objective, variance)
    return best[1]


def fit(raw, contexts, actions, train, decay, ridge, doses, families, response,
        use_fourier=True, memories=None, group_penalties=None,
        rolling_history_window=0, context_feature_indices=None,
        design_options=None):
    frequency, phase = fixed_fourier()
    x, target, foods = factual_design(raw, contexts, actions, train, decay,
                                      doses, families, frequency, phase, use_fourier,
                                      memories, rolling_history_window,
                                      context_feature_indices, design_options)
    center = x.mean(0)
    scale = np.maximum(x.std(0), 0.05)
    center[0], scale[0] = 0.0, 1.0
    if use_fourier == "structured_action_centered":
        # Do not shift the food block: that would add a food-invariant term
        # and violate the exact zero-mean catalog constraint.
        common_width = 13 + (4 if context_feature_indices is None else len(context_feature_indices))
        center[common_width:] = 0.0
    standardized = (x - center) / scale
    if group_penalties is not None:
        if use_fourier != "structured_action_centered":
            raise ValueError("group penalties require structured_action_centered")
        common_width = 13 + (4 if context_feature_indices is None else len(context_feature_indices))
        # Four doses each contribute a linear term and three hinges; all
        # candidate family/evidence descriptors follow them in the food block.
        nutrient_width = 4 * len(doses) + families.shape[1]
        penalty = np.r_[np.full(common_width, group_penalties[0]),
                        np.full(nutrient_width, group_penalties[1]),
                        np.full(x.shape[1] - common_width - nutrient_width,
                                group_penalties[2])]
        penalty[0] = 1e-6
        penalty = np.diag(penalty)
    elif use_fourier == "polynomial":
        penalty = np.diag(ridge * polynomial_penalties())
    else:
        penalty = np.eye(x.shape[1]) * ridge
        penalty[0, 0] = 1e-6
    gram = standardized.T @ standardized + penalty
    weights = np.linalg.solve(gram, standardized.T @ target)
    # Explicit bound on learned nonlinear food-response coefficients.
    clip_start = 26 if use_fourier == "polynomial" else 17
    if use_fourier == "structured_action_centered":
        common_width = 13 + (4 if context_feature_indices is None else len(context_feature_indices))
        clip_start = common_width + (8 * rolling_history_window if rolling_history_window else 0)
    weights[clip_start:] = np.clip(weights[clip_start:], -2.0, 2.0)
    residuals = target - standardized @ weights
    variance = np.maximum(residuals.var(0), 0.02)
    prior_variance = empirical_prior_variance(residuals, foods, response,
                                               variance, len(train))
    inverse_gram = np.linalg.inv(gram)
    covariance_diagonal = np.stack([variance[h] * np.diag(inverse_gram)
                                    for h in range(2)], axis=-1)
    return {
        "weights": weights, "center": center, "scale": scale,
        "frequency": frequency, "phase": phase,
        "coefficient_variance": covariance_diagonal,
        "process_variance": np.maximum(variance * 0.5, 0.01),
        "observation_variance": np.maximum(variance * 0.5, 0.01),
        "patient_prior_variance": prior_variance,
        "use_fourier": use_fourier,
        "rolling_history_window": rolling_history_window,
        "context_feature_indices": (np.asarray(context_feature_indices, dtype=int)
                                     if context_feature_indices is not None else None),
        "decay": decay, "ridge": ridge,
        "group_penalties": np.asarray(group_penalties if group_penalties is not None
                                      else [], dtype=float),
        "design_options": dict(design_options or {}),
        "factual_training_rows": len(x),
    }


def transition_components(x, exposure, food, context, drivers, model, doses,
                          families):
    if model.get("use_fourier") == "structured_action_centered":
        values = action_centered_feature(x, exposure, food, context, drivers,
            doses, families, model["frequency"], model["phase"])
    else:
        values = feature(x, exposure, food, context, drivers, doses, families,
                         model["frequency"], model["phase"],
                         model.get("use_fourier", True))
    standardized = (values - model["center"]) / model["scale"]
    if model.get("use_fourier") == "structured_action_centered":
        baseline = standardized[:17] @ model["weights"][:17]
        food_effect = standardized[17:] @ model["weights"][17:]
        mean = baseline + food_effect
        return baseline, food_effect, mean, standardized
    mean = np.clip(standardized @ model["weights"], -5, 5)
    return mean, np.zeros_like(mean), mean, standardized


def transition(x, exposure, food, context, drivers, model, doses, families):
    _, _, mean, standardized = transition_components(
        x, exposure, food, context, drivers, model, doses, families)
    return mean, standardized


def transition_jacobian(x, exposure, food, context, drivers, model, doses, families):
    jacobian = np.zeros((2, 2))
    for column in range(2):
        change = np.zeros(2)
        change[column] = 1e-4
        high, _ = transition(x + change, exposure, food, context, drivers,
                             model, doses, families)
        low, _ = transition(x - change, exposure, food, context, drivers,
                            model, doses, families)
        jacobian[:, column] = (high - low) / (2e-4)
    return jacobian


def predict_patient_action_centered(raw, contexts, actions, patient, model,
                                   doses, families, response, gp_residual=None,
                                   covariance_trace_records=None,
                                   filter_trace_records=None):
    """Fast catalog-vectorized EKF path for the action-centered transition."""
    head_width = response.shape[1]
    size = 2 + 2 * head_width
    mean = np.zeros(size)
    mean[:2] = logit(raw[patient, 0, -2:])
    # Optional driver-conditioned, cross-head hierarchical prior. Older
    # checkpoints retain the original zero-mean isotropic prior.
    driver_values = contexts[patient, 0, -20:]
    if "patient_prior_mean_coef" in model:
        driver_values = ((driver_values - model["patient_prior_driver_center"]) /
                         model["patient_prior_driver_scale"])
        design = np.r_[1.0, driver_values]
        mean[2:] = design @ model["patient_prior_mean_coef"]
    prior_cov = np.asarray(model.get("patient_prior_covariance",
        np.eye(2 * head_width) * model["patient_prior_variance"]), float)
    initial_theta_mean = mean[2:].copy()
    if covariance_trace_records is not None:
        covariance_trace_records.append({"stage": 0, "theta_covariance": prior_cov.copy()})
    covariance = np.zeros((size, size), float)
    covariance[:2, :2] = np.diag(model["observation_variance"])
    covariance[2:, 2:] = prior_cov
    exposure = np.zeros(6)
    context_feature_indices = model.get("context_feature_indices")
    if context_feature_indices is None:
        drivers = contexts[patient, 0, -20:][list(BASELINE_DRIVER_INDICES)]
    else:
        drivers = contexts[patient, 0, context_feature_indices]
    prediction = np.empty((raw.shape[1] - 1, len(doses), 2))
    uncertainty = np.zeros(4)
    history_window = int(model.get("rolling_history_window", 0))
    for step in range(raw.shape[1] - 1):
        if context_feature_indices is not None:
            drivers = contexts[patient, step, context_feature_indices]
        context = float(contexts[patient, step, 0])
        rolling = _rolling_observed_history(raw, contexts, actions,
            patient, step, history_window, doses)
        gp_history = (gp_residual.history_at(raw, contexts, actions,
            patient, step, doses) if gp_residual is not None else rolling)
        population_mean, features = action_centered_catalog_transition(
            mean[:2], exposure, context, drivers, model, doses, families, rolling,
            menu_center=not model.get("design_options", {}).get("no_menu_centering", False),
            feature_ablation=model.get("design_options", {}))
        gp_variance = np.zeros_like(population_mean)
        if gp_residual is not None:
            gp_mean, gp_variance = gp_residual.predict_catalog(
                mean[:2], context, drivers, gp_history, doses, families,
                record=True)
            population_mean = population_mean + gp_mean
        jacobian = np.zeros((len(doses), 2, 2))
        for column in range(2):
            change = np.zeros(2); change[column] = 1e-4
            high, _ = action_centered_catalog_transition(
                mean[:2] + change, exposure, context, drivers, model, doses, families, rolling,
                menu_center=not model.get("design_options", {}).get("no_menu_centering", False),
                feature_ablation=model.get("design_options", {}))
            low, _ = action_centered_catalog_transition(
                mean[:2] - change, exposure, context, drivers, model, doses, families, rolling,
                menu_center=not model.get("design_options", {}).get("no_menu_centering", False),
                feature_ablation=model.get("design_options", {}))
            if gp_residual is not None:
                gp_high, _ = gp_residual.predict_catalog(
                    mean[:2] + change, context, drivers, gp_history, doses, families)
                gp_low, _ = gp_residual.predict_catalog(
                    mean[:2] - change, context, drivers, gp_history, doses, families)
                high = high + gp_high
                low = low + gp_low
            jacobian[:, :, column] = (high - low) / (2e-4)

        for food in range(len(doses)):
            b = response[food]
            effect = np.array([b @ mean[2:2 + head_width],
                               b @ mean[2 + head_width:]])
            predicted = population_mean[food] + effect
            variance = np.zeros(2)
            for head in range(2):
                theta_slice = slice(2 + head * head_width,
                                    2 + (head + 1) * head_width)
                derivative = jacobian[food, head]
                state_part = derivative @ covariance[:2, :2] @ derivative
                patient_part = b @ covariance[theta_slice, theta_slice] @ b
                cross_part = 2 * derivative @ covariance[:2, theta_slice] @ b
                population_part = ((features[food] ** 2) @ model["coefficient_variance"][:, head]
                                   + gp_variance[food, head])
                noise_part = model["process_variance"][head] + model["observation_variance"][head]
                variance[head] = max(0.0, state_part + patient_part + cross_part +
                                     population_part + noise_part)
                uncertainty += np.array([state_part, patient_part,
                                         population_part, noise_part]) / (
                                             2 * len(doses) * (raw.shape[1] - 1))
            prediction[step, food] = expected_sigmoid(predicted, variance)
            if filter_trace_records is not None:
                # Save the forecast-time posterior and uncertainty decomposition
                # before the logged next outcome is assimilated below.
                if food == 0:
                    food_logit_mean = np.empty((len(doses), 2), float)
                    food_logit_variance = np.empty_like(food_logit_mean)
                    food_patient_variance = np.empty_like(food_logit_mean)
                food_logit_mean[food] = predicted
                food_logit_variance[food] = variance
                food_patient_variance[food] = [
                    response[food] @ covariance[2:2 + head_width, 2:2 + head_width] @ response[food],
                    response[food] @ covariance[2 + head_width:, 2 + head_width:] @ response[food],
                ]

        logged_food = transition_action(actions, patient, step)
        if filter_trace_records is not None:
            filter_trace_records.append({
                "patient": int(patient), "step": int(step),
                "logged_food": int(logged_food),
                "observed_next": np.asarray(raw[patient, step + 1, -2:], float).copy(),
                "food_logit_mean": food_logit_mean.copy(),
                "food_logit_variance": food_logit_variance.copy(),
                "food_patient_variance": food_patient_variance.copy(),
                "theta_mean_pre": mean[2:].copy(),
                "theta_covariance_pre": covariance[2:, 2:].copy(),
                "theta_prior_mean": initial_theta_mean.copy(),
                "theta_prior_covariance": prior_cov.copy(),
            })
        b = response[logged_food]
        next_mean = mean.copy()
        next_mean[:2] = population_mean[logged_food] + np.array([
            b @ mean[2:2 + head_width], b @ mean[2 + head_width:]])
        state_jacobian = np.eye(size)
        state_jacobian[:2, :2] = jacobian[logged_food]
        state_jacobian[:2, 2:] = 0
        state_jacobian[0, 2:2 + head_width] = b
        state_jacobian[1, 2 + head_width:] = b
        process = np.r_[model["process_variance"],
                        np.full(2 * head_width,
                                0.001 * model["patient_prior_variance"])]
        prior_covariance = state_jacobian @ covariance @ state_jacobian.T + np.diag(process)
        observation_covariance = prior_covariance[:2, :2] + np.diag(model["observation_variance"])
        gain = np.linalg.solve(observation_covariance, prior_covariance[:2, :]).T
        observation = logit(raw[patient, step + 1, -2:])
        mean = next_mean + gain @ (observation - next_mean[:2])
        adjustment = np.eye(size)
        adjustment[:, :2] -= gain
        covariance = (adjustment @ prior_covariance @ adjustment.T +
                      gain @ np.diag(model["observation_variance"]) @ gain.T)
        covariance = 0.5 * (covariance + covariance.T)
        if filter_trace_records is not None:
            filter_trace_records[-1]["theta_mean_post"] = mean[2:].copy()
            filter_trace_records[-1]["theta_covariance_post"] = covariance[2:, 2:].copy()
        if covariance_trace_records is not None:
            covariance_trace_records.append({"stage": step + 1,
                "theta_covariance": covariance[2:, 2:].copy()})
        if not model.get("design_options", {}).get("no_exposure_memory", False):
            observed_exposure = np.r_[raw[patient, step, -2:] - 0.5,
                                      doses[logged_food]]
            exposure[:6] = model["decay"] * exposure[:6] + (1 - model["decay"]) * observed_exposure
    return prediction, uncertainty


def predict_patient(raw, contexts, actions, patient, model, doses, families, response,
                    memories=None, gp_residual=None, filter_trace_records=None):
    if model.get("use_fourier") == "structured_action_centered":
        return predict_patient_action_centered(raw, contexts, actions, patient,
                                               model, doses, families, response,
                                               gp_residual,
                                               filter_trace_records=filter_trace_records)
    head_width = response.shape[1]
    size = 2 + 2 * head_width
    mean = np.zeros(size)
    mean[:2] = logit(raw[patient, 0, -2:])
    covariance = np.diag(np.r_[model["observation_variance"],
                               np.full(2 * head_width, model["patient_prior_variance"])])
    mode = str(model.get("use_fourier", True))
    exposure = np.zeros(12 if mode == "structured_history" else
                        8 if mode == "structured_true_memory" else 6)
    drivers = contexts[patient, 0, -20:][list(BASELINE_DRIVER_INDICES)]
    prediction = np.empty((raw.shape[1] - 1, len(doses), 2))
    uncertainty = np.zeros(4)  # state, patient, population, process + observation
    for step in range(raw.shape[1] - 1):
        if mode == "structured_true_memory":
            exposure[6:8] = memories[patient, step]
        context = float(contexts[patient, step, 0])
        for food in range(len(doses)):
            base, features = transition(mean[:2], exposure, food, context,
                                        drivers, model, doses, families)
            b = response[food]
            effect = np.array([b @ mean[2:2 + head_width],
                               b @ mean[2 + head_width:]])
            predicted = base + effect
            derivative = transition_jacobian(mean[:2], exposure, food, context,
                                             drivers, model, doses, families)
            variance = np.zeros(2)
            for head in range(2):
                theta_slice = slice(2 + head * head_width, 2 + (head + 1) * head_width)
                state_part = derivative[head] @ covariance[:2, :2] @ derivative[head]
                patient_part = b @ covariance[theta_slice, theta_slice] @ b
                cross_part = 2 * derivative[head] @ covariance[:2, theta_slice] @ b
                population_part = (features ** 2) @ model["coefficient_variance"][:, head]
                noise_part = (model["process_variance"][head] +
                              model["observation_variance"][head])
                variance[head] = max(0.0, state_part + patient_part + cross_part +
                                     population_part + noise_part)
                uncertainty += np.array([state_part, patient_part, population_part,
                                         noise_part]) / (2 * len(doses) * (raw.shape[1] - 1))
            prediction[step, food] = expected_sigmoid(predicted, variance)

        logged_food = transition_action(actions, patient, step)
        base, _ = transition(mean[:2], exposure, logged_food, context,
                             drivers, model, doses, families)
        b = response[logged_food]
        next_mean = mean.copy()
        next_mean[:2] = base + np.array([b @ mean[2:2 + head_width],
                                         b @ mean[2 + head_width:]])
        jacobian = np.eye(size)
        jacobian[:2, :2] = transition_jacobian(mean[:2], exposure, logged_food,
                                                context, drivers, model, doses, families)
        jacobian[:2, 2:] = 0
        jacobian[0, 2:2 + head_width] = b
        jacobian[1, 2 + head_width:] = b
        process = np.r_[model["process_variance"],
                        np.full(2 * head_width,
                                0.001 * model["patient_prior_variance"])]
        prior_covariance = jacobian @ covariance @ jacobian.T + np.diag(process)
        observation_covariance = (prior_covariance[:2, :2] +
                                  np.diag(model["observation_variance"]))
        gain = np.linalg.solve(observation_covariance, prior_covariance[:2, :]).T
        observation = logit(raw[patient, step + 1, -2:])
        mean = next_mean + gain @ (observation - next_mean[:2])
        adjustment = np.eye(size)
        adjustment[:, :2] -= gain
        covariance = (adjustment @ prior_covariance @ adjustment.T +
                      gain @ np.diag(model["observation_variance"]) @ gain.T)
        covariance = 0.5 * (covariance + covariance.T)
        observed_exposure = np.r_[raw[patient, step, -2:] - 0.5,
                                  doses[logged_food]]
        exposure[:6] = (model["decay"] * exposure[:6] +
                        (1 - model["decay"]) * observed_exposure)
        if mode == "structured_history":
            exposure[6:] = .9 * exposure[6:] + .1 * observed_exposure
    return prediction, uncertainty


def predict(raw, contexts, actions, indices, model, doses, families, response,
            memories=None, gp_residual=None, filter_trace_records=None):
    results, uncertainty = [], []
    for patient in indices:
        row, pieces = predict_patient(raw, contexts, actions, patient, model,
                                      doses, families, response, memories,
                                      gp_residual, filter_trace_records)
        results.append(row)
        uncertainty.append(pieces)
    return np.asarray(results), np.asarray(uncertainty)


