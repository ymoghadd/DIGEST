"""Observed-history residual food effects, separate for each symptom/domain.

Ridge regression fits logit(outcome) - logit(population prediction) to an
intercept and compound doses. The intercept absorbs patient baseline error;
independent food coefficients correct the population's response pattern.
"""
from dataclasses import replace
from math import exp, log
import numpy as np
from ..schemas import RiskVector, SymptomState, PatientObservation, ContextFeatures

VERSION = "patient_food_coefficients_v3"
RIDGES = (0.01, 0.1, 1.0, 10.0)


def logit(value):
    value = min(max(value, 1e-6), 1 - 1e-6)
    return log(value / (1 - value))


def sigmoid(value):
    return 1 / (1 + exp(-max(-40, min(40, value))))


def layout(model):
    compounds = sorted(model.knowledge_graph.compound_to_family)
    heads = [(domain, symptom) for domain, names in (
        ("gi", model.parameters.gi_symptoms), ("mh", model.parameters.mh_symptoms)) for symptom in names]
    return compounds, heads


def design(food, compounds):
    return np.array([1.0, *(food.compounds.get(name, 0.0) for name in compounds)])


def observed_design(model, trajectory, compounds, heads):
    x, residuals, logits, outcomes = [], [], [], []
    for i in range(1, len(trajectory.observations)):
        previous, target = trajectory.observations[i - 1:i + 1]
        risk = model.rollout_do_risk([target.food], previous.symptoms, previous.context,
                                     history=trajectory.observations[:i])[0]
        predicted = [logit(getattr(risk, domain)[symptom]) for domain, symptom in heads]
        observed = [getattr(target.symptoms, domain)[symptom] for domain, symptom in heads]
        x.append(design(target.food, compounds))
        residuals.append([logit(y) - p for y, p in zip(observed, predicted)])
        logits.append(predicted)
        outcomes.append(observed)
    return (np.asarray(x).reshape(-1, len(compounds) + 1),
            np.asarray(residuals).reshape(-1, len(heads)),
            np.asarray(logits).reshape(-1, len(heads)),
            np.asarray(outcomes).reshape(-1, len(heads)))


def fit_coefficients(x, y, prior, strength):
    # Keep cold-start predictions at the population correction. With more
    # observations the likelihood naturally dominates the fixed ridge prior.
    if not len(x):
        return np.asarray(prior).copy()
    return np.linalg.solve(x.T @ x + strength * np.eye(x.shape[1]),
                           x.T @ y + strength * np.asarray(prior))


def fit_prior(model, train, *, use_food_features=True):
    compounds, heads = layout(model)
    if not use_food_features:
        compounds = []
    data = [observed_design(model, t, compounds, heads) for t in train]
    zero = np.zeros((len(compounds) + 1, len(heads)))
    cuts = [max(1, len(x) // 2) for x, *_ in data]
    early_x = np.concatenate([d[0][:cut] for d, cut in zip(data, cuts)])
    early_y = np.concatenate([d[1][:cut] for d, cut in zip(data, cuts)])
    early_prior = fit_coefficients(early_x, early_y, zero, 1.0)
    scores = {strength: 0.0 for strength in RIDGES}
    count = 0
    for (x, y, logits, outcomes), cut in zip(data, cuts):
        for i in range(cut, len(x)):
            for strength in RIDGES:
                beta = fit_coefficients(x[:i], y[:i], early_prior, strength)
                predicted = 1 / (1 + np.exp(-np.clip(logits[i] + x[i] @ beta, -40, 40)))
                scores[strength] += float(np.sum((predicted - outcomes[i]) ** 2))
            count += len(heads)
    strength = min(scores, key=lambda s: (scores[s], -s))
    pooled = fit_coefficients(np.concatenate([d[0] for d in data]),
                              np.concatenate([d[1] for d in data]), zero, 1.0)
    return {"adaptation_version": VERSION, "compounds": compounds, "heads": heads,
            "use_food_features": use_food_features,
            "coefficients": pooled.tolist(), "ridge_strength": strength,
            "n_patients": len(train), "calibration_value_count": count,
            "calibration_mse": {str(s): loss / max(count, 1) for s, loss in scores.items()}}


class PatientCoefficientModel:
    def __init__(self, base_model, prior, coefficients):
        self._base_model = base_model
        self.prior = prior
        self.coefficients = np.asarray(coefficients)

    def __getattr__(self, name):
        return getattr(self._base_model, name)

    def predict(self, food, previous_symptoms, context=None, history=None):
        risk = self._base_model.rollout_do_risk([food], previous_symptoms, context, history=history)[0]
        delta = design(food, self.prior["compounds"]) @ self.coefficients
        values = {"gi": dict(risk.gi), "mh": dict(risk.mh)}
        for (domain, symptom), correction in zip(self.prior["heads"], delta):
            values[domain][symptom] = sigmoid(logit(getattr(risk, domain)[symptom]) + float(correction))
        # Synthetic burden labels are the same symptom means. Keep decisions,
        # prediction loss and LLM state on these consistently adapted heads.
        return RiskVector(gi=values["gi"], mh=values["mh"])

    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
        running_history = list(history or [])
        risks = []
        for food in foods:
            risk = self.predict(food, previous_symptoms, context, running_history)
            risks.append(risk)
            previous_symptoms = SymptomState(gi=risk.gi, mh=risk.mh)
            running_history.append(PatientObservation(
                (running_history[-1].time_index + 1) if running_history else 1,
                food, previous_symptoms, context or ContextFeatures()))
        return risks

    def estimate_family_contributions(self, food, previous_symptoms, context=None, history=None):
        base = self.predict(food, previous_symptoms, context, history).aggregate()
        contributions = {}
        graph = self.knowledge_graph
        for family in graph.family_exposures(food):
            removed = replace(food, compounds={compound: dose for compound, dose in food.compounds.items()
                              if family not in graph.prior_family_weights(compound)})
            other = self.predict(removed, previous_symptoms, context, history).aggregate()
            contributions[family] = tuple(a - b for a, b in zip(base, other))
        return contributions


def adapt(model, prefix, prior):
    x, y, _, _ = observed_design(model, prefix, prior["compounds"], prior["heads"])
    return PatientCoefficientModel(model, prior, fit_coefficients(
        x, y, prior["coefficients"], prior["ridge_strength"]))
