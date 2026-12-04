"""Train-only hierarchical dynamics for synthetic food recommendations.

This is a separate recommendation head, not an estimate of the population
model's coupling parameters. It fits observed logit severities to food doses,
previous symptoms, context and food-by-symptom interactions. A joint Gaussian
prior shares coefficient information across patients and symptom heads.
Only earlier observations update a held-out patient's posterior.
"""
import numpy as np

from ..schemas import RiskVector
from .adaptation import PatientCoefficientModel, layout, logit, sigmoid

VERSION = "patient_dynamics_hierarchical_v1"
EM_ITERATIONS = 30


def design(food, previous_symptoms, context, prior):
    doses = np.array([food.compounds.get(c, 0.0) for c in prior["compounds"]])
    symptoms = np.array([getattr(previous_symptoms, domain).get(symptom, 0.0)
                         for domain, symptom in prior["heads"]])
    values = context.values if context is not None else {}
    return np.r_[1.0, doses, symptoms,
                 [values.get(name, 0.0) for name in prior["contexts"]],
                 np.outer(symptoms, doses).ravel()]


def observed_design(trajectory, prior):
    x, y = [], []
    for previous, target in zip(trajectory.observations, trajectory.observations[1:]):
        x.append(design(target.food, previous.symptoms, previous.context, prior))
        y.append([logit(getattr(target.symptoms, domain)[symptom])
                  for domain, symptom in prior["heads"]])
    n_heads = len(prior["heads"])
    n_features = 1 + len(prior["compounds"]) + n_heads + len(prior["contexts"]) + n_heads * len(prior["compounds"])
    return np.asarray(x).reshape(-1, n_features), np.asarray(y).reshape(-1, n_heads)


def posterior(x, y, mean, covariance, noise_variance):
    """Gaussian update; coefficients flatten in feature-major/head-minor order."""
    mean = np.asarray(mean)
    covariance = np.asarray(covariance)
    if not len(x):
        return mean.copy(), covariance.copy()
    precision = np.linalg.inv(covariance)
    gram = np.kron(x.T @ x, np.eye(y.shape[1]))
    variance = np.linalg.inv(precision + gram / noise_variance)
    coefficients = variance @ (precision @ mean + (x.T @ y).ravel() / noise_variance)
    return coefficients, variance


def fit_prior(model, train):
    compounds, heads = layout(model)
    prior = {"adaptation_version": VERSION, "compounds": compounds, "heads": heads,
             "contexts": sorted({key for t in train for o in t.observations for key in o.context.values})}
    data = [(x, y) for t in train for x, y in [observed_design(t, prior)] if len(x)]
    return fit_design_prior(data, prior)


def fit_design_prior(data, prior):
    """Fit the shared coefficient distribution to already prepared training data."""
    heads = prior["heads"]
    if not data:
        raise ValueError("Hierarchical adaptation requires observed training transitions")
    size = data[0][0].shape[1] * len(heads)
    mean, covariance, noise = np.zeros(size), np.eye(size), 0.15
    grams = [np.kron(x.T @ x, np.eye(len(heads))) for x, _ in data]
    value_count = sum(y.size for _, y in data)
    # Fixed-budget empirical Bayes: no validation/test outcomes or oracle labels.
    for _ in range(EM_ITERATIONS):
        fitted = [posterior(x, y, mean, covariance, noise) for x, y in data]
        mean = np.mean([b for b, _ in fitted], axis=0)
        covariance = sum(v + np.outer(b - mean, b - mean) for b, v in fitted) / len(fitted)
        covariance = (covariance + covariance.T) / 2 + 1e-6 * np.eye(size)
        noise = max(sum(float(np.sum((y - x @ b.reshape(-1, len(heads))) ** 2))
                        + float(np.trace(gram @ v))
                        for (x, y), (b, v), gram in zip(data, fitted, grams)) / value_count, 1e-6)
    prior.update(coefficients=mean.reshape(-1, len(heads)).tolist(),
                 coefficient_covariance=covariance.tolist(), noise_variance=noise,
                 n_patients=len(data), training_value_count=value_count, em_iterations=EM_ITERATIONS)
    return prior


class HierarchicalPatientModel(PatientCoefficientModel):
    def predict(self, food, previous_symptoms, context=None, history=None):
        logits = design(food, previous_symptoms, context, self.prior) @ self.coefficients
        values = {"gi": {}, "mh": {}}
        for (domain, symptom), value in zip(self.prior["heads"], logits):
            values[domain][symptom] = sigmoid(float(value))
        return RiskVector(gi=values["gi"], mh=values["mh"])


def adapt(model, prefix, prior):
    if prior.get("adaptation_version") != VERSION:
        raise ValueError("Hierarchical adaptation requires a matching trained prior")
    x, y = observed_design(prefix, prior)
    coefficients, _ = posterior(x, y, np.asarray(prior["coefficients"]).ravel(),
                                prior["coefficient_covariance"], prior["noise_variance"])
    return HierarchicalPatientModel(model, prior, coefficients.reshape(-1, len(prior["heads"])))
