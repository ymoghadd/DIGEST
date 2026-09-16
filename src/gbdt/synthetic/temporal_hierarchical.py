"""Optional hierarchical head using the original model's observed-history features.

The latent features are deterministic summaries of observed prefixes, not oracle
latent variables. Scaling and feature vocabulary are learned on training prefixes.
The plain hierarchical model is unchanged and remains the default comparator.
"""
import numpy as np

from ..model import (_history_family_feature_values, _history_feature_values,
                     _latent_patient_state_values)
from ..schemas import RiskVector
from . import hierarchical
from .adaptation import layout, sigmoid

VERSION = "patient_dynamics_hierarchical_temporal_v1"


def history_features(model, history):
    return {**_history_feature_values(history),
            **_history_family_feature_values(history, model.parameters, model.knowledge_graph,
                                             include_distributed_lags=True),
            **_latent_patient_state_values(history)}


def raw_history_design(model, food, history, prior):
    features = history_features(model, history)
    values = [features.get(name, 0.0) for name in prior["history_features"]]
    # Allow estimated state to modify the candidate's effects, not only baseline.
    values.extend(food.compounds.get(compound, 0.0) * features.get(state, 0.0)
                  for compound, state in prior["state_food_interactions"])
    return np.asarray(values)


def design(model, food, symptoms, context, history, prior):
    base = hierarchical.design(food, symptoms, context, prior)
    extra = raw_history_design(model, food, history, prior)
    return np.r_[base, (extra - prior["history_center"]) / prior["history_scale"]]


def observed_design(model, trajectory, prior):
    _, y = hierarchical.observed_design(trajectory, prior)
    x = [design(model, target.food, previous.symptoms, previous.context,
                trajectory.observations[:index], prior)
         for index, (previous, target) in enumerate(zip(trajectory.observations, trajectory.observations[1:]), 1)]
    n_heads = len(prior["heads"])
    size = 1 + len(prior["compounds"]) + n_heads + len(prior["contexts"]) + n_heads * len(prior["compounds"])
    size += len(prior["history_center"])
    return np.asarray(x).reshape(-1, size), y


def fit_prior(model, train):
    compounds, heads = layout(model)
    prefixes = [(t, i) for t in train for i in range(1, len(t.observations))]
    if not prefixes:
        raise ValueError("Temporal adaptation requires observed training transitions")
    names = sorted({name for t, i in prefixes for name in history_features(model, t.observations[:i])})
    states = [name for name in names if name.startswith("latent_state::")]
    prior = {"adaptation_version": VERSION, "compounds": compounds, "heads": heads,
             "contexts": sorted({key for t in train for o in t.observations for key in o.context.values}),
             "history_features": names,
             "state_food_interactions": [(c, s) for c in compounds for s in states],
             "feature_source": "original_model_observed_history_helpers"}
    raw = np.array([raw_history_design(model, t.observations[i].food, t.observations[:i], prior)
                    for t, i in prefixes])
    prior["history_center"] = raw.mean(axis=0).tolist()
    # Constant features remain zero on the training data; no held-out scaling.
    prior["history_scale"] = np.where(raw.std(axis=0) > 1e-8, raw.std(axis=0), 1.0).tolist()
    data = [observed_design(model, t, prior) for t in train if len(t.observations) > 1]
    return hierarchical.fit_design_prior(data, prior)


class TemporalHierarchicalPatientModel(hierarchical.HierarchicalPatientModel):
    def predict(self, food, previous_symptoms, context=None, history=None):
        logits = design(self._base_model, food, previous_symptoms, context,
                        list(history or []), self.prior) @ self.coefficients
        values = {"gi": {}, "mh": {}}
        for (domain, symptom), value in zip(self.prior["heads"], logits):
            values[domain][symptom] = sigmoid(float(value))
        return RiskVector(gi=values["gi"], mh=values["mh"])


def adapt(model, prefix, prior):
    if prior.get("adaptation_version") != VERSION:
        raise ValueError("Temporal adaptation requires a matching trained prior")
    x, y = observed_design(model, prefix, prior)
    coefficients, _ = hierarchical.posterior(x, y, np.asarray(prior["coefficients"]).ravel(),
                                             prior["coefficient_covariance"], prior["noise_variance"])
    return TemporalHierarchicalPatientModel(model, prior, coefficients.reshape(-1, len(prior["heads"])))
