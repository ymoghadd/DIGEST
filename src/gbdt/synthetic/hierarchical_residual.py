"""Train-only hierarchical corrections to the population model's temporal logits.

The population predictor remains active. A joint empirical-Bayes prior shrinks
patient-specific corrections for food, previous symptoms, context and their
food interactions. Adaptation uses only transitions in the observed prefix.
"""
import numpy as np

from ..schemas import RiskVector
from . import hierarchical
from .adaptation import PatientCoefficientModel, layout, logit, sigmoid

VERSION = "patient_hierarchical_residual_v1"


def observed_design(model, trajectory, prior):
    x, y = hierarchical.observed_design(trajectory, prior)
    for index in range(1, len(trajectory.observations)):
        previous, target = trajectory.observations[index - 1:index + 1]
        risk = model.rollout_do_risk([target.food], previous.symptoms, previous.context,
                                     history=trajectory.observations[:index])[0]
        y[index - 1] -= [logit(getattr(risk, domain)[symptom])
                         for domain, symptom in prior["heads"]]
    return x, y


def fit_prior(model, train):
    compounds, heads = layout(model)
    config = model.component_config
    if not any((config.use_compound_features, config.use_family_features, config.use_pathway_features)):
        compounds = []
    prior = {"adaptation_version": VERSION, "compounds": compounds, "heads": heads,
             "contexts": sorted({key for t in train for o in t.observations for key in o.context.values}),
             "base_prediction": "population_temporal_symptom_logits"}
    data = [observed_design(model, t, prior) for t in train if len(t.observations) > 1]
    return hierarchical.fit_design_prior(data, prior)


class HierarchicalResidualModel(PatientCoefficientModel):
    def predict(self, food, previous_symptoms, context=None, history=None):
        risk = self._base_model.rollout_do_risk([food], previous_symptoms, context, history=history)[0]
        correction = hierarchical.design(food, previous_symptoms, context, self.prior) @ self.coefficients
        values = {"gi": dict(risk.gi), "mh": dict(risk.mh)}
        for (domain, symptom), value in zip(self.prior["heads"], correction):
            values[domain][symptom] = sigmoid(logit(getattr(risk, domain)[symptom]) + float(value))
        # In this synthetic benchmark, each domain's burden is its symptom mean.
        return RiskVector(gi=values["gi"], mh=values["mh"])


def adapt(model, prefix, prior):
    if prior.get("adaptation_version") != VERSION:
        raise ValueError("Hierarchical residual adaptation requires a matching trained prior")
    x, y = observed_design(model, prefix, prior)
    coefficients, _ = hierarchical.posterior(
        x, y, np.asarray(prior["coefficients"]).ravel(),
        prior["coefficient_covariance"], prior["noise_variance"])
    return HierarchicalResidualModel(model, prior, coefficients.reshape(-1, len(prior["heads"])))
