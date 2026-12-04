"""Regression coverage for objective alignment and train-only patient dynamics."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from digest.recommender import DigestRecommender
from digest.schemas import ContextFeatures, PatientObservation, PatientTrajectory, RiskVector, SymptomState
from digest.synthetic import SimulatorConfig, generate_dataset
from digest.synthetic.foods import food_graph, food_library
from digest.synthetic import hierarchical
from digest.synthetic.evaluation import evaluate_existing_recommender


def vocabulary_model():
    # Hierarchical fitting needs vocabulary, never population predictions/oracles.
    return SimpleNamespace(knowledge_graph=food_graph(), parameters=SimpleNamespace(
        gi_symptoms=['abdominal_pain'], mh_symptoms=['fatigue']))


def test_posterior_shares_evidence_across_heads_and_has_exact_cold_start():
    mean = np.array([0., 0.])
    covariance = np.array([[1., -.8], [-.8, 1.]])
    x = np.array([[1.]])
    y = np.array([[1., 0.]])
    fitted, variance = hierarchical.posterior(x, y, mean, covariance, 1.)
    # Direct Gaussian conditioning, independent of implementation's precision form.
    expected = covariance @ np.linalg.solve(covariance + np.eye(2), y.ravel())
    assert np.allclose(fitted, expected)
    assert fitted[1] < 0
    assert np.all(np.linalg.eigvalsh(variance) > 0)
    cold, cold_cov = hierarchical.posterior(x[:0], y[:0], mean, covariance, 1.)
    assert np.array_equal(cold, mean)
    assert np.array_equal(cold_cov, covariance)


def test_features_use_incoming_food_and_preceding_state_and_context():
    dataset = generate_dataset(SimulatorConfig(patients=3, observations=30))
    trajectory = dataset.observed[0]
    prior = {'compounds': ['synthetic_c1', 'synthetic_c2'],
             'heads': [('gi', 'abdominal_pain'), ('mh', 'fatigue')],
             'contexts': ['synthetic_context']}
    x, y = hierarchical.observed_design(trajectory, prior)
    previous, target = trajectory.observations[:2]
    assert x[0, 1:3] == pytest.approx(list(target.food.compounds.values()))
    assert x[0, 3:5] == pytest.approx([previous.symptoms.gi['abdominal_pain'], previous.symptoms.mh['fatigue']])
    assert x[0, 5] == previous.context.values['synthetic_context']
    assert 1 / (1 + np.exp(-y[0])) == pytest.approx([target.symptoms.gi['abdominal_pain'], target.symptoms.mh['fatigue']])


def test_training_prior_and_evaluation_do_not_use_future_patient_outcomes():
    dataset = generate_dataset(SimulatorConfig(patients=10, observations=30))
    train, validation, _ = dataset.splits()
    model = vocabulary_model()
    snapshot = [asdict(t) for t in train]
    prior = hierarchical.fit_prior(model, train)
    assert prior['n_patients'] == len(train)
    assert prior['training_value_count'] == len(train) * 29 * 2
    assert np.all(np.linalg.eigvalsh(prior['coefficient_covariance']) > 0)
    assert [asdict(t) for t in train] == snapshot
    trajectory = validation[0]
    prefix = replace(trajectory, observations=trajectory.observations[:1])
    cold = hierarchical.adapt(model, prefix, prior)
    assert np.array_equal(cold.coefficients, prior['coefficients'])
    kwargs = dict(adapt_patients=True, patient_adaptation='hierarchical', coefficient_prior=prior)
    result = evaluate_existing_recommender(dataset, [trajectory], model, **kwargs)
    changed = replace(trajectory, observations=[
        replace(o, symptoms=SymptomState(gi={'abdominal_pain': .99}, mh={'fatigue': .01})) if i >= 5 else o
        for i, o in enumerate(trajectory.observations)])
    again = evaluate_existing_recommender(dataset, [changed], model, **kwargs)
    for before, after in zip(result['rows'][:5], again['rows'][:5]):
        assert before['model_food_id'] == after['model_food_id']
        assert before['patient_coefficients'] == after['patient_coefficients']
    assert result['recommendation_objective'] == 'weighted_joint_burden'
    with pytest.raises(ValueError, match='matching trained prior'):
        hierarchical.adapt(model, prefix, {**prior, 'adaptation_version': 'old'})


def test_joint_burden_option_removes_ranking_penalty_but_preserves_history():
    foods = food_library()[:2]
    seen = []

    class Model:
        knowledge_graph = food_graph()

        def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
            seen.append(history)
            return [RiskVector(gi={'pain': .10 if f.food_id == foods_all[0].food_id else .11},
                               mh={'fatigue': .10 if f.food_id == foods_all[0].food_id else .11}) for f in foods]

        def estimate_family_contributions(self, *args, **kwargs):
            return {'synthetic_g2': (1., 1.)}

    foods_all = foods
    state = SymptomState(gi={'pain': 1.}, mh={'fatigue': 1.})
    history = [PatientObservation(0, foods[0], state, ContextFeatures())]
    penalized = DigestRecommender(Model()).recommend(foods, state, history=history)
    aligned = DigestRecommender(Model(), use_anchor_delta_objective=False).recommend(foods, state, history=history)
    assert penalized.chosen_food == foods[1]
    assert aligned.chosen_food == foods[0]
    assert aligned.ranked_candidates[0].objective == pytest.approx(.10)
    assert seen and all(h is history for h in seen)
