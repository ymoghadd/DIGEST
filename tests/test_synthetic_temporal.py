"""Temporal recommendation features must use only observable history."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from digest.model import (PatientParameters, _history_family_feature_values,
                        _history_feature_values, _latent_patient_state_values)
from digest.schemas import SymptomState
from digest.synthetic import SimulatorConfig, generate_dataset
from digest.synthetic.foods import food_graph, food_library
from digest.synthetic import hierarchical, temporal_hierarchical as temporal
from digest.synthetic.evaluation import evaluate_existing_recommender


@pytest.fixture(scope='module')
def fitted():
    dataset = generate_dataset(SimulatorConfig(patients=10, observations=30))
    graph = food_graph()
    model = SimpleNamespace(knowledge_graph=graph, parameters=PatientParameters(
        gi_symptoms=['abdominal_pain'], mh_symptoms=['fatigue'],
        compound_family_weights=graph.compound_to_family))
    train, validation, _ = dataset.splits()
    prior = temporal.fit_prior(model, train)
    return dataset, model, train, validation, prior


def test_original_helpers_and_irregular_time_windows_are_reused(fitted):
    _, model, train, _, _ = fitted
    history = [replace(o, time_index=i * 10) for i, o in enumerate(train[0].observations[:4])]
    actual = temporal.history_features(model, history)
    expected = {**_history_feature_values(history),
                **_history_family_feature_values(history, model.parameters, model.knowledge_graph),
                **_latent_patient_state_values(history)}
    assert actual == expected
    family = next(iter(model.parameters.family_exposures(history[-1].food, model.knowledge_graph)))
    assert actual[f'lag_family::{family}::mean_7d'] == model.parameters.family_exposures(
        history[-1].food, model.knowledge_graph)[family]


def test_scaling_uses_only_training_prefixes_and_prior_roundtrips(fitted):
    import json
    _, model, train, validation, prior = fitted
    assert prior['n_patients'] == len(train)
    raw = np.array([temporal.raw_history_design(model, t.observations[i].food,
                    t.observations[:i], prior) for t in train for i in range(1, len(t.observations))])
    assert np.allclose(prior['history_center'], raw.mean(axis=0))
    assert np.all(np.array(prior['history_scale']) > 0)
    assert np.all(np.linalg.eigvalsh(prior['coefficient_covariance']) > 0)
    prefix = replace(validation[0], observations=validation[0].observations[:1])
    restored = json.loads(json.dumps(prior))
    cold = temporal.adapt(model, prefix, restored)
    assert np.array_equal(cold.coefficients, prior['coefficients'])
    with pytest.raises(ValueError, match='matching trained prior'):
        hierarchical.adapt(model, prefix, prior)
    with pytest.raises(ValueError, match='matching trained prior'):
        temporal.adapt(model, prefix, {**prior, 'adaptation_version': hierarchical.VERSION})


def test_temporal_head_responds_to_earlier_history_with_same_latest_state(fitted):
    _, model, _, validation, prior = fitted
    history = validation[0].observations[:8]
    alternate = [replace(o, symptoms=SymptomState(gi={'abdominal_pain': .95}, mh={'fatigue': .05}))
                 for o in history[:-1]] + [history[-1]]
    base_size = len(hierarchical.design(history[-1].food, history[-1].symptoms, history[-1].context, prior))
    beta = np.zeros_like(prior['coefficients'])
    beta[base_size + prior['history_features'].index('latent_state::gi_level'), 0] = .2
    working = temporal.TemporalHierarchicalPatientModel(model, prior, beta)
    last = history[-1]
    a = working.predict(last.food, last.symptoms, last.context, history)
    b = working.predict(last.food, last.symptoms, last.context, alternate)
    assert abs(a.gi['abdominal_pain'] - b.gi['abdominal_pain']) > .01
    snapshot = [asdict(o) for o in history]
    rollout = working.rollout_do_risk(food_library()[:2], last.symptoms, last.context, history)
    assert len(rollout) == 2
    assert [asdict(o) for o in history] == snapshot


def test_future_outcomes_cannot_change_earlier_temporal_recommendations(fitted):
    dataset, model, _, validation, prior = fitted
    original = validation[0]
    changed = replace(original, observations=[
        replace(o, symptoms=SymptomState(gi={'abdominal_pain': .99}, mh={'fatigue': .01})) if i >= 5 else o
        for i, o in enumerate(original.observations)])
    kwargs = dict(adapt_patients=True, patient_adaptation='hierarchical_temporal', coefficient_prior=prior)
    before = evaluate_existing_recommender(dataset, [original], model, **kwargs)
    after = evaluate_existing_recommender(dataset, [changed], model, **kwargs)
    assert before['recommendation_model'] == 'hierarchical_temporal_observed_dynamics'
    for a, b in zip(before['rows'][:5], after['rows'][:5]):
        assert a['model_food_id'] == b['model_food_id']
        assert a['patient_coefficients'] == b['patient_coefficients']


@pytest.mark.parametrize('method', ['hierarchical', 'hierarchical_temporal'])
def test_benchmark_cli_keeps_default_and_routes_temporal_option(tmp_path, monkeypatch, method):
    import runpy
    import sys
    from pathlib import Path
    import digest.synthetic.evaluation as evaluation
    calls = []

    def benchmark(*args, **kwargs):
        calls.append(kwargs)
        return {'ground_truth': {}, 'evaluation': {'test': {'existing_ablation_metrics': {}}},
                'diagnostics': {'test': {}}}

    monkeypatch.setattr(evaluation, 'run_benchmark', benchmark)
    flags = [] if method == 'hierarchical' else ['--patient-adaptation', method]
    monkeypatch.setattr(sys, 'argv', ['benchmark', '--output', str(tmp_path), '--scenarios', 'null',
                                    '--patients', '6', '--observations', '30', *flags])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/run_synthetic_coupling_benchmark.py'),
                  run_name='__main__')
    assert calls[0]['patient_adaptation'] == method
