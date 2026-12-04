"""Independent native replay checks for graph-only pathway fitting."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure'
sys.path[:0] = [str(HERE), str(ROOT/'src'), '/tmp/digest-doflow-deps']
from transparent_pathways import NativeExposureGBDT, PathwayDesign, set_weights, edges, fit_weights


@pytest.fixture
def case():
    cat = json.loads((HERE.parent/'with_exposure_descriptors/dataset/food_catalog.json').read_text())
    model = NativeExposureGBDT(cat, {'variant': 'reference'}).load(
        HERE/'runs/native_exposure_upstream_mse/results/seed_202/digest/candidates/0')
    with np.load(HERE.parent/'with_exposure_descriptors/dataset/seed_202/observed.npz') as saved:
        raw = saved['raw'][70:71, :5].copy()
        ctx = saved['contexts'][70:71, :5].copy()
        actions = saved['actions'][70:71, :5].copy()
        queries = saved['candidate_doses'][70:71, :4].copy()
    return model, raw, ctx, actions, queries


def test_cache_matches_native_for_changed_weights_and_saved_checkpoint(case, tmp_path):
    model, raw, ctx, actions, queries = case
    design = PathwayDesign(model, raw, ctx, actions, queries, [0])
    original_parameters = model.model.parameters.to_dict()
    prior = copy.deepcopy(model.prior)
    for multipliers in (np.ones(4), np.array([.5, 1.2, 1.7, 2.])):
        set_weights(model, design.edge_list, multipliers)
        replay = model.replay(raw, ctx, actions, queries, [0])
        np.testing.assert_allclose(design.predict(multipliers), replay, rtol=0, atol=1e-9)
    assert model.model.parameters.to_dict() == original_parameters
    assert model.prior == prior
    model.save(tmp_path)
    loaded = copy.deepcopy(model).load(tmp_path)
    np.testing.assert_allclose(loaded.replay(raw, ctx, actions, queries, [0]), replay, rtol=0, atol=1e-12)


def test_prefix_predictions_do_not_use_future_observations(case):
    model, raw, ctx, actions, queries = case
    multipliers = np.array([.8, 1.1, 1.4, .6])
    before = PathwayDesign(model, raw, ctx, actions, queries, [0]).predict(multipliers)
    raw[:, 3:] = .9
    ctx[:, 3:] = .8
    after = PathwayDesign(model, raw, ctx, actions, queries, [0]).predict(multipliers)
    np.testing.assert_allclose(before[:, :3], after[:, :3], rtol=0, atol=1e-12)


def test_factual_cache_equals_candidate_cache_and_fit_preserves_bounds(case):
    model, raw, ctx, actions, queries = case
    full = PathwayDesign(model, raw, ctx, actions, queries, [0])
    factual = PathwayDesign(model, raw, ctx, actions, queries, [0], factual_only=True)
    weights, status = fit_weights(factual, .01)
    assert np.all((weights >= .5) & (weights <= 2.))
    assert status['objective'] <= status['initial_objective']
    np.testing.assert_allclose(factual.predict(weights)[0, :, 0],
                              full.predict(weights)[0, np.arange(4), actions[0, 1:]], rtol=0, atol=1e-9)
