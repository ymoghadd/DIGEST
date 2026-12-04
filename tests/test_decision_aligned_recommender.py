import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure'
sys.path[:0] = [str(HERE), str(ROOT/'src'), str(ROOT/'scripts'),
               str(ROOT/'comparisons/biological_benchmark'), '/tmp/digest-doflow-deps']
from decision_aligned_doflow import DecisionAlignedDoFlow, cached_condition_sample
from shared_neighbor_policy import state_features, recommend_blended
from shared_recommender import recommend_scores


def test_cached_flow_matches_original_sampler():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    model = DecisionAlignedDoFlow({'hidden': 3, 'updates': 1}, device='cpu')
    flow = model.cnfs[42]
    condition = torch.randn(2, flow.cond_dim)
    initial = torch.randn(8, 1)
    with torch.no_grad():
        actual = cached_condition_sample(flow, condition, initial, 4, 5)
        expected = flow.sample(condition.repeat_interleave(4, 0), num_steps=5, method='rk4', z0=initial)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_alignment_reads_candidate_action_and_no_future_symptoms():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = DecisionAlignedDoFlow({'hidden': 3, 'updates': 1}, device='cpu')
    rng = np.random.default_rng(2)
    raw, context = rng.random((2, 5, 32)), rng.random((2, 5, 12))
    query = rng.random((2, 4, 3, 30))
    with torch.no_grad():
        actual = model.decision_prediction(raw, context, query, [0, 1], 3)
        changed = raw.copy()
        changed[:, 3:] = 123
        changed_context = context.copy()
        changed_context[:, 3:] = -123
        same = model.decision_prediction(changed, changed_context, query, [0, 1], 3)
    torch.testing.assert_close(actual, same, atol=0, rtol=0)
    assert not torch.allclose(actual[:, 0], actual[:, 1], atol=1e-9, rtol=0)


def test_shared_neighbor_features_are_prefix_only_and_zero_weight_recovers_baseline():
    rng = np.random.default_rng(1)
    raw, context = rng.random((2, 5, 32)), rng.random((2, 5, 12))
    serving = np.ones((2, 5))
    before = state_features(raw, context, serving)
    raw[:, 3:] = 100
    context[:, 3:] = 100
    after = state_features(raw, context, serving)
    np.testing.assert_array_equal(before[:, :3], after[:, :3])
    scores = np.array([[.3, .2, .1]])
    eligible = np.array([[True, True, False]])
    np.testing.assert_array_equal(recommend_blended(scores, -scores, eligible, ['a', 'b', 'c'], 0),
                                  recommend_scores(scores, eligible, ['a', 'b', 'c']))
