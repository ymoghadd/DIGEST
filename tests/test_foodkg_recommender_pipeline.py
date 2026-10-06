import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure'
sys.path.insert(0, str(HERE))
from foodkg_recommender import score_menu, graph_weights, upstream_functions
from shared_recommender import recommend, recommend_scores


def catalog():
    return json.loads((HERE.parent/'with_exposure_descriptors/dataset/food_catalog.json').read_text())


def test_scalar_selection_equals_symptom_selection_with_eligibility_and_ties():
    p = np.array([[[.2, .6], [.4, .4], [.1, .1]]])
    eligible = np.array([[True, True, False]])
    ids = ['z', 'a', 'b']
    np.testing.assert_array_equal(recommend(p, eligible, ids), recommend_scores(p.mean(-1), eligible, ids))
    np.testing.assert_array_equal(recommend_scores(p.mean(-1), eligible, ids), [1])


def test_graph_projection_and_propagation_follow_released_equations():
    cat = catalog()
    q = np.c_[cat['normalized_compound_doses'], np.zeros((42, 8))]
    score, report = score_menu(cat, q)
    weights = graph_weights(cat)
    normalization, similarity = upstream_functions()
    factors = {'G': 1., 'MG': 1000., 'UG': 1e6}
    amounts = q[:, :22]*np.asarray(cat['compound_normalization_grams'])*np.array([factors[n['unit']] for n in cat['nutrients']])
    active = np.ptp(amounts, axis=1) != 0
    x = np.zeros_like(amounts)
    x[active] = normalization(amounts[active].copy())
    for i, j in [(0, 1), (3, 4), (20, 21)]:
        if active[i] and active[j]:
            assert report['similarity'][i, j] == similarity(x[i], x[j])
    raw = x@weights
    np.testing.assert_allclose(raw, report['projected_channels'])
    supported = report['supported']
    expected = ((raw.T@report['similarity'])[:, supported]/report['similarity'].sum(0)[supported]).T
    np.testing.assert_allclose(expected, report['propagated_channels'][supported])
    expected_risk = report['propagated_channels']@np.array([-1., 1., -1., 1.])
    np.testing.assert_allclose(score, expected_risk, atol=1e-12)


def test_serving_and_unmapped_descriptors_cannot_change_original_normalized_graph_score():
    cat = catalog()
    q = np.c_[cat['normalized_compound_doses'], np.zeros((42, 8))]
    first, _ = score_menu(cat, q)
    changed = q.copy()*1.7
    changed[:, 22:] = 123
    second, _ = score_menu(cat, changed)
    np.testing.assert_allclose(first, second, rtol=1e-11, atol=1e-11)
