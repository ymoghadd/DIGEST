"""Check recommendation eligibility, outcome weighting, and deterministic ties."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/shared_recommender.py'
spec = importlib.util.spec_from_file_location('shared_exposure_recommender', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_eligibility_and_equal_outcome_weights():
    # Food 0 looks best but is ineligible; food 2 has the best combined burden.
    predictions = np.array([[[[0., 0.], [.1, .9], [.3, .4]]]])
    actual = module.recommend(predictions, np.array([[[False, True, True]]]), ['a', 'b', 'c'])
    np.testing.assert_array_equal(actual, [[2]])


def test_food_id_ties_are_independent_of_catalog_order():
    predictions = np.array([[[.2, .4], [.4, .2], [.9, .9]]])
    eligible = np.ones((1, 3), dtype=bool)
    ids = ['z', 'a', 'b']
    selected = module.recommend(predictions, eligible, ids)
    assert ids[selected[0]] == 'a'
    order = [2, 0, 1]
    reordered_ids = [ids[i] for i in order]
    reordered = module.recommend(predictions[:, order], eligible[:, order], reordered_ids)
    assert reordered_ids[reordered[0]] == 'a'


def test_no_eligible_food_is_rejected():
    with pytest.raises(ValueError, match='eligible food'):
        module.recommend(np.zeros((1, 2, 2)), np.zeros((1, 2), dtype=bool), ['a', 'b'])
