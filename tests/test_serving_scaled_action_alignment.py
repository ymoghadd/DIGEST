import numpy as np
import json
from pathlib import Path

from comparisons.food_recommendation_augmented import data as serving_data

from comparisons.food_recommendation_augmented.serving_scaled_alignment_v4 import (
    dr_policy_value,
    factual_mse,
    transition_action,
)


def test_filter_transition_uses_action_that_caused_next_outcome():
    actions = np.array([[3, 7, 2, 9]])
    assert transition_action(actions, 0, 0) == 7
    assert transition_action(actions, 0, 1) == 2


def test_factual_mse_uses_same_t_plus_one_logged_actions():
    raw = np.zeros((1, 3, 4), dtype=float)
    raw[0, 1:, -2:] = [[0.2, 0.4], [0.6, 0.8]]
    actions = np.array([[0, 1, 2]])
    pred = np.full((1, 2, 3, 2), 99.0)
    pred[0, 0, 1] = [0.2, 0.4]
    pred[0, 1, 2] = [0.6, 0.8]
    assert factual_mse(pred, raw, actions, [0]) == 0.0


def test_dr_value_uses_same_t_plus_one_action_for_matching_and_outcome():
    raw = np.zeros((1, 2, 4), dtype=float)
    raw[0, 1, -2:] = [0.2, 0.4]
    actions = np.array([[2, 1]])
    # Food 1 is both the logged and recommended action; its prediction is 0.3.
    pred = np.array([[[[0.8, 0.8], [0.3, 0.3], [0.9, 0.9]]]])
    value = dr_policy_value(pred, raw, actions, [0], propensity=0.5)
    # Direct term 0.3 plus inverse-propensity residual (0.3 - 0.3) / 0.5.
    assert np.isclose(value, 0.3)


def test_generated_oracle_and_factual_rows_match_simulator_bit_for_bit(tmp_path):
    source = Path(serving_data.__file__).resolve().parent / "dataset_serving_scaled_v4"
    catalog = json.loads((source / "food_catalog.json").read_text())
    cohort = serving_data.generate(101, "moderate", catalog, output_root=tmp_path)
    observed = np.load(cohort / "observed.npz")
    oracle = np.load(cohort / "oracle.npz")
    manifest = json.loads((cohort / "manifest.json").read_text())
    raw, contexts, actions = (observed[k] for k in ("raw", "contexts", "actions"))
    simulator = serving_data.Simulator(101, catalog, alignment=0.)
    for patient_id, patient in enumerate(manifest["patient_latent_parameters"]):
        rows = simulator.factual_transitions(raw, contexts, actions, patient_id, patient)
        for t, row in enumerate(rows):
            assert row["food"] == transition_action(actions, patient_id, t)
            assert np.array_equal(row["memory"], oracle["memories"][patient_id, t])
            for food in range(len(simulator.doses)):
                expected = simulator.mean(food, row["previous"], row["context"],
                                          row["memory"], patient)
                assert np.array_equal(expected, oracle["means"][patient_id, t, food])
