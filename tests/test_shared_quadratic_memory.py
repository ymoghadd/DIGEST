"""Check variable-serving factorization against the original quadratic-memory basis."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/quadratic_memory_model.py'
spec = importlib.util.spec_from_file_location('tested_shared_quadratic_memory', SOURCE)
qm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qm)


def test_factorization_preserves_original_fixed_dose_basis():
    rng = np.random.default_rng(81)
    d, patients, times, foods = 3, 2, 5, 4
    doses = rng.uniform(.1, 1., size=(foods, d))
    actions = rng.integers(foods, size=(patients, times))
    raw = np.concatenate([doses[actions], rng.uniform(size=(patients, times, 2))], axis=-1)
    ctx = rng.uniform(size=(patients, times, 2))
    queries = np.broadcast_to(doses, (patients, times-1, foods, d)).copy()
    saved = qm.fit_basis(raw, ctx, queries, actions, np.array([0]), np.ones((foods, 22)))
    ex, st, ei, si, scale = qm.factors(raw, ctx, queries, saved, [0, 1])
    factored = (ex[..., ei]*st[:, None, si]/scale).reshape(patients, times-1, foods, -1)
    original, _ = qm.original.fit_transform(raw, ctx, doses, actions, [0])
    core = d+d*(d+1)//2
    width = st.shape[-1]
    # Map original basis ordering (constant/first five/memory blocks) to factors.
    mapping = list(np.arange(core)*width)
    for states in [range(1, 6), range(6, width)]:
        for exposure_ids in [range(d), range(d, core)]:
            mapping.extend(e*width+s for e in exposure_ids for s in states)
    np.testing.assert_allclose(factored[..., mapping], original, atol=1e-10, rtol=1e-10)


def test_eligible_pair_objective_and_gradient():
    assert qm.verify()['gradient_max_error'] < 1e-8
