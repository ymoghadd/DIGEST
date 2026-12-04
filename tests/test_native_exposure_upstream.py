"""Information access and upstream parity checks for the corrected comparison."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure'
sys.path[:0] = [str(HERE), str(ROOT/'src'), str(ROOT/'scripts'),
               str(ROOT/'comparisons/biological_benchmark'), '/tmp/digest-doflow-deps']
import numpy as np
import torch
from native_exposure_models import RepositoryDoFlow, exposure_catalog, factual_mse, upstream_classes


def test_descriptors_are_native_inputs_without_fabricated_graph_edges():
    import json
    cat = json.loads((HERE.parent/'with_exposure_descriptors/dataset/food_catalog.json').read_text())
    expanded = exposure_catalog(cat)
    assert len(cat['features']) == 22
    assert expanded['features'][22:] == cat['exposure_features']
    assert np.asarray(expanded['compound_available'])[:, 22:].all()
    for name in cat['exposure_features']:
        assert expanded['graph']['compound_to_family'][name] == {}
    from native_exposure_models import original
    dose = np.arange(30)/30
    food = original.food(expanded, 0, dose)
    for j, name in enumerate(cat['exposure_features'], 22):
        assert food.compounds[name] == dose[j]


def test_shared_loss_torch_matches_numpy():
    target = np.array([[.2, .6], [.4, .8]])
    prediction = np.array([[.1, .4], [.5, .9]])
    assert np.isclose(factual_mse(prediction, target),
                      factual_mse(torch.tensor(prediction), torch.tensor(target)).item())


def test_doflow_prefix_does_not_read_future_outcomes():
    torch.set_num_threads(1)
    torch.manual_seed(1)
    model = RepositoryDoFlow({'hidden': 3, 'updates': 1}, device='cpu')
    rng = np.random.default_rng(2)
    raw = rng.random((2, 5, 32))
    context = rng.random((2, 5, 12))
    with torch.no_grad():
        first = model.prefix_prediction(raw, context, [0, 1], 3)
        changed = raw.copy()
        changed[:, 3:] = 100
        changed_context = context.copy()
        changed_context[:, 3:] = -100
        second = model.prefix_prediction(changed, changed_context, [0, 1], 3)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    _, RNN, CNF = upstream_classes()
    assert all(isinstance(rn, type(model.rnns[0])) for rn in model.rnns)
    reference = CNF(1, model.cnfs[42].cond_dim, 64, 3)
    reference.load_state_dict(model.cnfs[42].state_dict())
    s = torch.full((2, 1), .5)
    state = torch.zeros(2, 1+reference.cond_dim)
    torch.testing.assert_close(reference(s, state), model.cnfs[42](s, state), rtol=0, atol=0)
