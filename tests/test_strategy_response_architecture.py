import pytest

torch = pytest.importorskip("torch")

from digest.synthetic.strategy_response import (
    ARCHITECTURES,
    StrategyResponseModel,
    build_strategy_response_model,
)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_strategy_response_architecture_predicts_weekly_gi_and_mh(architecture):
    model = build_strategy_response_model(architecture)
    baseline = torch.tensor([[0.4, 0.3], [0.6, 0.2]], dtype=torch.float32)
    arms = torch.tensor([0, 2])
    weeks = torch.arange(1, 7, dtype=torch.float32) / 6

    predictions = model(baseline, arms, weeks)

    assert model.architecture == architecture
    assert predictions.shape == (2, 6, 2)
    assert torch.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()


def test_strategy_response_default_is_validated_factorized_nonlinear_architecture():
    model = StrategyResponseModel()

    assert model.architecture == "factorized_nonlinear"
    assert isinstance(model.state, torch.nn.Sequential)


def test_strategy_response_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="architecture must be one of"):
        build_strategy_response_model("unknown")
