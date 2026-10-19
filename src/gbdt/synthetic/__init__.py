"""Independent synthetic mechanism benchmark; oracle objects never enter fitting."""

from .config import SCENARIOS, SimulatorConfig
from .simulator import generate_dataset
from . import selected2d
from .serving_scaled_v4_simulator import Simulator as ServingScaledV4Simulator
from .strategy_response import (
    ARCHITECTURES as STRATEGY_RESPONSE_ARCHITECTURES,
    StrategyResponseModel,
    build_strategy_response_model,
)

__all__ = [
    "SCENARIOS",
    "SimulatorConfig",
    "STRATEGY_RESPONSE_ARCHITECTURES",
    "StrategyResponseModel",
    "build_strategy_response_model",
    "generate_dataset",
    "selected2d",
    "ServingScaledV4Simulator",
]
