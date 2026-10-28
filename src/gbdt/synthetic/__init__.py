"""Independent synthetic mechanism benchmark; oracle objects never enter fitting."""

from .config import SCENARIOS, SimulatorConfig
from .simulator import generate_dataset
from . import selected2d
from .serving_scaled_v4_simulator import Simulator as ServingScaledV4Simulator
from .serving_scaled_nutrition_fodmap_v5_simulator import Simulator as DefaultSimulator
from . import pruned_gbdt_nutrition_fodmap_v5 as default_selected2d
DEFAULT_PATIENT_METHOD = default_selected2d.DEFAULT_PATIENT_METHOD
PATIENT_ADAPTATION_METHODS = default_selected2d.PATIENT_METHODS
from .strategy_response import (
    ARCHITECTURES as STRATEGY_RESPONSE_ARCHITECTURES,
    StrategyResponseModel,
    build_strategy_response_model,
)

__all__ = [
    "DEFAULT_DATASET_NAME",
    "DEFAULT_DATASET_RELATIVE_PATH",
    "DEFAULT_DATASET_VERSION",
    "DEFAULT_PATIENT_METHOD",
    "DefaultSimulator",
    "PATIENT_ADAPTATION_METHODS",
    "SCENARIOS",
    "SimulatorConfig",
    "STRATEGY_RESPONSE_ARCHITECTURES",
    "StrategyResponseModel",
    "build_strategy_response_model",
    "generate_dataset",
    "selected2d",
    "ServingScaledV4Simulator",
    "default_selected2d",
]

# New synthetic benchmark and default model for new GBDT experiments. Versioned
# v4 modules remain available for exact reproduction of historical results.
DEFAULT_DATASET_VERSION = "nutrition_fodmap_v5"
DEFAULT_DATASET_NAME = "dataset_nutrition_fodmap_v5"
DEFAULT_DATASET_RELATIVE_PATH = (
    "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5"
)
