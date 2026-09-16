"""Independent synthetic mechanism benchmark; oracle objects never enter fitting."""

from .config import SCENARIOS, SimulatorConfig
from .simulator import generate_dataset

__all__ = ["SCENARIOS", "SimulatorConfig", "generate_dataset"]
