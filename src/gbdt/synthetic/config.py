from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True, slots=True)
class Coupling:
    gi_to_mh_direct: float = 0.0
    gi_to_mh_mediated: float = 0.0
    mh_to_gi_direct: float = 0.0
    mh_to_gi_mediated: float = 0.0


SCENARIOS = {
    "null": Coupling(),
    "direct": Coupling(gi_to_mh_direct=1.0),
    "mediated": Coupling(gi_to_mh_mediated=1.5),
    "combined": Coupling(gi_to_mh_direct=1.0, gi_to_mh_mediated=1.5),
    "reverse": Coupling(mh_to_gi_direct=1.0, mh_to_gi_mediated=1.5),
    "bidirectional": Coupling(1.0, 1.5, 1.0, 1.5),
}


@dataclass(frozen=True, slots=True)
class SimulatorConfig:
    seed: int = 2026
    patients: int = 100
    observations: int = 50
    coupling: Coupling = field(default_factory=Coupling)
    # Uniform, persistent nuisance parameters; endpoints are saved in configuration.
    baseline_gi: tuple[float, float] = (-1.8, -1.2)
    baseline_mh: tuple[float, float] = (-1.8, -1.2)
    gi_persistence: tuple[float, float] = (0.6, 1.2)
    mh_persistence: tuple[float, float] = (0.6, 1.2)
    food_sensitivity: tuple[float, float] = (-1.3, 1.3)
    noise_scale: tuple[float, float] = (0.25, 0.5)
    context_sensitivity: tuple[float, float] = (0.2, 0.5)
    preference: tuple[float, float] = (-0.5, 0.5)
    exploration: float = 0.2
    # Each compound trades off the two symptom domains. The previous values
    # made every exposure increase the equally weighted joint burden, so the
    # homogeneous positive sensitivity made one low-exposure candidate dominate. These
    # opposing effects make different partial-support foods optimal under
    # different states and coupling directions.
    food_effect_gi: tuple[float, float] = (1.5, -2.0)
    food_effect_mh: tuple[float, float] = (-2.0, 1.5)

    def __post_init__(self):
        if self.patients < 3 or self.observations < 30:
            raise ValueError("Require >=3 patients and >=30 daily observations")
        if not 0 < self.exploration <= 1:
            raise ValueError("exploration must be in (0, 1]")
        for name in ("baseline_gi", "baseline_mh", "gi_persistence", "mh_persistence",
                     "food_sensitivity", "noise_scale", "context_sensitivity", "preference"):
            low, high = getattr(self, name)
            if not isfinite(low) or not isfinite(high) or low > high:
                raise ValueError(f"Invalid nuisance distribution: {name}")
        if self.noise_scale[0] < 0:
            raise ValueError("noise_scale must be nonnegative")
        for value in (*self.food_effect_gi, *self.food_effect_mh,
                      self.coupling.gi_to_mh_direct, self.coupling.gi_to_mh_mediated,
                      self.coupling.mh_to_gi_direct, self.coupling.mh_to_gi_mediated):
            if not isfinite(value):
                raise ValueError("Structural coefficients must be finite")
