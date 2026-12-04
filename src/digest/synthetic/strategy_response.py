"""Candidate-response architectures for the six-week GI/MH strategy benchmark.

The validated default is the factorized nonlinear architecture used by the
matched-model six-week DIGEST adapter. ``linear_factorized`` is a lower-capacity
ablation. This task-specific model is separate from the generic food-level
``JointSymptomRiskModel`` and consumes baseline GI/MH, an arm index, and week.
"""
from __future__ import annotations

try:  # torch is an optional dependency for the core DIGEST package.
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - exercised when optional torch is absent
    torch = None
    nn = None
    F = None


ARCHITECTURES = ("factorized_nonlinear", "linear_factorized")


if nn is not None:
    class StrategyResponseModel(nn.Module):
        """Predict weekly GI and MH outcomes under each categorical strategy.

        The default reproduces the six-week experiment's factorized response
        architecture: a shared nonlinear patient/week state, separate GI and
        MH background and arm-response heads, and an explicit GI-to-MH path.
        """

        def __init__(self, architecture: str = "factorized_nonlinear"):
            super().__init__()
            if architecture not in ARCHITECTURES:
                raise ValueError(f"architecture must be one of {ARCHITECTURES}; got {architecture!r}")
            self.architecture = architecture
            if architecture == "factorized_nonlinear":
                self.state = nn.Sequential(
                    nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 8), nn.Tanh()
                )
            else:
                self.state = nn.Linear(3, 8)
            self.gi_background = nn.Linear(8, 1)
            self.mh_background = nn.Linear(8, 1)
            self.gi_direct = nn.Linear(8, 2)
            self.mh_direct = nn.Linear(8, 2)
            self.gi_to_mh = nn.Parameter(torch.zeros(()))

        def forward(self, baseline, arms, weeks):
            if baseline.ndim != 2 or baseline.shape[1] != 2:
                raise ValueError("baseline must have shape (patients, 2) for GI and MH")
            if arms.ndim != 1 or len(arms) != len(baseline):
                raise ValueError("arms must have shape (patients,)")
            b = baseline[:, None, :].expand(-1, len(weeks), -1)
            w = weeks[None, :, None].expand(len(baseline), -1, -1)
            z = self.state(torch.cat((b, w), dim=-1))
            arm = F.one_hot(arms.long(), 3)[:, None, 1:].expand(-1, len(weeks), -1).to(b.dtype)
            gi_logit = torch.logit(b[..., 0:1].clamp(.01, .99))
            mh_logit = torch.logit(b[..., 1:2].clamp(.01, .99))
            gi = torch.sigmoid(gi_logit + self.gi_background(z) +
                               (self.gi_direct(z) * arm).sum(-1, keepdim=True))
            mh = torch.sigmoid(mh_logit + self.mh_background(z) +
                               (self.mh_direct(z) * arm).sum(-1, keepdim=True) +
                               self.gi_to_mh * (gi - b[..., 0:1]))
            return torch.cat((gi, mh), dim=-1)

else:
    class StrategyResponseModel:  # pragma: no cover - optional-dependency fallback
        def __init__(self, architecture: str = "factorized_nonlinear"):
            if architecture not in ARCHITECTURES:
                raise ValueError(f"architecture must be one of {ARCHITECTURES}; got {architecture!r}")
            raise ImportError("StrategyResponseModel requires torch; install the optional torch dependency")


def build_strategy_response_model(architecture: str = "factorized_nonlinear"):
    """Build a benchmark response model; choose architecture explicitly here.

    ``factorized_nonlinear`` is the experiment's current best DIGEST adapter
    architecture and remains the default. ``linear_factorized`` is available
    for controlled architecture ablations.
    """
    return StrategyResponseModel(architecture=architecture)
