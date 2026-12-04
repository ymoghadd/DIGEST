"""Optional causal, continuous-time longitudinal state encoder.

The encoder is deliberately separate from the graph-informed population model:
it produces a learned state vector (and optional logit residual head) that can
be concatenated by callers without changing engineered temporal features.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:  # torch is an optional dependency (``pip install digest[llm]``).
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only without the extra
    torch = None
    nn = None


@dataclass(frozen=True)
class LongitudinalTransformerConfig:
    enabled: bool = False
    hidden_dim: int = 32
    layers: int = 1
    attention_heads: int = 4
    dropout: float = 0.1
    time_scales: tuple[float, ...] = (0.25, 1.0, 7.0, 30.0, 90.0, 365.0)

    def __post_init__(self):
        if self.hidden_dim < 4 or self.layers < 1 or self.attention_heads < 1:
            raise ValueError("Transformer dimensions must be positive")
        if self.hidden_dim % self.attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        if not self.time_scales or any(float(x) <= 0 for x in self.time_scales):
            raise ValueError("time_scales must contain positive values")


def continuous_time_encoding(elapsed: "torch.Tensor", scales: Sequence[float]) -> "torch.Tensor":
    """Sin/cos encoding of elapsed real time (batch, sequence), in days."""
    if torch is None:
        raise ImportError("The longitudinal Transformer requires torch")
    scales = torch.as_tensor(tuple(scales), dtype=elapsed.dtype, device=elapsed.device)
    phase = elapsed.unsqueeze(-1) / scales
    return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)


if nn is not None:
    class CausalLongitudinalTransformer(nn.Module):
        """Small Transformer whose last state summarizes an observed prefix."""

        def __init__(self, observation_dim: int, output_dim: int | None = None,
                     config: LongitudinalTransformerConfig | None = None):
            super().__init__()
            self.config = config or LongitudinalTransformerConfig(enabled=True)
            self.observation_dim = int(observation_dim)
            self.time_dim = 2 * len(self.config.time_scales)
            self.projection = nn.Linear(self.observation_dim + 1, self.config.hidden_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=self.config.hidden_dim, nhead=self.config.attention_heads,
                dim_feedforward=4 * self.config.hidden_dim,
                dropout=self.config.dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=self.config.layers)
            self.time_projection = nn.Linear(self.time_dim, self.config.hidden_dim)
            self.output = nn.Linear(self.config.hidden_dim, output_dim or self.config.hidden_dim)
            self.logit_projection = (nn.Linear(self.config.hidden_dim, output_dim)
                                if output_dim is not None else None)
            if self.logit_projection is not None:
                nn.init.zeros_(self.logit_projection.weight)
                nn.init.zeros_(self.logit_projection.bias)

        def forward(self, observations: "torch.Tensor", elapsed: "torch.Tensor") -> "torch.Tensor":
            # observations: (batch, time, features), elapsed: (batch, time).
            gaps = torch.log1p(torch.clamp(elapsed[..., 1:] - elapsed[..., :-1], min=0.0))
            gaps = torch.cat((torch.zeros_like(elapsed[..., :1]), gaps), dim=-1)
            x = self.projection(torch.cat((observations, gaps.unsqueeze(-1)), dim=-1))
            x = x + self.time_projection(continuous_time_encoding(elapsed, self.config.time_scales))
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            encoded = self.encoder(x, mask=mask)
            return self.output(encoded[:, -1])
        def causal_states(self, observations, elapsed):
            """Return every prefix state; position t only attends to <=t."""
            gaps = torch.cat((torch.zeros_like(elapsed[..., :1]),
                              torch.clamp(elapsed[..., 1:] - elapsed[..., :-1], min=0.0)), dim=-1)
            x = self.projection(torch.cat((observations, torch.log1p(gaps).unsqueeze(-1)), dim=-1))
            x = x + self.time_projection(continuous_time_encoding(elapsed, self.config.time_scales))
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
            return self.encoder(x, mask=mask)
        def delta(self, observations, elapsed):
            if self.logit_projection is None:
                raise ValueError("An output_dim is required for logit deltas")
            return self.logit_projection(self.forward(observations, elapsed))

else:
    CausalLongitudinalTransformer = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("Enable the optional Transformer with a torch installation")


def build_observation_vector(observation, previous_observation=None, knowledge_graph=None, context_names=()):
    """Construct symptoms, graph exposures, context, and real-time gap features."""
    values = []
    for domain in ("gi", "mh"):
        values.extend(float(v) for _, v in sorted(getattr(observation.symptoms, domain).items()))
    values.extend(float(v) for _, v in sorted(observation.food.compounds.items()))
    if knowledge_graph is not None:
        families = knowledge_graph.family_exposures(observation.food)
        pathways = knowledge_graph.pathway_activations_from_families(families)
        values.extend(float(v) for _, v in sorted(families.items()))
        values.extend(float(v) for _, v in sorted(pathways.items()))
    context = observation.context.values if observation.context is not None else {}
    values.extend(float(context.get(name, 0.0)) for name in context_names)
    previous_time = previous_observation.time_index if previous_observation is not None else observation.time_index
    gap = max(float(observation.time_index - previous_time), 0.0)
    return np.asarray(values, dtype=np.float32), gap
