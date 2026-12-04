"""Pinned DoFlow components and the nutrition/FODMAP v5 task adapter.

The published RNN/CNF definitions are loaded from the pinned upstream source
after checksum verification. The benchmark-specific training and prediction
adapter is maintained here so it is part of the tracked DIGEST package.
"""
from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchdiffeq import odeint

UPSTREAM_COMMIT = "7685f304b6581d09c321dc5444feeb06e6259163"
UPSTREAM_SHA256 = "eecf3ae683f266af99098f50672b8d3fcf75e89edd67926e87d0c53dddb95bdb"
UPSTREAM_URL = ("https://raw.githubusercontent.com/StatFusion/DoFlow_Causal_Time_Series/"
                f"{UPSTREAM_COMMIT}/main_simulation.py")
BASELINE_WIDTH = 20
DOFLOW_SAMPLES = 64
DOFLOW_ODE_GRID = 20


def _official_classes(cache_dir: Path):
    source_path = cache_dir / "main_simulation.py"
    if not source_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = urlopen(UPSTREAM_URL, timeout=60).read()
        if hashlib.sha256(payload).hexdigest() != UPSTREAM_SHA256:
            raise ValueError("Pinned DoFlow upstream source checksum mismatch")
        source_path.write_bytes(payload)
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("Pinned DoFlow upstream source checksum mismatch")
    tree = ast.parse(source_path.read_text())
    selected = [node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name in ("RNN", "CNF")]
    if len(selected) != 2:
        raise ValueError("Expected the pinned upstream RNN and CNF definitions")
    namespace = {"torch": torch, "nn": nn, "F": F, "math": math,
                 "Optional": Optional, "Tuple": Tuple, "odeint": odeint}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["RNN"], namespace["CNF"]


def _transition_actions(actions, patient_ids):
    ids = np.asarray(patient_ids, dtype=int)
    return np.asarray(actions)[ids, 1:]


class DoFlow(nn.Module):
    """DoFlow RNN/CNF adapter used by the v5 food comparison."""

    def __init__(self, catalog, settings, cache_dir=None):
        super().__init__()
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "digest" / "doflow"
        RNN, CNF = _official_classes(Path(cache_dir))
        self.settings = dict(settings)
        self.doses = np.asarray([food["normalized_doses"] for food in catalog["foods"]])
        self.evidence = np.asarray(catalog["evidence_features"])
        self.parents = {4: list(range(4)), 5: list(range(5))}
        hidden = int(settings["hidden"])
        self.rnns = nn.ModuleList([RNN(0, hidden_size=hidden, num_layers=3)
                                   for _ in range(6)])
        context_dim = 1 + len(catalog["evidence_features"][0]) + BASELINE_WIDTH
        self.flows = nn.ModuleList([
            CNF(1, hidden + 10 + len(self.parents[index]) * (hidden + 1)
                + context_dim + 1 + len(self.evidence[0]), 64, 3)
            for index in (4, 5)
        ])

    def encode(self, raw, contexts):
        x = torch.as_tensor(raw, dtype=torch.float32, device="cuda").clone()
        x[..., 4:] = torch.logit(x[..., 4:].clamp(1e-6, 1 - 1e-6))
        context = torch.as_tensor(contexts, dtype=torch.float32, device="cuda")
        return (x - self.loc) / self.scale, (context - self.cloc) / self.cscale

    def history(self, x):
        hidden = [rnn(x[..., index:index + 1])[0]
                  for index, rnn in enumerate(self.rnns)]
        padded = F.pad(x, (0, 0, 9, 0))
        lag = torch.stack([padded[:, i:i + x.shape[1]] for i in range(10)], -1)
        return hidden, lag

    def condition(self, index, x, context, hidden, lag, parents, evidence):
        return torch.cat([hidden[index], lag[..., index, :], parents]
                         + [hidden[parent] for parent in self.parents[index]]
                         + [context, x[..., 9 - index:10 - index], evidence], -1)

    def fit(self, raw, contexts, actions, indices, seed):
        torch.manual_seed(seed)
        train = raw[indices].copy()
        train[..., 4:] = np.log(np.clip(train[..., 4:], 1e-6, 1 - 1e-6)
                                / np.clip(1 - train[..., 4:], 1e-6, 1 - 1e-6))
        self.register_buffer("loc", torch.tensor(train.mean((0, 1)), dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(np.maximum(train.std((0, 1)), .01), dtype=torch.float32))
        self.register_buffer("cloc", torch.tensor(contexts[indices].mean((0, 1)), dtype=torch.float32))
        self.register_buffer("cscale", torch.tensor(np.maximum(contexts[indices].std((0, 1)), .01), dtype=torch.float32))
        self.cuda()
        optimizer = torch.optim.Adam(self.parameters(), lr=.001)
        rng = np.random.default_rng(seed)
        evidence = torch.tensor(self.evidence, dtype=torch.float32, device="cuda")
        for _ in range(int(self.settings["epochs"])):
            self.train()
            for batch in np.array_split(rng.permutation(indices), 4):
                x, context = self.encode(raw[batch], contexts[batch])
                hidden, lag = self.history(x[:, :-1])
                loss = 0
                logged_evidence = evidence[torch.as_tensor(
                    _transition_actions(actions, batch), device="cuda")]
                for head, index in enumerate((4, 5)):
                    cond = self.condition(index, x[:, :-1], context[:, :-1], hidden,
                                          lag, x[:, 1:, self.parents[index]], logged_evidence)
                    target = x[:, 1:, index:index + 1]
                    time = torch.rand_like(target)
                    noise = torch.randn_like(target)
                    bridge = (1 - time) * target + time * noise
                    velocity = self.flows[head](time.reshape(-1, 1),
                        torch.cat([bridge, cond], -1).reshape(-1, 1 + cond.shape[-1]))
                    loss = loss + F.mse_loss(velocity, (noise - target).reshape(-1, 1))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.parameters(), 1.)
                optimizer.step()
        return self

    @torch.no_grad()
    def predict(self, raw, contexts, actions, indices):
        self.eval()
        result = []
        count, foods, batch = DOFLOW_SAMPLES, len(self.doses), len(indices)
        uniform = torch.quasirandom.SobolEngine(2, scramble=True, seed=1907).draw(count // 2)
        noise = torch.erfinv(uniform.clamp(1e-6, 1 - 1e-6) * 2 - 1) * np.sqrt(2)
        noise = torch.cat([noise, -noise], 0).cuda()
        expand = lambda value: value[:, None, None].expand(batch, foods, count, *value.shape[1:]).reshape(batch * foods * count, *value.shape[1:])
        dose = (torch.tensor(self.doses, dtype=torch.float32, device="cuda") - self.loc[:4]) / self.scale[:4]
        dose = dose[None, :, None].expand(batch, foods, count, 4).reshape(-1, 4)
        evidence_dim = self.evidence.shape[-1]
        evidence = torch.tensor(self.evidence, dtype=torch.float32, device="cuda")[None, :, None].expand(batch, foods, count, evidence_dim).reshape(-1, evidence_dim)
        for index in range(1, raw.shape[1]):
            x, context = self.encode(raw[indices, :index], contexts[indices, :index])
            hidden, lag = self.history(x)
            hidden = [expand(value[:, -1]) for value in hidden]
            lag, x, context = expand(lag[:, -1]), expand(x[:, -1]), expand(context[:, -1])
            outputs = []
            for head, response_index in enumerate((4, 5)):
                parents = dose if response_index == 4 else torch.cat([dose, outputs[0]], -1)
                cond = self.condition(response_index, x, context, hidden, lag, parents, evidence)
                initial = noise[:, head:head + 1][None, None].expand(batch, foods, count, 1).reshape(-1, 1)
                sample, _ = self.flows[head].sample(cond, num_steps=DOFLOW_ODE_GRID,
                                                    method="rk4", z0=initial)
                outputs.append(sample)
            values = torch.cat(outputs, -1).reshape(batch, foods, count, 2)
            result.append(torch.sigmoid(values * self.scale[4:] + self.loc[4:]).mean(2).cpu().numpy())
        return np.stack(result, 1)

    def save(self, path):
        path = Path(path)
        path.mkdir(exist_ok=True, parents=True)
        torch.save({"settings": self.settings, "state_dict": self.state_dict()}, path / "model.pt")
