"""A one-step G-Transformer-style g-computation model for food decisions.

This is an adaptation for the serving-scaled v4 benchmark, not a reproduction
of the original G-Transformer implementation. A causal Transformer encoder
represents the factual history; a food-action decoder predicts a distribution
over next-step GI/MH outcomes for each candidate food.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


GH_NODES, GH_WEIGHTS = np.polynomial.hermite.hermgauss(12)
GH_WEIGHTS = GH_WEIGHTS / np.sqrt(np.pi)
ROLLOUT_EXTRA_STEPS = 5


def _expected_probability(location, log_scale):
    """Logistic-normal mean by Gauss-Hermite quadrature."""
    scale = torch.exp(log_scale.clamp(-4.0, 1.0))
    nodes = torch.as_tensor(GH_NODES, device=location.device, dtype=location.dtype)
    weights = torch.as_tensor(GH_WEIGHTS, device=location.device, dtype=location.dtype)
    draws = location.unsqueeze(-1) + np.sqrt(2.0) * scale.unsqueeze(-1) * nodes
    return (torch.sigmoid(draws) * weights).sum(dim=-1)


class GTransformerOneStep(nn.Module):
    """Causal history encoder with a candidate-food conditional outcome head."""

    def __init__(self, input_dim, n_foods=12, hidden_dim=32, layers=1,
                 heads=4, dropout=0.1, max_steps=30, action_dim=None,
                 food_features=None, use_action_identity=False):
        super().__init__()
        self.n_foods = int(n_foods)
        self.hidden_dim = int(hidden_dim)
        action_dim = hidden_dim if action_dim is None else int(action_dim)
        self.input = nn.Linear(input_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, max_steps, hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=heads, dim_feedforward=2 * hidden_dim,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True,
            ),
            num_layers=layers,
            enable_nested_tensor=False,
        )
        self.use_action_identity = bool(use_action_identity)
        self.incoming_action = (nn.Embedding(n_foods + 1, action_dim)
                                if self.use_action_identity else None)
        self.candidate_action = (nn.Embedding(n_foods, action_dim)
                                 if self.use_action_identity else None)
        food_features = (np.zeros((n_foods, 0), dtype=np.float32)
                         if food_features is None else np.asarray(food_features, dtype=np.float32))
        if food_features.shape[0] != n_foods:
            raise ValueError("food_features must have one row per action")
        self.register_buffer("food_features", torch.as_tensor(food_features))
        self.food_feature_projection = (nn.Linear(food_features.shape[1], action_dim, bias=False)
                                        if food_features.shape[1] else None)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 4),
        )

    def encode(self, state_features, incoming_actions):
        length = state_features.shape[1]
        z = self.input(state_features) + self.position[:, :length]
        if self.incoming_action is not None:
            z = z + self.incoming_action(incoming_actions)
        if self.food_feature_projection is not None:
            safe = incoming_actions.clamp(max=self.n_foods - 1)
            observed = self.food_features[safe]
            observed = observed * (incoming_actions < self.n_foods).unsqueeze(-1)
            z = z + self.food_feature_projection(observed)
        causal_mask = torch.triu(
            torch.ones(length, length, device=z.device, dtype=torch.bool), diagonal=1
        )
        return self.encoder(z, mask=causal_mask)

    def distribution(self, encoded):
        batch, steps, _ = encoded.shape
        food_ids = torch.arange(self.n_foods, device=encoded.device)
        food = (self.candidate_action(food_ids) if self.candidate_action is not None
                else torch.zeros((self.n_foods, self.hidden_dim), device=encoded.device,
                                 dtype=encoded.dtype))
        if self.food_feature_projection is not None:
            food = food + self.food_feature_projection(self.food_features)
        repeated = encoded.unsqueeze(2).expand(batch, steps, self.n_foods, self.hidden_dim)
        food = food.view(1, 1, self.n_foods, -1).expand(batch, steps, -1, -1)
        out = self.head(torch.cat([repeated, food], dim=-1))
        location = out[..., :2]
        log_scale = out[..., 2:].clamp(-4.0, 1.0)
        return location, log_scale

    def expected_outcomes(self, encoded):
        location, log_scale = self.distribution(encoded)
        return _expected_probability(location, log_scale)


def prepare_inputs(raw, contexts, actions, patient_ids, input_mean=None,
                   input_scale=None, n_foods=None):
    """Build causal observation tokens; action[t] caused observation y[t]."""
    ids = np.asarray(patient_ids, dtype=int)
    symptoms = np.clip(raw[ids, :, -2:], 1e-5, 1 - 1e-5)
    state_logits = np.log(symptoms) - np.log1p(-symptoms)
    features = np.concatenate([state_logits, contexts[ids]], axis=-1).astype(np.float32)
    if input_mean is None:
        input_mean = features.mean(axis=(0, 1), keepdims=True)
    if input_scale is None:
        input_scale = np.maximum(features.std(axis=(0, 1), keepdims=True), 0.05)
    features = (features - input_mean) / input_scale
    incoming = actions[ids].astype(np.int64).copy()
    # At t=0 there is no previous treatment; food ID n_foods is the sentinel.
    if n_foods is None:
        n_foods = int(np.max(actions)) + 1
    incoming[:, 0] = int(n_foods)
    target = np.clip(raw[ids, 1:, -2:], 1e-5, 1 - 1e-5)
    target_logits = np.log(target) - np.log1p(-target)
    candidate_actions = actions[ids, 1:].astype(np.int64)
    return (features.astype(np.float32), incoming.astype(np.int64),
            target_logits.astype(np.float32), candidate_actions,
            input_mean.astype(np.float32), input_scale.astype(np.float32))


def _factual_probability_loss(model, features, incoming, actions, targets, device):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(features, device=device)
        a = torch.as_tensor(incoming, device=device)
        encoded = model.encode(x, a)[:, :-1]
        predictions = model.expected_outcomes(encoded)
        factual = predictions.gather(
            2, torch.as_tensor(actions, device=device)[:, :, None, None]
            .expand(-1, -1, 1, 2)
        ).squeeze(2)
        actual = torch.sigmoid(torch.as_tensor(targets, device=device))
        return float(torch.mean((factual - actual) ** 2).item())


def fit_predict(raw, contexts, actions, train_ids, validation_ids, test_ids,
                grid, seed, max_epochs=100, patience=12, batch_size=32,
                learning_rate=1e-3, weight_decay=1e-4, device=None,
                n_foods=None, food_features=None, use_action_identity=False):
    """Train, select by factual validation probability MSE, and predict test.

    Returns predictions and training metadata without reading oracle outcomes.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_foods = int(np.max(actions)) + 1 if n_foods is None else int(n_foods)
    food_features = (np.zeros((n_foods, 0), dtype=np.float32) if food_features is None
                     else np.asarray(food_features, dtype=np.float32))
    train_pack = prepare_inputs(raw, contexts, actions, train_ids, n_foods=n_foods)
    mean, scale = train_pack[4], train_pack[5]
    val_pack = prepare_inputs(raw, contexts, actions, validation_ids, mean, scale, n_foods)
    test_pack = prepare_inputs(raw, contexts, actions, test_ids, mean, scale, n_foods)
    best_global = None
    all_traces = []

    for grid_index, setting in enumerate(grid):
        model_seed = int(seed + 131 * (grid_index + 1))
        torch.manual_seed(model_seed)
        np.random.seed(model_seed)
        model = GTransformerOneStep(
            input_dim=train_pack[0].shape[-1], n_foods=n_foods,
            hidden_dim=setting["hidden_dim"], layers=setting["layers"],
            heads=4, dropout=setting["dropout"], max_steps=raw.shape[1] + ROLLOUT_EXTRA_STEPS,
            food_features=food_features, use_action_identity=use_action_identity,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        tr_x = torch.as_tensor(train_pack[0], device=device)
        tr_a = torch.as_tensor(train_pack[1], device=device)
        tr_y = torch.as_tensor(train_pack[2], device=device)
        tr_action = torch.as_tensor(train_pack[3], device=device)
        best_val = float("inf")
        best_epoch = 0
        best_state = None
        stale = 0
        trace = []
        n_patients = len(train_ids)
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(n_patients, device=device)
            for start in range(0, n_patients, batch_size):
                ix = order[start:start + batch_size]
                encoded = model.encode(tr_x[ix], tr_a[ix])[:, :-1]
                location, log_scale = model.distribution(encoded)
                selected = tr_action[ix]
                gather_ix = selected[:, :, None, None].expand(-1, -1, 1, 2)
                loc = location.gather(2, gather_ix).squeeze(2)
                log_sd = log_scale.gather(2, gather_ix).squeeze(2)
                target = tr_y[ix]
                inv_var = torch.exp(-2 * log_sd)
                loss = (log_sd + 0.5 * (target - loc).square() * inv_var).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            val_loss = _factual_probability_loss(
                model, val_pack[0], val_pack[1], val_pack[3], val_pack[2], device
            )
            trace.append({"epoch": epoch, "validation_factual_probability_mse": val_loss})
            if val_loss < best_val - 1e-7:
                best_val, best_epoch = val_loss, epoch
                best_state = copy.deepcopy({
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                })
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        all_traces.append({
            "grid_index": grid_index, "setting": setting,
            "best_epoch": best_epoch, "validation_mse": best_val,
            "epochs_run": len(trace), "trace": trace,
        })
        if best_global is None or best_val < best_global["validation_mse"]:
            best_global = {
                "grid_index": grid_index, "setting": setting,
                "validation_mse": best_val, "best_epoch": best_epoch,
                "state": best_state,
            }
        del optimizer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    selected = GTransformerOneStep(
        input_dim=train_pack[0].shape[-1], n_foods=n_foods,
        hidden_dim=best_global["setting"]["hidden_dim"],
        layers=best_global["setting"]["layers"], heads=4,
        dropout=best_global["setting"]["dropout"], max_steps=raw.shape[1] + ROLLOUT_EXTRA_STEPS,
        food_features=food_features, use_action_identity=use_action_identity,
    ).to(device)
    selected.load_state_dict(best_global["state"])
    selected.eval()
    with torch.no_grad():
        x = torch.as_tensor(test_pack[0], device=device)
        a = torch.as_tensor(test_pack[1], device=device)
        encoded = selected.encode(x, a)[:, :-1]
        prediction = selected.expected_outcomes(encoded).cpu().numpy()
    count = sum(p.numel() for p in selected.parameters())
    return prediction, {
        "selected_grid_index": best_global["grid_index"],
        "selected_setting": best_global["setting"],
        "validation_factual_probability_mse": best_global["validation_mse"],
        "selected_epoch": best_global["best_epoch"],
        "grid_results": all_traces,
        "parameter_count": int(count),
        "input_mean": mean.reshape(-1).tolist(),
        "input_scale": scale.reshape(-1).tolist(),
        "state_dict": {k: v.detach().cpu() for k, v in selected.state_dict().items()},
    }
