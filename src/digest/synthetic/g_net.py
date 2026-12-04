"""G-Net-style recurrent transition model for the serving-scaled benchmark.

This is an adaptation, not a reproduction of Li et al. (2021): it uses an
LSTM history encoder and candidate-action outcome head, then shares the
benchmark's Monte Carlo g-computation rollout.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .g_transformer import (
    ROLLOUT_EXTRA_STEPS, _expected_probability, prepare_inputs,
)


class GNetOneStep(nn.Module):
    """Unidirectional LSTM encoder with candidate-food Gaussian outcome heads."""

    def __init__(self, input_dim, n_foods=12, hidden_dim=32, layers=1,
                 dropout=0.1, max_steps=35, food_features=None,
                 use_action_identity=False):
        super().__init__()
        self.n_foods = int(n_foods)
        self.hidden_dim = int(hidden_dim)
        self.input = nn.Linear(input_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, max_steps, hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        self.use_action_identity = bool(use_action_identity)
        self.incoming_action = (nn.Embedding(n_foods + 1, hidden_dim)
                                if self.use_action_identity else None)
        food_features = (np.zeros((n_foods, 0), dtype=np.float32)
                         if food_features is None else np.asarray(food_features, dtype=np.float32))
        if food_features.shape[0] != n_foods:
            raise ValueError("food_features must have one row per action")
        self.register_buffer("food_features", torch.as_tensor(food_features))
        self.food_feature_projection = (nn.Linear(food_features.shape[1], hidden_dim, bias=False)
                                        if food_features.shape[1] else None)
        self.encoder = nn.LSTM(
            input_size=hidden_dim, hidden_size=hidden_dim, num_layers=layers,
            dropout=dropout if layers > 1 else 0.0, batch_first=True,
        )
        self.candidate_action = (nn.Embedding(n_foods, hidden_dim)
                                 if self.use_action_identity else None)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.Tanh(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 4),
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
        return self.encoder(z)[0]

    def distribution(self, encoded):
        batch, steps, _ = encoded.shape
        food = (self.candidate_action(torch.arange(self.n_foods, device=encoded.device))
                if self.candidate_action is not None else
                torch.zeros((self.n_foods, self.hidden_dim), device=encoded.device,
                            dtype=encoded.dtype))
        if self.food_feature_projection is not None:
            food = food + self.food_feature_projection(self.food_features)
        rep = encoded.unsqueeze(2).expand(batch, steps, self.n_foods, self.hidden_dim)
        food = food.view(1, 1, self.n_foods, -1).expand(batch, steps, -1, -1)
        out = self.head(torch.cat([rep, food], dim=-1))
        return out[..., :2], out[..., 2:].clamp(-4.0, 1.0)

    def expected_outcomes(self, encoded):
        loc, log_scale = self.distribution(encoded)
        return _expected_probability(loc, log_scale)


def _validation_mse(model, pack, device):
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(pack[0], device=device)
        a = torch.as_tensor(pack[1], device=device)
        encoded = model.encode(x, a)[:, :-1]
        pred = model.expected_outcomes(encoded)
        action = torch.as_tensor(pack[3], device=device)
        factual = pred.gather(2, action[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
        target = torch.sigmoid(torch.as_tensor(pack[2], device=device))
        return float((factual-target).square().mean().item())


def fit_predict(raw, contexts, actions, train_ids, validation_ids, test_ids,
                grid, seed, max_epochs=100, patience=12, batch_size=32,
                learning_rate=1e-3, weight_decay=1e-4, device=None,
                n_foods=None, food_features=None, use_action_identity=False):
    """Fit by factual transition NLL; select setting/epoch by factual val MSE."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_foods = int(np.max(actions)) + 1 if n_foods is None else int(n_foods)
    food_features = (np.zeros((n_foods, 0), dtype=np.float32) if food_features is None
                     else np.asarray(food_features, dtype=np.float32))
    train = prepare_inputs(raw, contexts, actions, train_ids, n_foods=n_foods)
    mean, scale = train[4], train[5]
    val = prepare_inputs(raw, contexts, actions, validation_ids, mean, scale, n_foods)
    test = prepare_inputs(raw, contexts, actions, test_ids, mean, scale, n_foods)
    traces, best = [], None
    for gi, setting in enumerate(grid):
        torch.manual_seed(int(seed + 131*(gi+1)))
        np.random.seed(int(seed + 131*(gi+1)))
        model = GNetOneStep(train[0].shape[-1], n_foods=n_foods, hidden_dim=setting["hidden_dim"],
                            layers=setting["layers"], dropout=setting["dropout"],
                            max_steps=raw.shape[1]+ROLLOUT_EXTRA_STEPS,
                            food_features=food_features,
                            use_action_identity=use_action_identity).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        tx, ta, ty, tf = [torch.as_tensor(train[i], device=device) for i in range(4)]
        best_val, best_epoch, best_state, stale, trace = float("inf"), 0, None, 0, []
        for epoch in range(1, max_epochs+1):
            model.train()
            order = torch.randperm(len(train_ids), device=device)
            for start in range(0, len(train_ids), batch_size):
                ix = order[start:start+batch_size]
                enc = model.encode(tx[ix], ta[ix])[:, :-1]
                loc, ls = model.distribution(enc)
                gi = tf[ix][:, :, None, None].expand(-1, -1, 1, 2)
                loc, ls = loc.gather(2, gi).squeeze(2), ls.gather(2, gi).squeeze(2)
                loss = (ls + .5*(ty[ix]-loc).square()*torch.exp(-2*ls)).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            vmse = _validation_mse(model, val, device)
            trace.append({"epoch": epoch, "validation_factual_probability_mse": vmse})
            if vmse < best_val-1e-7:
                best_val, best_epoch = vmse, epoch
                best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience: break
        traces.append({"setting": setting, "best_epoch": best_epoch,
                       "validation_mse": best_val, "epochs_run": len(trace), "trace": trace})
        if best is None or best_val < best["validation_mse"]:
            best = {"setting": setting, "best_epoch": best_epoch,
                    "validation_mse": best_val, "state": best_state}
        del opt, model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    model = GNetOneStep(train[0].shape[-1], n_foods=n_foods, hidden_dim=best["setting"]["hidden_dim"],
                        layers=best["setting"]["layers"], dropout=best["setting"]["dropout"],
                        max_steps=raw.shape[1]+ROLLOUT_EXTRA_STEPS,
                        food_features=food_features,
                        use_action_identity=use_action_identity).to(device)
    model.load_state_dict(best["state"]); model.eval()
    with torch.no_grad():
        encoded = model.encode(torch.as_tensor(test[0],device=device),
                               torch.as_tensor(test[1],device=device))[:, :-1]
        pred = model.expected_outcomes(encoded).cpu().numpy()
    count = sum(p.numel() for p in model.parameters())
    return pred, {"selected_setting": best["setting"], "selected_epoch": best["best_epoch"],
                  "validation_factual_probability_mse": best["validation_mse"],
                  "grid_results": traces, "parameter_count": int(count),
                  "input_mean": mean.reshape(-1).tolist(),
                  "input_scale": scale.reshape(-1).tolist(),
                  "state_dict": {k:v.detach().cpu() for k,v in model.state_dict().items()}}
