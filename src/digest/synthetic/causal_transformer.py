"""Serving-scaled adaptation of the Causal Transformer (CT) architecture.

The model follows the upstream CT design: separate treatment/outcome/context
streams, causal self-attention and cross-attention, static covariates, a
balanced-representation bottleneck, a treatment discriminator, and an
action-conditioned outcome head. It adapts those components to this benchmark's
12-food categorical action and two continuous symptom outcomes; it is not the
upstream package's full data/training pipeline or a paper reproduction.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class RelativeAttention(nn.Module):
    def __init__(self, hidden, heads, max_relative=15, dropout=0.2):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden dimension must be divisible by attention heads")
        self.hidden, self.heads = hidden, heads
        self.width = hidden // heads
        self.qkv = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        self.out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.max_relative = max_relative
        self.relative_key = nn.Embedding(max_relative * 2 + 1, self.width)
        self.relative_value = nn.Embedding(max_relative * 2 + 1, self.width)

    def forward(self, query, key, value):
        b, qlen, _ = query.shape
        klen = key.shape[1]
        q, k, v = [layer(x).view(b, -1, self.heads, self.width).transpose(1, 2)
                   for layer, x in zip(self.qkv, (query, key, value))]
        qi = torch.arange(qlen, device=query.device)
        ki = torch.arange(klen, device=query.device)
        rel = (ki[None, :] - qi[:, None]).clamp(-self.max_relative, self.max_relative)
        rel_ix = rel + self.max_relative
        rk, rv = self.relative_key(rel_ix), self.relative_value(rel_ix)
        score = torch.matmul(q, k.transpose(-2, -1))
        score = score + torch.einsum("bhqd,qkd->bhqk", q, rk)
        score = score / math.sqrt(self.width)
        # CT uses one-direction attention on both self- and cross-stream paths.
        causal = ki[None, :] <= qi[:, None]
        score = score.masked_fill(~causal[None, None, :, :], -1e9)
        weights = self.dropout(torch.softmax(score, dim=-1))
        out = torch.matmul(weights, v) + torch.einsum("bhqk,qkd->bhqd", weights, rv)
        out = out.transpose(1, 2).contiguous().view(b, qlen, self.hidden)
        return self.norm(query + self.dropout(self.out(out)))


class CTMultiStreamBlock(nn.Module):
    """Causal treatment/outcome/context streams with CT-style cross-attention."""
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.self_t = RelativeAttention(hidden, heads, dropout=dropout)
        self.self_o = RelativeAttention(hidden, heads, dropout=dropout)
        self.self_c = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_to = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_tc = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_ot = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_oc = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_ct = RelativeAttention(hidden, heads, dropout=dropout)
        self.cross_co = RelativeAttention(hidden, heads, dropout=dropout)
        self.ff_t = self._ff(hidden, dropout)
        self.ff_o = self._ff(hidden, dropout)
        self.ff_c = self._ff(hidden, dropout)

    @staticmethod
    def _ff(hidden, dropout):
        return nn.Sequential(
            nn.Linear(hidden, hidden * 4), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden), nn.Dropout(dropout), nn.LayerNorm(hidden),
        )

    def forward(self, xt, xo, xc, static):
        t, o, c = self.self_t(xt, xt, xt), self.self_o(xo, xo, xo), self.self_c(xc, xc, xc)
        t = self.ff_t(self.cross_to(t, o, o) + self.cross_tc(t, c, c) + static)
        o = self.ff_o(self.cross_ot(o, t, t) + self.cross_oc(o, c, c) + static)
        c = self.ff_c(self.cross_ct(c, t, t) + self.cross_co(c, o, o) + static)
        return t, o, c


class CausalTransformer(nn.Module):
    def __init__(self, treatment_dim, context_dim, static_dim, outcome_dim=2,
                 hidden=16, bottleneck=4, fc_hidden=16, heads=1, layers=1,
                 dropout=0.2, n_foods=None):
        super().__init__()
        self.treat_in = nn.Linear(treatment_dim, hidden)
        self.outcome_in = nn.Linear(outcome_dim, hidden)
        self.context_in = nn.Linear(context_dim, hidden)
        self.static_in = nn.Linear(static_dim, hidden)
        self.blocks = nn.ModuleList([CTMultiStreamBlock(hidden, heads, dropout)
                                     for _ in range(layers)])
        self.output_dropout = nn.Dropout(dropout)
        self.br = nn.Sequential(nn.Linear(hidden, bottleneck), nn.ELU())
        # CT's balanced representation treatment-prediction branch.
        self.treatment_hidden = nn.Linear(bottleneck, fc_hidden)
        self.treatment_out = nn.Linear(fc_hidden, treatment_dim if n_foods is None else n_foods)
        # CT's factual/counterfactual outcome head, conditioned on current food.
        self.outcome_hidden = nn.Linear(bottleneck + treatment_dim, fc_hidden)
        self.outcome_out = nn.Linear(fc_hidden, outcome_dim)

    def encode(self, previous_treatments, previous_outcomes, contexts, static):
        xt = self.treat_in(previous_treatments)
        xo = self.outcome_in(previous_outcomes)
        xc = self.context_in(contexts)
        xs = self.static_in(static).unsqueeze(1).expand_as(xt)
        for block in self.blocks:
            xt, xo, xc = block(xt, xo, xc, xs)
        return self.br(self.output_dropout((xt + xo + xc) / 3.0))

    def treatment_logits(self, representation):
        return self.treatment_out(F.elu(self.treatment_hidden(representation)))

    def candidate_outcomes(self, representation, candidate_treatments):
        # representation B,T,R; candidates B,T,F,A
        repeated = representation.unsqueeze(2).expand(-1, -1, candidate_treatments.shape[2], -1)
        x = torch.cat([repeated, candidate_treatments], dim=-1)
        return self.outcome_out(F.elu(self.outcome_hidden(x)))


def _make_pack(raw, contexts, actions, ids, stats=None, n_foods=None,
               food_features=None):
    # CT covariates at decision t: treatment that generated the current state,
    # current observed symptoms, exogenous scalar context, static phenotype.
    n_foods = int(actions.max()) + 1 if n_foods is None else int(n_foods)
    n_steps = raw.shape[1] - 1
    food_features = (np.zeros((n_foods, 0), dtype=np.float32) if food_features is None
                     else np.asarray(food_features, dtype=np.float32))
    y = raw[:, :, -2:]
    static = contexts[:, 0, -20:]
    time_context = contexts[:, :n_steps, :1]
    prior_food = actions[:, :n_steps].copy()
    prior_food[:, 0] = n_foods  # sentinel category for initial state
    # Treatment streams use the same 16 numerical food descriptors as
    # Selected 2D. The initial-treatment sentinel is represented by zeros;
    # food identity is not supplied as an extra feature.
    safe_prior = np.minimum(prior_food, n_foods - 1)
    previous_treatments = food_features[safe_prior].copy()
    previous_treatments *= (prior_food < n_foods)[..., None]
    previous_outcomes = y[:, :n_steps].copy()
    current_food = actions[:, 1:n_steps + 1].astype(int)
    target = y[:, 1:n_steps + 1].copy()
    train_ids = np.asarray(ids, int)
    if stats is None:
        y_mean = target[train_ids].mean(axis=(0, 1), keepdims=True)
        y_scale = np.maximum(target[train_ids].std(axis=(0, 1), keepdims=True), 0.05)
        out_mean = previous_outcomes[train_ids].mean(axis=(0, 1), keepdims=True)
        out_scale = np.maximum(previous_outcomes[train_ids].std(axis=(0, 1), keepdims=True), 0.05)
        ctx_mean = time_context[train_ids].mean(axis=(0, 1), keepdims=True)
        ctx_scale = np.maximum(time_context[train_ids].std(axis=(0, 1), keepdims=True), 0.05)
        static_mean = static[train_ids].mean(axis=0, keepdims=True)
        static_scale = np.maximum(static[train_ids].std(axis=0, keepdims=True), 0.05)
        stats = (y_mean, y_scale, out_mean, out_scale, ctx_mean, ctx_scale,
                 static_mean, static_scale)
    y_mean, y_scale, out_mean, out_scale, ctx_mean, ctx_scale, static_mean, static_scale = stats
    previous_treatments = previous_treatments[train_ids]
    previous_outcomes = (previous_outcomes[train_ids] - out_mean) / out_scale
    time_context = (time_context[train_ids] - ctx_mean) / ctx_scale
    static = (static[train_ids] - static_mean) / static_scale
    target = (target[train_ids] - y_mean) / y_scale
    current_actions = current_food[train_ids].astype(np.int64)
    current_treatments = food_features[current_actions]
    pack = tuple(torch.as_tensor(x, dtype=torch.float32) for x in (
        previous_treatments, previous_outcomes, time_context, static,
        current_treatments, target, y_mean, y_scale)), stats
    pack_tensors, pack_stats = pack
    action_tensor = torch.as_tensor(current_actions, dtype=torch.long)
    return (*pack_tensors, action_tensor), pack_stats


def fit_predict(raw, contexts, actions, train_ids, validation_ids, test_ids,
                settings, seed, max_epochs=50, patience=8, batch_size=64,
                alpha_max=0.01, ema_decay=0.99, device=None, n_foods=None,
                food_features=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n_foods = int(actions.max()) + 1 if n_foods is None else int(n_foods)
    food_features = (np.zeros((n_foods, 0), dtype=np.float32) if food_features is None
                     else np.asarray(food_features, dtype=np.float32))
    train, stats = _make_pack(raw, contexts, actions, train_ids, n_foods=n_foods,
                              food_features=food_features)
    val, _ = _make_pack(raw, contexts, actions, validation_ids, stats, n_foods,
                        food_features)
    test, _ = _make_pack(raw, contexts, actions, test_ids, stats, n_foods,
                         food_features)
    foods = n_foods
    treatment_dim = train[0].shape[-1]
    candidates_np = np.asarray(food_features, dtype=np.float32)
    if candidates_np.shape[1] != treatment_dim:
        raise ValueError("Causal Transformer candidate descriptors must match treatment descriptors")
    candidates = torch.as_tensor(candidates_np, dtype=torch.float32, device=device).view(1, 1, foods, treatment_dim)
    global_best, traces = None, []

    for si, cfg in enumerate(settings):
        torch.manual_seed(int(seed + si * 1009)); np.random.seed(int(seed + si * 1009))
        model = CausalTransformer(
            treatment_dim=treatment_dim, context_dim=train[2].shape[-1], static_dim=train[3].shape[-1],
            hidden=cfg["hidden"], bottleneck=cfg["bottleneck"], fc_hidden=cfg["fc_hidden"],
            heads=cfg["heads"], layers=cfg["layers"], dropout=cfg["dropout"],
            n_foods=foods,
        ).to(device)
        head_names = ("treatment_hidden", "treatment_out")
        disc_params = [p for n, p in model.named_parameters() if n.startswith(head_names)]
        disc_ids = {id(p) for p in disc_params}
        main_params = [p for p in model.parameters() if id(p) not in disc_ids]
        opt_main = torch.optim.Adam(main_params, lr=cfg["lr"], weight_decay=0.0)
        opt_disc = torch.optim.Adam(disc_params, lr=cfg["lr"], weight_decay=0.0)
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

        def update_ema(selected_names=None):
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    if selected_names is None or name.startswith(selected_names):
                        ema[name].mul_(ema_decay).add_(value.detach(), alpha=1 - ema_decay)

        def load_ema():
            return copy.deepcopy(model.state_dict()), {k: v.clone() for k, v in ema.items()}

        def validation_loss():
            model.eval()
            with torch.no_grad():
                x = [v.to(device) for v in val]
                br = model.encode(*x[:4])
                pred_z = model.candidate_outcomes(br, candidates.expand(len(br), br.shape[1], -1, -1))
                action_idx = x[8]
                factual_z = pred_z.gather(2, action_idx[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
                pred = factual_z * x[7] + x[6]
                target = x[5] * x[7] + x[6]
                return float((pred - target).square().mean().item())

        best_loss, best_epoch, best_ema, stale = float("inf"), 0, None, 0
        epochs_trace = []
        n = len(train_ids)
        for epoch in range(1, max_epochs + 1):
            model.train()
            order = torch.randperm(n)
            alpha = alpha_max * (2 / (1 + math.exp(-10 * epoch / max_epochs)) - 1)
            for start in range(0, n, batch_size):
                ix = order[start:start + batch_size]
                batch = [v[ix].to(device) for v in train[:6]]
                br = model.encode(*batch[:4])
                pred_z = model.candidate_outcomes(br, candidates.expand(len(ix), br.shape[1], -1, -1))
                acts = train[8][ix].to(device)
                factual = pred_z.gather(2, acts[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
                mse = F.mse_loss(factual, batch[5])

                # Upstream CT's domain-confusion phase: balance the learned
                # representation while preserving the action-conditioned loss.
                for p in disc_params: p.requires_grad_(False)
                logits = model.treatment_logits(br)
                uniform_ce = -(torch.full_like(logits, 1 / foods) * F.log_softmax(logits, -1)).sum(-1).mean()
                opt_main.zero_grad(set_to_none=True)
                (mse + alpha * uniform_ce).backward()
                torch.nn.utils.clip_grad_norm_(main_params, 1.0)
                opt_main.step(); update_ema(tuple(nm for nm, p in model.named_parameters() if id(p) not in disc_ids))
                for p in disc_params: p.requires_grad_(True)

                br_detached = br.detach()
                logits = model.treatment_logits(br_detached)
                treatment_ce = F.cross_entropy(logits.reshape(-1, foods), acts.reshape(-1))
                opt_disc.zero_grad(set_to_none=True)
                treatment_ce.backward(); opt_disc.step()
                update_ema(head_names)

            # Evaluate the EMA parameter state, as in the tuned upstream CT config.
            live = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema)
            val_mse = validation_loss()
            model.load_state_dict(live)
            epochs_trace.append({"epoch": epoch, "validation_factual_mse": val_mse})
            if val_mse < best_loss - 1e-7:
                best_loss, best_epoch, stale = val_mse, epoch, 0
                best_ema = {k: v.clone() for k, v in ema.items()}
            else:
                stale += 1
                if stale >= patience: break
        traces.append({"setting": cfg, "best_epoch": best_epoch,
                       "validation_factual_mse": best_loss, "trace": epochs_trace})
        if global_best is None or best_loss < global_best["validation_mse"]:
            global_best = {"setting": cfg, "validation_mse": best_loss,
                           "best_epoch": best_epoch, "state": best_ema}
        del model, opt_main, opt_disc
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    cfg = global_best["setting"]
    model = CausalTransformer(treatment_dim, train[2].shape[-1], train[3].shape[-1],
        hidden=cfg["hidden"], bottleneck=cfg["bottleneck"], fc_hidden=cfg["fc_hidden"],
        heads=cfg["heads"], layers=cfg["layers"], dropout=cfg["dropout"],
        n_foods=foods).to(device)
    model.load_state_dict(global_best["state"]); model.eval()
    with torch.no_grad():
        x = [v.to(device) for v in test]
        br = model.encode(*x[:4])
        pred_z = model.candidate_outcomes(br, candidates.expand(len(br), br.shape[1], -1, -1))
        prediction = (pred_z * x[7][:, None, :, :] + x[6][:, None, :, :]).cpu().numpy()
    return prediction, {
        "selected_setting": cfg, "selected_epoch": global_best["best_epoch"],
        "validation_factual_mse": global_best["validation_mse"], "grid_results": traces,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "outcome_mean": stats[0].reshape(-1).tolist(), "outcome_scale": stats[1].reshape(-1).tolist(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model": model,
    }
