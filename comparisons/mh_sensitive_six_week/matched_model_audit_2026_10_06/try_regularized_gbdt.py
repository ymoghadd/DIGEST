"""Small, predeclared factual-validation search for a leaner GBDT head."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from run_six_week_models import (DATA, HERE, SEEDS, StrategyGBDT,
                                 candidate_predictions, metrics, recommend_scores,
                                 GI_WEIGHT, MH_WEIGHT)
from try_pooled_gbdt import load_seed, mse

OUT = HERE / "gbdt_regularized_improvement"
CONFIGS = (("shared", 8, 4, .001), ("shared", 8, 4, .01),
           ("shared", 16, 8, .001), ("shared", 16, 8, .01),
           ("separate", 8, 4, 0.), ("separate", 8, 4, .001))
WEEKS = torch.arange(1, 7, dtype=torch.float32) / 6


class RegularizedGBDT(StrategyGBDT):
    def __init__(self, hidden, latent):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                   nn.Linear(hidden, latent), nn.Tanh())
        self.gi_background = nn.Linear(latent, 1)
        self.mh_background = nn.Linear(latent, 1)
        self.gi_direct = nn.Linear(latent, 2)
        self.mh_direct = nn.Linear(latent, 2)


class SeparateHeadGBDT(StrategyGBDT):
    """Separate candidate-response networks; only GI→MH coupling is shared."""
    def __init__(self, hidden, latent):
        super().__init__()
        self.gi_state = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                      nn.Linear(hidden, latent), nn.Tanh())
        self.mh_state = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(),
                                      nn.Linear(hidden, latent), nn.Tanh())
        self.gi_background = nn.Linear(latent, 1)
        self.mh_background = nn.Linear(latent, 1)
        self.gi_direct = nn.Linear(latent, 2)
        self.mh_direct = nn.Linear(latent, 2)
        del self.state

    def forward(self, baseline, arms, weeks):
        from run_six_week_models import one_hot
        b = baseline[:, None, :].expand(-1, len(weeks), -1)
        w = weeks[None, :, None].expand(len(baseline), -1, -1)
        inputs = torch.cat((b, w), dim=-1)
        gi_state, mh_state = self.gi_state(inputs), self.mh_state(inputs)
        arm = one_hot(arms)[:, None, 1:].expand(-1, len(weeks), -1)
        gi = torch.sigmoid(torch.logit(b[..., 0:1].clamp(.01, .99)) +
                           self.gi_background(gi_state) +
                           (self.gi_direct(gi_state) * arm).sum(-1, keepdim=True))
        mh = torch.sigmoid(torch.logit(b[..., 1:2].clamp(.01, .99)) +
                           self.mh_background(mh_state) +
                           (self.mh_direct(mh_state) * arm).sum(-1, keepdim=True) +
                           self.gi_to_mh * (gi - b[..., 0:1]))
        return torch.cat((gi, mh), dim=-1)


def train(seed, data, config):
    architecture, hidden, latent, decay = config
    torch.manual_seed(seed + 1000 * hidden + 10 * latent + round(decay * 1000))
    model = (SeparateHeadGBDT if architecture == "separate" else RegularizedGBDT)(hidden, latent)
    optimizer = torch.optim.Adam(model.parameters(), lr=.02, weight_decay=decay)
    train_idx = np.asarray(data["manifest"]["splits"]["train"])
    val_idx = np.asarray(data["manifest"]["splits"]["validation"])
    b, a, y = data["baseline"], data["arms"], data["outcomes"]
    best, best_state, best_epoch, patience = math.inf, None, 0, 0
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        loss = F.mse_loss(model(b[train_idx], a[train_idx], WEEKS), y[train_idx])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        score = mse(model, data, val_idx)
        if score < best - 1e-7:
            best, best_state, best_epoch, patience = score, copy.deepcopy(model.state_dict()), epoch + 1, 0
        else:
            patience += 1
        if patience >= 30:
            break
    model.load_state_dict(best_state)
    return model, {"validation_mse": best, "epoch": best_epoch}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {seed: load_seed(seed) for seed in SEEDS}
    candidates = {}
    for index, config in enumerate(CONFIGS):
        models, rows = {}, []
        for seed in SEEDS:
            model, row = train(seed, data[seed], config)
            models[seed] = model
            rows.append({"seed": seed, **row})
        candidates[index] = {"config": config, "models": models, "by_seed": rows,
                             "mean_validation_mse": float(np.mean([r["validation_mse"] for r in rows]))}
    reference_mse = []
    for seed in SEEDS:
        checkpoint = torch.load(HERE / f"six_week_models/seed_{seed}_frozen_models.pt",
                                map_location="cpu", weights_only=False)
        old = StrategyGBDT()
        old.load_state_dict(checkpoint["gbdt"])
        val_idx = np.asarray(data[seed]["manifest"]["splits"]["validation"])
        reference_mse.append(mse(old, data[seed], val_idx))
    baseline = float(np.mean(reference_mse))
    winner = min(candidates, key=lambda index: (candidates[index]["mean_validation_mse"], index))
    best = candidates[winner]
    promoted = best["mean_validation_mse"] + 1e-7 < baseline
    selection = {"selected": "regularized" if promoted else "reference",
                 "reference_validation_mse": baseline,
                 "candidate_validation_mse": best["mean_validation_mse"],
                 "selected_candidate_index": winner if promoted else None,
                 "settings": [{"architecture": value["config"][0],
                               "hidden": value["config"][1], "latent": value["config"][2],
                               "weight_decay": value["config"][3],
                               "mean_validation_mse": value["mean_validation_mse"],
                               "by_seed": value["by_seed"]}
                              for value in candidates.values()],
                 "selection_target": "observed factual validation MSE",
                 "oracle_opened_before_selection": False}
    (OUT / "frozen_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    if promoted:
        for seed in SEEDS:
            torch.save(best["models"][seed].state_dict(), OUT / f"seed_{seed}_gbdt.pt")
    # Candidate choices freeze before test oracle access.
    records = []
    for seed in SEEDS:
        current = data[seed]
        test = np.asarray(current["manifest"]["splits"]["test"])
        pred = candidate_predictions(best["models"][seed], current["baseline"][test])
        score = (GI_WEIGHT * pred[..., 0] + MH_WEIGHT * pred[..., 1]).mean(axis=2)
        choice = recommend_scores(score, np.ones(score.shape, bool), current["manifest"]["arms"])
        np.savez_compressed(OUT / f"seed_{seed}_candidate_choices.npz",
                            patient_ids=current["ids"][test], scores=score, choices=choice)
        records.append((seed, test, pred, choice))
    truths, candidate_choices, old_choices, errors = [], [], [], []
    for seed, test, pred, choice in records:
        current = data[seed]
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            np.testing.assert_array_equal(current["ids"][test], oracle["patient_ids"])
            truths.append(oracle["cumulative_utility"].copy())
        with np.load(HERE / f"six_week_models/seed_{seed}_recommendations.npz",
                     allow_pickle=False) as reference:
            old_choices.extend(reference["gbdt"].tolist())
        candidate_choices.extend(choice.tolist())
        factual = pred[np.arange(len(test)), current["arms"][test].numpy()]
        errors.extend(np.mean((factual - current["outcomes"][test].numpy()) ** 2,
                              axis=(1, 2)).tolist())
    truth = np.concatenate(truths)
    result = {"selection": selection,
              "test_candidate": {"recommendations": metrics(np.array(candidate_choices), truth),
                                 "factual_mse": float(np.mean(errors))},
              "test_reference": metrics(np.array(old_choices), truth),
              "promoted": promoted,
              "same_shared_recommender": True,
              "dataset_effects_or_utility_modified": False,
              "note": "Search uses factual validation only. Test is previously examined and exploratory."}
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
