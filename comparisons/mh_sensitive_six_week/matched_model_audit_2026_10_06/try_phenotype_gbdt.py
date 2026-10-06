"""Test time-zero observed phenotype inputs for the nonlinear GBDT adapter."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_six_week_models import (DATA, HERE, ROOT, SEEDS, StrategyGBDT,
                                 candidate_predictions, fit, metrics, recommend_scores,
                                 GI_WEIGHT, MH_WEIGHT)
from try_pooled_gbdt import load_seed, mse

OUT = HERE / "gbdt_phenotype_improvement"
SOURCE = ROOT / "comparisons/New_Dataset_Files/corrected_v2"


class PhenotypeGBDT(StrategyGBDT):
    """Same direct/mediated heads; nonlinear state sees raw time-zero fields."""
    def __init__(self, input_features):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(input_features + 1, 16), nn.Tanh(),
                                   nn.Linear(16, 8), nn.Tanh())

    def forward(self, baseline, arms, weeks):
        from run_six_week_models import one_hot
        features = baseline[:, None, :].expand(-1, len(weeks), -1)
        state_baseline = features[..., :2]
        w = weeks[None, :, None].expand(len(baseline), -1, -1)
        z = self.state(torch.cat((features, w), dim=-1))
        arm = one_hot(arms)[:, None, 1:].expand(-1, len(weeks), -1)
        gi_logit = torch.logit(state_baseline[..., 0:1].clamp(.01, .99))
        mh_logit = torch.logit(state_baseline[..., 1:2].clamp(.01, .99))
        gi = torch.sigmoid(gi_logit + self.gi_background(z) +
                           (self.gi_direct(z) * arm).sum(-1, keepdim=True))
        mh = torch.sigmoid(mh_logit + self.mh_background(z) +
                           (self.mh_direct(z) * arm).sum(-1, keepdim=True) +
                           self.gi_to_mh * (gi - state_baseline[..., 0:1]))
        return torch.cat((gi, mh), dim=-1)


def add_time_zero_features(seed, data):
    source = SOURCE if seed == 101 else SOURCE / f"sensitivity/evidence_prior_{seed}"
    observed = json.loads((source / "observed.json").read_text())["primary"]
    by_id = {patient["patient_id"]: patient["observations"][0] for patient in observed}
    rows = [by_id[pid] for pid in data["ids"]]
    assert all(row["time_index"] == 0 for row in rows)
    gi_names = sorted(rows[0]["symptoms"]["gi"])
    mh_names = sorted(rows[0]["symptoms"]["mh"])
    context_names = sorted(rows[0]["context"]["values"])
    extras = np.array([([row["symptoms"]["gi"][name] for name in gi_names] +
                        [row["symptoms"]["mh"][name] for name in mh_names] +
                        [row["context"]["values"][name] for name in context_names])
                       for row in rows], dtype=float)
    assert np.isfinite(extras).all() and extras.shape == (100, 20)
    data["extras"] = extras
    return {"gi": gi_names, "mh": mh_names, "context": context_names}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {seed: load_seed(seed) for seed in SEEDS}
    names = [add_time_zero_features(seed, data[seed]) for seed in SEEDS]
    assert names[0] == names[1] == names[2]
    train = np.concatenate([np.asarray(data[seed]["manifest"]["splits"]["train"]) + i * 100
                            for i, seed in enumerate(SEEDS)])
    validation = np.concatenate([np.asarray(data[seed]["manifest"]["splits"]["validation"]) + i * 100
                                 for i, seed in enumerate(SEEDS)])
    original_baseline = torch.cat([data[seed]["baseline"] for seed in SEEDS])
    extras = np.concatenate([data[seed]["extras"] for seed in SEEDS])
    location = extras[train].mean(axis=0)
    scale = np.maximum(extras[train].std(axis=0), .01)
    normalized = torch.tensor((extras - location) / scale, dtype=torch.float32)
    features = torch.cat((original_baseline, normalized), dim=1)
    arms = torch.cat([data[seed]["arms"] for seed in SEEDS])
    outcomes = torch.cat([data[seed]["outcomes"] for seed in SEEDS])
    torch.manual_seed(77821)
    model, training = fit(PhenotypeGBDT(features.shape[1]), features, arms,
                          outcomes, train, validation, seed=77821)
    original_val = []
    for seed in SEEDS:
        checkpoint = torch.load(HERE / f"six_week_models/seed_{seed}_frozen_models.pt",
                                map_location="cpu", weights_only=False)
        old = StrategyGBDT()
        old.load_state_dict(checkpoint["gbdt"])
        idx = np.asarray(data[seed]["manifest"]["splits"]["validation"])
        original_val.append(mse(old, data[seed], idx))
    reference_mse = float(np.mean(original_val))
    chosen = "phenotype" if training["validation_open_loop_mse"] + 1e-7 < reference_mse else "reference"
    frozen = {"selection": chosen, "selection_criterion": "observed validation factual MSE",
              "phenotype_validation_mse": training["validation_open_loop_mse"],
              "reference_validation_mse": reference_mse,
              "raw_feature_names": names[0],
              "source_time_index": 0,
              "normalization_fit_split": "pooled train only",
              "additional_train_patient_count": 210,
              "test_oracle_opened_at_selection": False}
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    torch.save({"state": model.state_dict(), "location": location, "scale": scale,
                "feature_names": names[0]}, OUT / "phenotype_gbdt.pt")
    records = []
    for i, seed in enumerate(SEEDS):
        current = data[seed]
        idx = np.asarray(current["manifest"]["splits"]["test"])
        f = features[i * 100 + idx]
        pred = candidate_predictions(model, f)
        score = (GI_WEIGHT * pred[..., 0] + MH_WEIGHT * pred[..., 1]).mean(axis=2)
        choice = recommend_scores(score, np.ones(score.shape, bool), current["manifest"]["arms"])
        np.savez_compressed(OUT / f"seed_{seed}_phenotype_choices.npz",
                            patient_ids=current["ids"][idx], choices=choice, scores=score)
        records.append((seed, idx, pred, choice))
    truth, proposed_choices, reference_choices, factual_error = [], [], [], []
    for seed, idx, pred, choice in records:
        current = data[seed]
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            np.testing.assert_array_equal(current["ids"][idx], oracle["patient_ids"])
            truth.append(oracle["cumulative_utility"].copy())
        with np.load(HERE / f"six_week_models/seed_{seed}_recommendations.npz",
                     allow_pickle=False) as reference:
            reference_choices.extend(reference["gbdt"].tolist())
        proposed_choices.extend(choice.tolist())
        factual = pred[np.arange(len(idx)), current["arms"][idx].numpy()]
        factual_error.extend(np.mean((factual - current["outcomes"][idx].numpy()) ** 2,
                                     axis=(1, 2)).tolist())
    truth = np.concatenate(truth)
    output = {"status": "factual-validation-selected GBDT phenotype experiment",
              "selection": frozen,
              "test_candidate": {"recommendations": metrics(np.array(proposed_choices), truth),
                                 "factual_mse": float(np.mean(factual_error))},
              "test_reference": metrics(np.array(reference_choices), truth),
              "candidate_promoted": chosen == "phenotype",
              "same_recommender": True,
              "benchmark_effects_or_weights_changed": False,
              "limitation": "Uses baseline synthetic simulator fields from corrected_v2; GBDT-only extra data is exploratory, not a fair equal-training-budget comparison."}
    (OUT / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
