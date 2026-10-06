"""Predeclared GBDT improvement: patient-disjoint pooled factual training.

Selection uses observed validation MSE only. The test oracle is read after the
selection and all test recommendations have been saved.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from run_six_week_models import (DATA, HERE, SEEDS, StrategyGBDT, candidate_predictions,
                                 fit, metrics, recommend_scores, GI_WEIGHT, MH_WEIGHT)

OUT = HERE / "gbdt_pooled_improvement"
WEEKS = torch.arange(1, 7, dtype=torch.float32) / 6


def load_seed(seed):
    folder = DATA / f"seed_{seed}"
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz", allow_pickle=False) as obs:
        ids = obs["patient_ids"].copy()
        baseline = np.column_stack((obs["baseline_gi"], obs["baseline_hads_d"] / 21))
        arms = obs["assigned_arm"].copy()
        outcomes = obs["outcomes"].copy()
    return {"manifest": manifest, "ids": ids,
            "baseline": torch.tensor(baseline, dtype=torch.float32),
            "arms": torch.tensor(arms, dtype=torch.long),
            "outcomes": torch.tensor(outcomes, dtype=torch.float32)}


def mse(model, data, indices):
    model.eval()
    with torch.no_grad():
        pred = model(data["baseline"][indices], data["arms"][indices], WEEKS)
    return float(F.mse_loss(pred, data["outcomes"][indices]).item())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {seed: load_seed(seed) for seed in SEEDS}
    ids_by_seed = [set(data[seed]["ids"].tolist()) for seed in SEEDS]
    assert all(not (ids_by_seed[i] & ids_by_seed[j])
               for i in range(3) for j in range(i + 1, 3))
    baselines = torch.cat([data[seed]["baseline"] for seed in SEEDS])
    arms = torch.cat([data[seed]["arms"] for seed in SEEDS])
    outcomes = torch.cat([data[seed]["outcomes"] for seed in SEEDS])
    train = np.concatenate([np.array(data[seed]["manifest"]["splits"]["train"]) + 100 * i
                            for i, seed in enumerate(SEEDS)])
    validation = np.concatenate([np.array(data[seed]["manifest"]["splits"]["validation"]) + 100 * i
                                 for i, seed in enumerate(SEEDS)])
    assert len(train) == 210 and len(validation) == 45
    torch.manual_seed(99171)
    pooled, training = fit(StrategyGBDT(), baselines, arms, outcomes,
                           train, validation, seed=99171)
    per_seed_models = {}
    for seed in SEEDS:
        checkpoint = torch.load(HERE / f"six_week_models/seed_{seed}_frozen_models.pt",
                                map_location="cpu", weights_only=False)
        model = StrategyGBDT()
        model.load_state_dict(checkpoint["gbdt"])
        per_seed_models[seed] = model
    old_val = np.mean([mse(per_seed_models[seed], data[seed],
                           np.array(data[seed]["manifest"]["splits"]["validation"]))
                       for seed in SEEDS])
    pooled_val = float(training["validation_open_loop_mse"])
    selected = "pooled" if pooled_val + 1e-7 < old_val else "per_seed"
    frozen = {"selection": selected, "criterion": "observed validation factual MSE",
              "pooled_validation_mse": pooled_val,
              "per_seed_validation_mse": float(old_val),
              "pooled_training": training,
              "patient_ids_disjoint_across_seeds": True,
              "pooled_train_patients": 210, "pooled_validation_patients": 45,
              "test_oracle_opened_at_selection": False}
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    torch.save(pooled.state_dict(), OUT / "pooled_gbdt.pt")
    # Score and freeze the chosen strategy for each held-out patient.
    records = []
    for seed in SEEDS:
        current = data[seed]
        test = np.array(current["manifest"]["splits"]["test"])
        model = pooled if selected == "pooled" else per_seed_models[seed]
        pred = candidate_predictions(model, current["baseline"][test])
        scores = (GI_WEIGHT * pred[..., 0] + MH_WEIGHT * pred[..., 1]).mean(axis=2)
        choices = recommend_scores(scores, np.ones(scores.shape, bool), current["manifest"]["arms"])
        np.savez_compressed(OUT / f"seed_{seed}_frozen_choices.npz",
                            patient_ids=current["ids"][test], scores=scores, choices=choices)
        records.append((seed, test, pred, choices))
    # Test oracles and factual test outcomes are used for reporting only.
    candidate_choices, reference_choices = [], []
    cumulative = []
    candidate_mse, reference_mse = [], []
    for seed, test, pred, choice in records:
        current = data[seed]
        with np.load(DATA / f"seed_{seed}/test_oracle.npz", allow_pickle=False) as oracle:
            np.testing.assert_array_equal(current["ids"][test], oracle["patient_ids"])
            cumulative.append(oracle["cumulative_utility"].copy())
        with np.load(HERE / f"six_week_models/seed_{seed}_recommendations.npz",
                     allow_pickle=False) as previous:
            reference_choices.extend(previous["gbdt"].tolist())
        candidate_choices.extend(choice.tolist())
        factual = pred[np.arange(len(test)), current["arms"][test].numpy()]
        candidate_mse.extend(np.mean((factual - current["outcomes"][test].numpy()) ** 2,
                                     axis=(1, 2)).tolist())
        reference_mse.extend([None] * len(test))
    truth = np.concatenate(cumulative)
    candidate = metrics(np.array(candidate_choices), truth)
    reference = metrics(np.array(reference_choices), truth)
    output = {"status": "validation-selected GBDT factual-pooling experiment",
              "selection": frozen, "test": {"selected": candidate,
                                           "reference": reference,
                                           "factual_mse_selected": float(np.mean(candidate_mse))},
              "same_shared_recommender": True,
              "benchmark_utility_or_effects_changed": False,
              "comparison_note": "GBDT-only extra pooled training is exploratory and does not equalize model-training budgets with DoFlow or FoodKG."}
    (OUT / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.bar(("Per-seed GBDT", "Pooled GBDT"), (old_val, pooled_val),
           color=("#8b9ab0", "#3273b9"))
    ax.set_ylabel("Observed validation MSE")
    ax.set_title("GBDT model choice uses factual validation outcomes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "validation_mse.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
