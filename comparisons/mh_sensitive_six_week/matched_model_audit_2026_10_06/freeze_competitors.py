"""Snapshot the already-run six-week competitor adapters; no fitting or tuning."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "six_week_models"
OUT = HERE / "frozen_competitor_adapters"
SEEDS = (101, 202, 303)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for seed in SEEDS:
        source_model = SOURCE / f"seed_{seed}_frozen_models.pt"
        source_choices = SOURCE / f"seed_{seed}_recommendations.npz"
        checkpoint = torch.load(source_model, map_location="cpu", weights_only=False)
        with np.load(source_choices, allow_pickle=False) as original:
            ids = original["patient_ids"].copy()
            doflow_scores = original["doflow_scores"].copy()
            foodkg_scores = original["foodkg_scores"].copy()
            doflow_choices = original["doflow"].copy()
            foodkg_choices = original["foodkg"].copy()
        assert ids.shape == (15,)
        assert doflow_scores.shape == foodkg_scores.shape == (15, 3)
        doflow_path = OUT / f"seed_{seed}_doflow.pt"
        foodkg_path = OUT / f"seed_{seed}_foodkg_edges.npz"
        scores_path = OUT / f"seed_{seed}_scores.npz"
        torch.save(checkpoint["doflow"], doflow_path)
        np.savez_compressed(foodkg_path,
                            baseline_adjusted_arm_outcome_edges=checkpoint["foodkg_arm_outcome_edges"],
                            train_arm_counts=checkpoint["train_arm_counts"])
        np.savez_compressed(scores_path, patient_ids=ids, doflow_scores=doflow_scores,
                            foodkg_scores=foodkg_scores, doflow_choices=doflow_choices,
                            foodkg_choices=foodkg_choices)
        for path in (source_model, source_choices, doflow_path, foodkg_path, scores_path):
            hashes[str(path.relative_to(HERE))] = sha256(path)
    reference = HERE.parents[1] / "joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure/runs/fair_common_target_recommender_2026_10_05/summary.json"
    assert reference.exists()
    manifest = {
        "status": "frozen exploratory six-week task adapters; no subsequent DoFlow or FoodKG development authorized",
        "source_experiment": "six_week_models",
        "competitors": ["doflow", "foodkg"],
        "meaning": "DoFlow uses the released RNN/CNF classes in a new six-week adapter. FoodKG is a new static arm-outcome graph score, not the original nutrient graph.",
        "changes_made_before_freeze": [
            "DoFlow was adapted from 42 one-serving foods to three six-week strategies and two weekly outcomes.",
            "DoFlow checkpoint selection was changed to open-loop validation rollout.",
            "FoodKG original nutrient graph was replaced by a three-arm outcome graph for the new task.",
            "FoodKG arm-outcome scores were changed to baseline-adjusted factual changes."
        ],
        "gbdt_only_improvement_trials_changed_competitor_artifacts": False,
        "original_corrected_v2_reference_summary_sha256": sha256(reference),
        "sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "frozen_files": len(hashes)}, indent=2))


if __name__ == "__main__":
    main()
