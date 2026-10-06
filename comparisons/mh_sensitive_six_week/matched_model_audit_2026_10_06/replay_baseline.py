"""Replay the frozen common recommender on the original corrected_v2 test data.

This deliberately does not score the six-week synthetic strategy dataset: its
actions and outcomes are different from the three frozen model interfaces.
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FAIR = ROOT / "comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/fair_shared_exposure"
sys.path[:0] = [str(FAIR), str(ROOT / "src"), str(ROOT / "scripts"),
                str(ROOT / "comparisons/biological_benchmark"), "/tmp/gbdt-doflow-deps"]
from common import module
from shared_recommender import recommend_scores, recommend_calibrated_scores

comparison = module("audit_comparison", FAIR / "run_foodkg_recommender.py")
DATA = FAIR.parent / "with_exposure_descriptors/dataset"
RUNS = FAIR / "runs"
REFERENCE = RUNS / "fair_common_target_recommender_2026_10_05"
GBDT = RUNS / "compact_gbdt_improvements_2026_10_05"
DOFLOW = RUNS / "decision_aligned_shared_policy"
FOODKG = RUNS / "native_exposure_foodkg_graph_recommender"
MODELS = ("gbdt", "doflow", "foodkg")
SEEDS = (101, 202, 303)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_predictions(path, hashes):
    hashes[str(path.relative_to(ROOT))] = digest(path)
    with np.load(path, allow_pickle=False) as arrays:
        return arrays["predictions"].copy()


def main():
    policy_path = REFERENCE / "all_recommenders_frozen.json"
    policy = json.loads(policy_path.read_text())
    catalog_path = DATA / "food_catalog.json"
    catalog = json.loads(catalog_path.read_text())
    ids = [food["food_id"] for food in catalog["foods"]]
    roles = np.array([food["decision_role"] for food in catalog["foods"]])
    kg_path = FOODKG / "foodkg_menu_scores.npz"
    with np.load(kg_path, allow_pickle=False) as arrays:
        kg_scores = arrays["risk_scores"].copy()
    hashes = {str(policy_path.relative_to(ROOT)): digest(policy_path),
              str(catalog_path.relative_to(ROOT)): digest(catalog_path),
              str(kg_path.relative_to(ROOT)): digest(kg_path)}
    rows = []
    all_truth = []
    all_mask = []
    all_choices = {model: [] for model in MODELS}
    all_baseline = {model: [] for model in MODELS}
    for seed in SEEDS:
        arrays, splits, manifest = comparison.evaluation.load_data(
            SimpleNamespace(dataset=DATA, allow_synthetic=True), seed, catalog)
        idx = splits["test"]
        mask = arrays["eligible"][idx]
        truth_path = DATA / f"seed_{seed}/test_oracle.npz"
        assert digest(truth_path) == manifest["sha256"]["test_oracle.npz"]
        hashes[str(truth_path.relative_to(ROOT))] = digest(truth_path)
        with np.load(truth_path, allow_pickle=False) as oracle:
            truth = oracle["means"].copy()
        gbdt_path = GBDT / f"results/patient_nonlinear/seed_{seed}/test_predictions.npz"
        doflow_path = DOFLOW / f"results/seed_{seed}/doflow/test_decisions.npz"
        predictions = {"gbdt": load_predictions(gbdt_path, hashes),
                       "doflow": load_predictions(doflow_path, hashes)}
        for model in MODELS:
            scores = np.broadcast_to(kg_scores, mask.shape) if model == "foodkg" else predictions[model].mean(-1)
            baseline = recommend_scores(scores, mask, ids)
            choice = np.empty(baseline.shape, dtype=int)
            decision_roles = roles[np.argmax(mask, axis=-1)]
            assert np.all((roles[None, None] == decision_roles[..., None]) | ~mask)
            if policy["family"] == "global":
                choice[:] = recommend_calibrated_scores(scores, mask, ids, **policy["global"])
            else:
                for role, settings in policy["by_role"].items():
                    role_choices = recommend_calibrated_scores(scores, mask, ids, **settings)
                    choice[decision_roles == role] = role_choices[decision_roles == role]
            saved_path = REFERENCE / f"results/seed_{seed}/{model}_recommendations.npz"
            with np.load(saved_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(choice, saved["choices"])
                np.testing.assert_array_equal(baseline, saved["baseline_choices"])
            hashes[str(saved_path.relative_to(ROOT))] = digest(saved_path)
            assert np.take_along_axis(mask, choice[..., None], -1).all()
            all_choices[model].append(choice)
            all_baseline[model].append(baseline)
            row = comparison.recommendation_metrics(choice, truth, mask, ids)
            rows.append({"seed": seed, "model": model, **row})
        all_truth.append(truth)
        all_mask.append(mask)
    truth = np.concatenate(all_truth)
    mask = np.concatenate(all_mask)
    pooled = {}
    for model in MODELS:
        choice = np.concatenate(all_choices[model])
        baseline = np.concatenate(all_baseline[model])
        pooled[model] = {"before": comparison.recommendation_metrics(baseline, truth, mask, ids),
                         "after": comparison.recommendation_metrics(choice, truth, mask, ids)}
    original = json.loads((REFERENCE / "summary.json").read_text())
    for model in MODELS:
        for stage in ("before", "after"):
            for key, value in pooled[model][stage].items():
                assert abs(value - original[model][stage][key]) < 1e-12
    result = {
        "status": "verified corrected_v2 frozen-prediction replay; not a six-week-model experiment",
        "decisions": int(mask.shape[0] * mask.shape[1]),
        "test_patients": int(mask.shape[0]),
        "common_recommender": str((FAIR / "shared_recommender.py").relative_to(ROOT)),
        "frozen_policy": policy,
        "same_final_policy_for_all_models": True,
        "identical_saved_choices_for_every_seed_and_model": True,
        "pooled": pooled,
        "by_seed": rows,
        "source_sha256": hashes,
    }
    (HERE / "replay_results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(pooled, rows)
    print(json.dumps({"verified": True, "pooled": pooled}, indent=2))


def plot(pooled, rows):
    names = ("GBDT nonlinear", "DoFlow", "Food4HealthKG\nreconstructed adapter")
    colors = ("#3273b9", "#dc8d2f", "#48a083")
    stages = (("before", "Uncalibrated"), ("after", "Frozen common policy"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for ax, key, title, fmt in (
        (axes[0], "recommendation_top1_pct", "Exact Top-1 accuracy", "{:.1f}%"),
        (axes[1], "recommendation_regret", "Mean recommendation regret", "{:.4f}"),
    ):
        x = np.arange(3)
        for offset, (stage, label) in zip((-.19, .19), stages):
            values = [pooled[model][stage][key] for model in MODELS]
            bars = ax.bar(x + offset, values, width=.36,
                          color=colors if stage == "after" else "#c6cbd1",
                          edgecolor="white", label=label)
            ax.bar_label(bars, labels=[fmt.format(value) for value in values], fontsize=8, padding=3)
        ax.set_xticks(x, names)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.18)
    axes[0].set_ylabel("Percent of 540 decisions")
    axes[1].set_ylabel("Excess GI/MH mean risk")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("corrected_v2: one frozen recommender for all three models")
    fig.savefig(HERE / "corrected_v2_replay.png", dpi=180, facecolor="white")
    fig.savefig(HERE / "corrected_v2_replay.svg", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    x = np.arange(len(SEEDS))
    for model, name, color in zip(MODELS, names, colors):
        values = [next(row["recommendation_top1_pct"] for row in rows
                       if row["seed"] == seed and row["model"] == model)
                  for seed in SEEDS]
        ax.plot(x, values, marker="o", linewidth=2, color=color,
                label=name.replace("\n", " "))
        for xi, value in zip(x, values):
            ax.annotate(f"{value:.1f}%", (xi, value), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, [f"Seed {seed}" for seed in SEEDS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Exact Top-1 accuracy (%)")
    ax.set_title("corrected_v2: common-policy test accuracy by seed")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "corrected_v2_by_seed.png", dpi=180, facecolor="white")
    fig.savefig(HERE / "corrected_v2_by_seed.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
