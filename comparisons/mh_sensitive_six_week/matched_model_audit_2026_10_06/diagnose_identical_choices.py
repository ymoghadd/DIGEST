"""Explain equal recommendation metrics without changing benchmark effects."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "dataset"
RESULTS = HERE / "six_week_models"
SEEDS = (101, 202, 303)
MODELS = ("gbdt", "doflow", "foodkg")


def describe(values):
    values = np.asarray(values, float)
    return {"min": float(values.min()), "p25": float(np.quantile(values, .25)),
            "median": float(np.median(values)), "p75": float(np.quantile(values, .75)),
            "max": float(values.max()), "mean": float(values.mean())}


def main():
    margins = {model: [] for model in MODELS}
    actual_margin = []
    ties = 0
    responder = []
    flip = []
    baselines = []
    delta_gi = []
    delta_mh = []
    per_seed = []
    score_matrix_differences = []
    for seed in SEEDS:
        folder = DATA / f"seed_{seed}"
        manifest = json.loads((folder / "manifest.json").read_text())
        test = np.asarray(manifest["splits"]["test"])
        with np.load(folder / "observed.npz", allow_pickle=False) as observed:
            baselines.append(np.column_stack((observed["baseline_gi"][test],
                                              observed["baseline_hads_d"][test] / 21)))
        with np.load(RESULTS / f"seed_{seed}_recommendations.npz", allow_pickle=False) as prediction:
            score_matrix_differences.extend(
                bool(not np.allclose(prediction[f"{left}_scores"], prediction[f"{right}_scores"]))
                for left, right in (("gbdt", "doflow"), ("gbdt", "foodkg"),
                                    ("doflow", "foodkg")))
            model_margin = {}
            for model in MODELS:
                scores = prediction[f"{model}_scores"]
                assert scores.shape == (15, 3)
                assert np.isfinite(scores).all()
                choice = prediction[model]
                np.testing.assert_array_equal(choice, np.argmin(scores, axis=1))
                assert np.all(choice == 1)
                margin = np.minimum(scores[:, 0], scores[:, 2]) - scores[:, 1]
                margins[model].extend(margin.tolist())
                model_margin[model] = describe(margin)
        with np.load(folder / "test_oracle.npz", allow_pickle=False) as oracle:
            gi = oracle["gi"].mean(axis=2)
            mh = oracle["mh"].mean(axis=2)
            utility = oracle["cumulative_utility"]
            np.testing.assert_allclose(utility, .6 * gi + .4 * mh, atol=1e-12)
            choice = np.argmin(utility, axis=1)
            gi_choice = np.argmin(gi, axis=1)
            changed = choice != gi_choice
            direct_response = np.any(oracle["direct_mh"][:, 2] < -1e-12, axis=1)
            benefit = utility[:, 1] - np.minimum(utility[:, 0], utility[:, 2])
            actual_margin.extend((-benefit).tolist())
            ties += int(np.sum(np.abs(benefit) <= 1e-10))
            responder.extend(direct_response.tolist())
            flip.extend(changed.tolist())
            delta_gi.extend((gi[:, 1] - gi[:, 2]).tolist())
            delta_mh.extend((mh[:, 1] - mh[:, 2]).tolist())
            per_seed.append({"seed": seed, "mh_changes_gi_choice": int(changed.sum()),
                             "direct_probiotic_mh_responders": int(direct_response.sum()),
                             "flips_with_direct_probiotic_response": int(np.sum(changed & direct_response)),
                             "diet_tied_for_best": int(np.sum(np.abs(benefit) <= 1e-10)),
                             "diet_strictly_suboptimal": int(np.sum(benefit > 1e-10)),
                             "model_diet_advantage": model_margin})
    responder = np.asarray(responder, bool)
    flip = np.asarray(flip, bool)
    baselines = np.concatenate(baselines)
    actual_margin = np.asarray(actual_margin)
    delta_gi = np.asarray(delta_gi)
    delta_mh = np.asarray(delta_mh)
    assert flip.sum() == 5 and np.all(responder[flip])
    result = {
        "patients": 45,
        "model_comparison_status": "non-discriminating for recommendation ranking on this split",
        "all_three_score_matrices_different": bool(all(score_matrix_differences)),
        "all_three_choose_low_fodmap_on_every_patient": True,
        "model_predicted_diet_advantage_over_best_alternative":
            {model: describe(values) for model, values in margins.items()},
        "oracle_diet_advantage_over_best_alternative": describe(actual_margin),
        "oracle_diet_ties": ties,
        "oracle_diet_strictly_suboptimal": int(np.sum(actual_margin < -1e-10)),
        "mh_changes_gi_only_choice": int(flip.sum()),
        "direct_probiotic_mh_responders": int(responder.sum()),
        "mh_changes_with_direct_probiotic_response": int(np.sum(flip & responder)),
        "direct_probiotic_response_flag_available_to_models": False,
        "baseline_by_hidden_response": {
            "responders": {"mean_gi": float(baselines[responder, 0].mean()),
                           "mean_hads_d_normalized": float(baselines[responder, 1].mean())},
            "others": {"mean_gi": float(baselines[~responder, 0].mean()),
                       "mean_hads_d_normalized": float(baselines[~responder, 1].mean())},
        },
        "true_diet_vs_probiotic_components_on_mh_flips": {
            "gi_utility_difference_mean": float((.6 * delta_gi)[flip].mean()),
            "mh_utility_difference_mean": float((.4 * delta_mh)[flip].mean()),
            "joint_difference_mean": float((.6 * delta_gi + .4 * delta_mh)[flip].mean()),
        },
        "per_seed": per_seed,
        "interpretation": "The score functions differ, but all rank diet first. Five exact errors are strict diet losses and five are oracle ties. The independent probiotic response draw is hidden from observed.npz and all five MH-driven oracle changes occur in true direct responders.",
    }
    (RESULTS / "identical_choice_diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    positions = (1, 2, 3, 4.5)
    sets = [margins[m] for m in MODELS] + [actual_margin]
    boxes = ax.boxplot(sets, positions=positions, widths=.5, patch_artist=True,
                       medianprops={"color": "black"})
    for box, color in zip(boxes["boxes"], ("#3273b9", "#dc8d2f", "#48a083", "#666666")):
        box.set_facecolor(color)
        box.set_alpha(.75)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(positions, ("GBDT", "DoFlow", "FoodKG arm graph", "True 42-day utility"))
    ax.set_ylabel("Diet advantage over best other strategy\n(positive favors diet)")
    ax.set_title("Different predicted margins, identical diet recommendations")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for extension in ("png", "svg"):
        fig.savefig(RESULTS / f"diet_margin_diagnosis.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
