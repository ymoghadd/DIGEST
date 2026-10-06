"""Report only frozen original-task competitors; no model fitting or adapters."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "unmodified_comparators_2026_10_06"
MODELS = ("gbdt", "doflow", "foodkg")
LABELS = ("GBDT nonlinear", "DoFlow", "Food4HealthKG\nreconstructed graph scorer")
COLORS = ("#3273b9", "#dc8d2f", "#48a083")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay_path = HERE / "replay_results.json"
    replay = json.loads(replay_path.read_text())
    assert replay["identical_saved_choices_for_every_seed_and_model"]
    assert replay["same_final_policy_for_all_models"]
    assert replay["decisions"] == 540
    result = {
        "scope": "Unmodified frozen prediction artifacts, shared-recommender replay only",
        "corrected_v2": {
            "decisions": replay["decisions"], "test_patients": replay["test_patients"],
            "same_recommender": replay["same_final_policy_for_all_models"],
            "pooled": replay["pooled"],
            "frozen_policy": replay["frozen_policy"],
            "all_saved_choices_verified": replay["identical_saved_choices_for_every_seed_and_model"],
        },
        "six_week_synthetic": {
            "gbdt": {"status": "not evaluated: frozen 42-food next-day architecture has no three-strategy six-week input/target interface",
                     "top1_pct": None, "regret": None},
            "doflow": {"status": "not evaluated: frozen 42-food next-day architecture has no three-strategy six-week input/target interface",
                       "top1_pct": None, "regret": None},
            "foodkg": {"status": "not evaluated: frozen food-compound graph has no strain-specific probiotic strategy node or six-week target",
                       "top1_pct": None, "regret": None},
        },
        "source_sha256": {
            str(replay_path.relative_to(HERE)): sha256(replay_path),
        },
        "competitor_training_or_architecture_changed_in_this_run": False,
        "only_comparator_operation": "Apply the original frozen common recommender to saved corrected_v2 predictions and graph scores",
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    corrected_v2_plot(replay["pooled"])
    coverage_plot()
    print(json.dumps({"corrected_v2": result["corrected_v2"]["pooled"],
                      "six_week_unmodified_model_results_available": False}, indent=2))


def corrected_v2_plot(pooled):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, key, title, ylabel in (
        (axes[0], "recommendation_top1_pct", "Exact Top-1", "Percent of 540 decisions"),
        (axes[1], "recommendation_regret", "Mean regret", "Excess mean GI/MH risk"),
    ):
        values = [pooled[model]["after"][key] for model in MODELS]
        bars = ax.bar(LABELS, values, color=COLORS)
        labels = [f"{value:.2f}%" if key.endswith("pct") else f"{value:.6f}" for value in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.2)
    axes[0].set_ylim(0, 100)
    fig.suptitle("corrected_v2 · 540 food decisions · frozen outputs · one common recommender")
    fig.supxlabel("77.78% belongs to a separate six-week GBDT adapter on 45 strategy decisions; it is not a corrected_v2 score.",
                 fontsize=9)
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"corrected_v2_shared_recommender.{extension}",
                    dpi=180, facecolor="white")
    plt.close(fig)


def coverage_plot():
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.axis("off")
    rows = (
        ("GBDT", "N/A · frozen food-decision model cannot score three six-week strategies"),
        ("DoFlow", "N/A · frozen food-decision model cannot score three six-week strategies"),
        ("Food4HealthKG", "N/A · frozen food graph has no probiotic-strategy score"),
    )
    table = ax.table(cellText=rows, colLabels=("Model", "Six-week Top-1 status"),
                     loc="center", cellLoc="left", colWidths=(.22, .78))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.set_facecolor("#e9eef4" if row == 0 else "white")
    ax.set_title("Six-week dataset: unmodified model results unavailable",
                 loc="left", pad=18, fontsize=14)
    for extension in ("png", "svg"):
        fig.savefig(OUT / f"six_week_coverage.{extension}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
