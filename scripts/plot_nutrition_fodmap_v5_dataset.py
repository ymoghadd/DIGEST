#!/usr/bin/env python3
"""Create overview plots for the v5 food catalog and simulated logging."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5"


def main():
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    names = catalog["feature_names"]
    values = np.asarray(catalog["standardized_features"], float)
    mask = np.asarray(catalog["feature_observed_mask"], bool)
    foods = catalog["foods"]
    fids = [f"F{i:02d}" for i in range(len(foods))]

    # Feature matrix: missing source cells remain gray rather than appearing as zero.
    fig, ax = plt.subplots(figsize=(15, 6.5))
    shown = np.ma.masked_where(~mask.T, values.T)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d9dde3")
    im = ax.imshow(shown, aspect="auto", cmap=cmap, vmin=-2, vmax=2)
    ax.set_xticks(np.arange(len(foods)))
    ax.set_xticklabels(fids, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Food ID (see README menu table)")
    ax.set_title("Standardized per-serving feature profile; gray = no entered quantitative value")
    fig.colorbar(im, ax=ax, label="Catalog z-score", shrink=.85)
    fig.tight_layout()
    fig.savefig(DATA / "food_feature_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Coverage by FODMAP category and food.
    fodmap_names = catalog["fodmap_categories"]
    start = names.index(fodmap_names[0])
    stop = names.index("quantified_fodmap_load_g")
    fmap = mask[:, start:stop].T.astype(float)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.imshow(fmap, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#d9dde3", "#4E79A7"]), vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(foods)))
    ax.set_xticklabels(fids, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(fodmap_names)))
    ax.set_yticklabels(fodmap_names)
    ax.set_xlabel("Food ID")
    ax.set_title("FODMAP value availability by food and component")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#4E79A7", label="Numeric value entered"), Patch(color="#d9dde3", label="Unreported / missing")],
              frameon=False, loc="upper center", bbox_to_anchor=(.5, -0.22), ncol=2)
    fig.tight_layout()
    fig.savefig(DATA / "fodmap_value_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Empirical randomized action balance across all 15 cohorts in each scenario.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True)
    for ax, scenario in zip(axes, ("no_predictive", "weak", "moderate")):
        counts = np.zeros(len(foods), int)
        folders = sorted(DATA.glob(f"{scenario}_*/observed.npz"))
        for path in folders:
            with np.load(path) as z:
                counts += np.bincount(z["actions"][:, 1:].ravel(), minlength=len(foods))
        percent = counts / counts.sum() * 100
        ax.bar(np.arange(len(foods)), percent, color={"no_predictive":"#2878B5", "weak":"#F28E2B", "moderate":"#59A14F"}[scenario])
        ax.axhline(100 / len(foods), color="#333333", ls="--", lw=1)
        ax.set_title(scenario.replace("_", " ").title())
        ax.set_xticks(np.arange(len(foods)))
        ax.set_xticklabels(fids, rotation=90, fontsize=7)
        ax.set_xlabel("Food ID")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Share of logged actions (%)")
    fig.suptitle("Factual food assignment frequency (uniform random policy; 43,500 actions/scenario)", y=1.03)
    fig.tight_layout()
    fig.savefig(DATA / "randomized_food_assignments.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Wrote three dataset plots")


if __name__ == "__main__": main()
