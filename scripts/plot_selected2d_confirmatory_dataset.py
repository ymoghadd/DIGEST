#!/usr/bin/env python3
"""Create descriptive plots for the Selected 2D confirmatory dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "comparisons/food_recommendation_augmented/dataset_serving_scaled_v4_selected2d_confirmatory"
DEFAULT_CATALOG = ROOT / "scripts/data/selected2d_confirmatory_v4/food_catalog.json"
SCENARIOS = ("no_predictive", "weak", "moderate")
LABELS = {"no_predictive": "No Predictive", "weak": "Weak", "moderate": "Moderate"}
COLORS = {"no_predictive": "#2878B5", "weak": "#F28E2B", "moderate": "#59A14F"}


def load_cohorts(data_dir: Path):
    cohorts = []
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        with np.load(folder / "observed.npz") as z:
            observed = {k: z[k] for k in z.files}
        with np.load(folder / "oracle.npz") as z:
            oracle = {k: z[k] for k in z.files}
        cohorts.append((manifest, observed, oracle))
    if len(cohorts) != 45:
        raise ValueError(f"Expected 45 cohort folders, found {len(cohorts)} in {data_dir}")
    return cohorts


def pipeline_chart(path: Path):
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    boxes = [
        (0.25, 1.35, 2.2, 1.55, "Source training templates\n70 baseline/phenotype rows\nper scenario × source seed", "#E8EEF7"),
        (3.0, 1.35, 2.2, 1.55, "Sample 100 patients\nwith replacement; split\n70 / 15 / 15", "#E8EEF7"),
        (5.75, 1.35, 2.2, 1.55, "Seeded simulator\n12-food menu + patient\nresponse parameters", "#EAF4EA"),
        (8.5, 1.35, 2.0, 1.55, "29 randomized\ntransitions per patient\n+ 30 states", "#EAF4EA"),
        (11.0, 1.35, 1.75, 1.55, "Observed data\nand oracle\nfood means", "#FFF2DC"),
    ]
    for x, y, w, h, label, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#52606D", linewidth=1.2, zorder=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, zorder=3)
    for x1, x2 in ((2.45, 3.0), (5.2, 5.75), (7.95, 8.5), (10.5, 11.0)):
        ax.annotate("", xy=(x2 - .05, 2.12), xytext=(x1 + .05, 2.12), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#52606D"})
    ax.text(6.5, 3.55, "Confirmatory cohort generation (45 independent scenario–seed cohorts)", ha="center", fontsize=15, weight="bold")
    ax.text(6.5, .55, "Only baseline/phenotype templates are reused; longitudinal foods, contexts, patient effects, and outcomes are freshly generated.", ha="center", fontsize=10, color="#374151")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def split_chart(path: Path, cohorts):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    split_names = ("train", "validation", "test")
    split_colors = ("#4E79A7", "#F28E2B", "#59A14F")
    bottom = np.zeros(3)
    totals = []
    for split, color in zip(split_names, split_colors):
        values = []
        for scenario in SCENARIOS:
            n = sum(len(m["splits"][split]) for m, _, _ in cohorts if m["scenario"] == scenario)
            values.append(n)
        totals.append(values)
    totals = np.asarray(totals).T
    for i, (split, color) in enumerate(zip(split_names, split_colors)):
        vals = totals[:, i]
        ax.bar([LABELS[s] for s in SCENARIOS], vals, bottom=bottom, label=f"{split}: {int(vals[0])} patients/cohort", color=color)
        for x, (b, v) in enumerate(zip(bottom, vals)):
            ax.text(x, b + v / 2, f"{int(v):,}", ha="center", va="center", color="white", weight="bold")
        bottom += vals
    ax.set_ylabel("Patients across 15 seeds")
    ax.set_title("Patient-disjoint splits by scenario")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_ylim(0, 1650)
    ax.grid(axis="y", alpha=.22)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def food_chart(path: Path, cohorts, catalog):
    foods = catalog["foods"]
    names = [f.get("name", f"Food {i+1}") for i, f in enumerate(foods)]
    x = np.arange(len(foods))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        counts = np.zeros(len(foods), dtype=int)
        for manifest, obs, _ in cohorts:
            if manifest["scenario"] == scenario:
                actions = obs["actions"][:, 1:]
                counts += np.bincount(actions.ravel(), minlength=len(foods))
        total = counts.sum()
        ax.bar(x, counts / total * 100, color=COLORS[scenario])
        ax.axhline(100 / len(foods), color="#333333", ls="--", lw=1, label="Uniform expectation (8.33%)")
        ax.set_title(LABELS[scenario])
        ax.set_xticks(x)
        ax.set_xticklabels([f"F{i+1}" for i in x], rotation=0)
        ax.set_xlabel("Catalog food ID")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Share of logged actions (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Randomized factual-food assignments (43,500 transitions per scenario)", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def trajectory_chart(path: Path, cohorts):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for outcome, ax in enumerate(axes):
        for scenario in SCENARIOS:
            patient_paths = []
            for manifest, obs, _ in cohorts:
                if manifest["scenario"] == scenario:
                    # raw columns 4 and 5 are current GI and MH state.
                    patient_paths.append(obs["raw"][:, :, 4 + outcome])
            paths = np.concatenate(patient_paths, axis=0)
            mean = paths.mean(axis=0)
            sd = paths.std(axis=0)
            t = np.arange(paths.shape[1])
            ax.plot(t, mean, color=COLORS[scenario], label=LABELS[scenario], lw=2)
            ax.fill_between(t, mean - sd, mean + sd, color=COLORS[scenario], alpha=.13, linewidth=0)
        ax.set_title(("GI symptom state" if outcome == 0 else "Mental-health symptom state") + " (mean ± 1 SD)")
        ax.set_xlabel("Observation index")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Observed symptom value (0–1)")
    axes[1].legend(frameon=False)
    fig.suptitle("Simulated symptom trajectories across all patients", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def composition_chart(path: Path, catalog):
    foods = catalog["foods"]
    names = [f.get("name", f"Food {i+1}") for i, f in enumerate(foods)]
    nutrient_names = [n["name"] for n in catalog.get("nutrients", [])]
    if not nutrient_names:
        nutrient_names = [f"Dose {i+1}" for i in range(4)]
    doses = np.asarray([f["normalized_doses"] for f in foods], float)
    fam_names = catalog["fodmap_family_names"][:-1]
    fam = np.asarray([f["fodmap_annotation"]["family_vector"][:-1] for f in foods], float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    im = ax1.imshow(doses.T, aspect="auto", cmap="viridis")
    ax1.set_yticks(np.arange(len(nutrient_names)))
    ax1.set_yticklabels(nutrient_names)
    ax1.set_xticks(np.arange(len(names)))
    ax1.set_xticklabels([f"F{i+1}" for i in range(len(names))])
    ax1.set_title("Normalized per-serving nutrient doses")
    ax1.set_xlabel("Catalog food ID")
    fig.colorbar(im, ax=ax1, fraction=.046, pad=.04, label="Normalized dose")
    ax2.imshow(fam.T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax2.set_yticks(np.arange(len(fam_names)))
    ax2.set_yticklabels(fam_names)
    ax2.set_xticks(np.arange(len(names)))
    ax2.set_xticklabels([f"F{i+1}" for i in range(len(names))])
    ax2.set_title("Annotated FODMAP-family presence")
    ax2.set_xlabel("Catalog food ID")
    fig.suptitle("The 12-food candidate menu", y=.99, fontsize=14)
    fig.text(.5, .015, "Food names and annotations are in food_catalog.json; family labels are synthetic annotations, not clinical certification.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args()
    cohorts = load_cohorts(args.data)
    catalog = json.loads(args.catalog.read_text())
    pipeline_chart(args.data / "generation_pipeline.png")
    split_chart(args.data / "patient_splits.png", cohorts)
    food_chart(args.data / "food_assignment_frequency.png", cohorts, catalog)
    trajectory_chart(args.data / "symptom_trajectories.png", cohorts)
    composition_chart(args.data / "food_menu_composition.png", catalog)
    print(f"Wrote five charts to {args.data}")


if __name__ == "__main__":
    main()
