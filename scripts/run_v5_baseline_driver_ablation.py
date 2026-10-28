#!/usr/bin/env python3
"""Isolate the four static baseline-driver features in the v5 GBDT ablation.

Uses the already examined 303101--303115 cohorts, exact saved patient splits,
factual-only fitting/validation selection, and existing frozen full-model
predictions. Oracle files are read only after every ablation prediction is
saved. This is a development diagnostic, not independent confirmation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_nutrition_fodmap_v5_gbdt_ablations as base

HERE = ROOT / "comparisons/food_recommendation_augmented"
DATA = HERE / "dataset_nutrition_fodmap_v5"
REFERENCE = HERE / "results_nutrition_fodmap_v5/single_step_results"
ABLATIONS = HERE / "results_nutrition_fodmap_v5/gbdt_ablations"
OUT = ABLATIONS / "baseline_driver_isolation"
MODEL = "no_baseline_drivers"
LABEL = "Selected 2D, baseline drivers removed"
DRIVER_POSITIONS = (0, 1, 7, 9)  # pain, bloating, depressed mood, stress


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def without_drivers(contexts: np.ndarray) -> np.ndarray:
    result = contexts.copy()
    block = result[..., -20:]
    block[..., list(DRIVER_POSITIONS)] = 0.0
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(exist_ok=True)
    catalog = json.loads((DATA / "food_catalog.json").read_text())
    foods, response_names = base.s2d.catalog_features(catalog)
    full_freeze = json.loads((REFERENCE / "frozen_selection.json").read_text())
    base_freeze = json.loads((ABLATIONS / "frozen_selection.json").read_text())
    protocol = {
        "status": "Development-only isolated ablation on previously examined v5 cohorts.",
        "dataset": str(DATA.relative_to(ROOT)),
        "cohorts": [f"{sc}_{seed}" for sc in base.SCENARIOS for seed in base.SEEDS],
        "component_removed": "The four static baseline-driver columns selected from the 20 baseline/context descriptors: GI abdominal pain, GI bloating, depressed mood, and stress. They are set to zero for fitting, validation, and prediction.",
        "retained_components": "Current GI/MH state, scalar time context, both exposure-memory summaries and food-by-memory terms, the full nonlinear and interaction food basis, all 16 patient food-response directions, and the EKF-style patient filter.",
        "selection": "Fit the population transition on factual training rows; select decay, population ridge, and EKF prior variance by factual validation probability MSE only.",
        "grid": {"decay": list(base.DECAYS), "population_ridge": list(base.RIDGES), "patient_prior_variance": list(base.PRIOR_VARS)},
        "reference": "Original frozen full Selected 2D prediction arrays and exact same held-out patient IDs.",
        "inference": "Paired percentile bootstrap over 15 seed clusters, averaging the three scenarios within each seed.",
        "oracle_protocol": "Freeze and hash all test predictions before reading each cohort oracle once for scoring.",
        "response_feature_names": response_names,
        "warning": "These cohorts have been examined; this analysis is exploratory and not fresh-seed confirmation.",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    # Fit/select/predict for every cohort before reading any oracle.
    frozen = {"protocol": "protocol.json", "score_opened": False, "cohorts": {}}
    for scenario in base.SCENARIOS:
        for seed in base.SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            manifest = json.loads((folder / "manifest.json").read_text())
            with np.load(folder / "observed.npz") as z:
                raw = z["raw"].copy()
                contexts = z["contexts"].copy()
                actions = z["actions"].copy()
            if digest(folder / "observed.npz") != base_freeze["cohorts"][cohort]["observed_sha256"]:
                raise ValueError(f"Observed-data hash mismatch for {cohort}")
            contexts = without_drivers(contexts)
            split = manifest["splits"]
            train, val, test = (np.asarray(split[k], dtype=int)
                                for k in ("train", "validation", "test"))

            cache: dict[tuple[float, float], dict] = {}
            grid_rows = []
            for decay in base.DECAYS:
                for ridge in base.RIDGES:
                    key = (decay, ridge)
                    cache[key] = base.fit_population(
                        raw, contexts, actions, train, foods, decay, ridge, "full")
                    for prior in base.PRIOR_VARS:
                        val_pred = base.predict(
                            raw, contexts, actions, val, foods, cache[key], "full",
                            prior_var=prior, method="ekf")
                        grid_rows.append({
                            "decay": decay, "ridge": ridge,
                            "patient_prior_variance": prior,
                            "validation_factual_mse": base.factual_mse(
                                val_pred, raw, actions, val),
                        })
            winner = min(range(len(grid_rows)),
                         key=lambda idx: (grid_rows[idx]["validation_factual_mse"], idx))
            setting = grid_rows[winner]
            model = cache[(setting["decay"], setting["ridge"])]
            prediction = base.predict(
                raw, contexts, actions, test, foods, model, "full",
                prior_var=setting["patient_prior_variance"], method="ekf")
            validation_mse = setting["validation_factual_mse"]
            full_meta = full_freeze["cohorts"][cohort]["selected2d"]
            archive = pred_dir / f"{cohort}.npz"
            np.savez_compressed(archive, patient_ids=test, prediction=prediction)
            frozen["cohorts"][cohort] = {
                "scenario": scenario, "seed": seed,
                "test_patient_ids": test.tolist(),
                "setting": setting, "grid": grid_rows,
                "validation_factual_mse": validation_mse,
                "full_validation_factual_mse": full_meta["setting"]["validation_factual_mse"],
                "validation_mse_difference_vs_full": validation_mse - full_meta["setting"]["validation_factual_mse"],
                "observed_sha256": digest(folder / "observed.npz"),
                "prediction_path": str(archive.relative_to(ROOT)),
                "prediction_sha256": digest(archive),
            }
            print(f"FROZEN {cohort}: {setting}", flush=True)
    if len(frozen["cohorts"]) != len(base.SCENARIOS) * len(base.SEEDS):
        raise RuntimeError("Not every expected cohort was fitted")
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")

    # Score the saved predictions against the oracle in one pass per cohort.
    per_cohort = []
    for scenario in base.SCENARIOS:
        for seed in base.SEEDS:
            cohort = f"{scenario}_{seed}"
            folder = DATA / cohort
            with np.load(folder / "oracle.npz") as z:
                oracle = z["means"].copy()
            with np.load(folder / "observed.npz") as z:
                raw, actions = z["raw"].copy(), z["actions"].copy()
            ids = np.asarray(frozen["cohorts"][cohort]["test_patient_ids"], dtype=int)
            with np.load(pred_dir / f"{cohort}.npz") as z:
                prediction = z["prediction"].copy()
            with np.load(ABLATIONS / "predictions" / f"{cohort}.npz") as z:
                full_prediction = z["full_selected2d"].copy()
                ref_ids = z["patient_ids"].astype(int)
            if not np.array_equal(ids, ref_ids):
                raise ValueError(f"Reference patient IDs differ for {cohort}")
            for model_name, pred in (("full_selected2d", full_prediction),
                                     (MODEL, prediction)):
                scores = base.score_one(pred, oracle[ids], raw, actions, ids)
                row = {"cohort": cohort, "scenario": scenario, "seed": seed,
                       "model": model_name}
                row.update({metric: float(np.mean(value))
                            for metric, value in scores.items()})
                per_cohort.append(row)
            print(f"SCORED {cohort}", flush=True)
    frozen["score_opened"] = True
    (OUT / "frozen_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")

    metrics = ("top1_agreement", "top3_inclusion", "top3_overlap",
               "top5_inclusion", "top1_regret", "factual_mse")
    cluster = {}
    for model_name in ("full_selected2d", MODEL):
        cluster[model_name] = {}
        for seed in base.SEEDS:
            rows_seed = [r for r in per_cohort
                         if r["model"] == model_name and r["seed"] == seed]
            cluster[model_name][seed] = {
                metric: float(np.mean([r[metric] for r in rows_seed]))
                for metric in metrics}
    rng = np.random.default_rng(20261022)
    report = {"status": protocol["status"], "n_seed_clusters": len(base.SEEDS),
              "n_scenarios": len(base.SCENARIOS), "per_cohort": per_cohort,
              "validation_mse": {
                  "full_mean": float(np.mean([v["full_validation_factual_mse"]
                                               for v in frozen["cohorts"].values()])),
                  "no_baseline_drivers_mean": float(np.mean([v["validation_factual_mse"]
                                                             for v in frozen["cohorts"].values()])),
                  "paired_mean_difference": float(np.mean([v["validation_mse_difference_vs_full"]
                                                            for v in frozen["cohorts"].values()])),
              }, "aggregate": {}, "paired_difference_no_baseline_minus_full": {},
              "by_scenario": {}}
    for metric in metrics:
        full_values = np.asarray([cluster["full_selected2d"][s][metric]
                                  for s in base.SEEDS])
        ablated_values = np.asarray([cluster[MODEL][s][metric] for s in base.SEEDS])
        delta = ablated_values - full_values
        for name, values in (("full_selected2d", full_values), (MODEL, ablated_values)):
            report["aggregate"].setdefault(name, {})[metric] = {
                "estimate": float(values.mean()), "ci95": base.bootstrap_ci(values, rng)}
        report["paired_difference_no_baseline_minus_full"][metric] = {
            "estimate": float(delta.mean()), "ci95": base.bootstrap_ci(delta, rng),
            "per_seed_differences": delta.tolist()}
    for scenario in base.SCENARIOS:
        report["by_scenario"][scenario] = {}
        for metric in metrics:
            for model_name in ("full_selected2d", MODEL):
                vals = [r[metric] for r in per_cohort
                        if r["scenario"] == scenario and r["model"] == model_name]
                report["by_scenario"][scenario].setdefault(model_name, {})[metric] = float(np.mean(vals))
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUT / "per_cohort_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cohort", "scenario", "seed", "model", *metrics])
        writer.writeheader(); writer.writerows(per_cohort)
    with (OUT / "paired_seed_differences.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", *metrics])
        writer.writeheader()
        for seed in base.SEEDS:
            writer.writerow({"seed": seed, **{
                metric: cluster[MODEL][seed][metric] - cluster["full_selected2d"][seed][metric]
                for metric in metrics}})

    labels = (("top1_agreement", "Top-1 agreement", True),
              ("top3_inclusion", "Top-3 inclusion", True),
              ("top5_inclusion", "Top-5 shortlist inclusion", True),
              ("top1_regret", "Top-1 regret", False),
              ("factual_mse", "Factual MSE", False))
    fig, axs = plt.subplots(1, len(labels), figsize=(19, 4.7))
    names = ("full_selected2d", MODEL)
    display = ("Full Selected 2D", "Baseline drivers removed")
    colors = ("#4c78a8", "#e45756")
    for ax, (metric, title, percent) in zip(axs, labels):
        means = [report["aggregate"][n][metric]["estimate"] for n in names]
        cis = [report["aggregate"][n][metric]["ci95"] for n in names]
        scale = 100 if percent else 1
        y = np.asarray(means) * scale
        err = np.asarray([[means[i] - cis[i][0] for i in range(2)],
                          [cis[i][1] - means[i] for i in range(2)]]) * scale
        bars = ax.bar(range(2), y, color=colors, yerr=err, capsize=4)
        ax.set_title(title); ax.set_xticks(range(2)); ax.set_xticklabels(display, rotation=20, ha="right")
        ax.grid(axis="y", alpha=.25)
        for bar, value in zip(bars, y):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(),
                    f"{value:.2f}" if percent else f"{value:.5f}",
                    ha="center", va="bottom", fontsize=8)
    fig.suptitle("Isolated static baseline-driver ablation (v5 development seeds)")
    fig.tight_layout(); fig.savefig(OUT / "baseline_driver_metrics.png", dpi=180); fig.savefig(OUT / "baseline_driver_metrics.svg"); plt.close(fig)

    fig, axs = plt.subplots(1, len(labels), figsize=(19, 4.7))
    for ax, (metric, title, percent) in zip(axs, labels):
        item = report["paired_difference_no_baseline_minus_full"][metric]
        scale = 100 if percent else 1
        point, (lo, hi) = item["estimate"] * scale, np.asarray(item["ci95"]) * scale
        ax.errorbar([0], [point], yerr=[[point-lo], [hi-point]], fmt="o", capsize=5, color="#e45756")
        ax.axhline(0, color="black", lw=1); ax.set_xlim(-.5, .5); ax.set_xticks([])
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
        ax.set_ylabel("Ablation − full (pp)" if percent else "Ablation − full")
    fig.suptitle("Paired seed-cluster differences (95% bootstrap intervals)")
    fig.tight_layout(); fig.savefig(OUT / "baseline_driver_paired_differences.png", dpi=180); fig.savefig(OUT / "baseline_driver_paired_differences.svg"); plt.close(fig)

    readme = [
        "# Isolated baseline-driver ablation: v5 Selected 2D", "",
        "This is a development diagnostic on the already examined cohorts `303101–303115` across No Predictive, Weak, and Moderate (45 scenario-cohorts; 15 paired seed clusters). It is not independent confirmation.", "",
        "Only the four static baseline drivers were removed: GI abdominal pain, GI bloating, depressed mood, and stress. Their four input columns were set to zero in training, validation, and test. Current GI/MH state, scalar context, exposure memory, nonlinear food terms/interactions, all 16 personalized food-response directions, and the EKF-style patient update were retained.", "",
        "The population transition was refit on factual training transitions. Decay `{0.45, 0.70}`, population ridge `{10, 100}`, and EKF prior variance `{0.01, 0.05, 0.20, 0.50}` were selected using factual validation probability MSE only. The saved full Selected 2D predictions are the paired reference on identical test patients. All ablation predictions were frozen before the oracle files were opened for scoring.", "",
        "## Results", "",
        "Paired differences are baseline-drivers-removed minus full Selected 2D; intervals use a paired percentile bootstrap over 15 seed clusters, keeping the three scenarios together. Positive differences favor the ablation for agreement/inclusion; negative differences favor it for regret/MSE.", "",
        "| Metric | Full Selected 2D | Baseline drivers removed | Paired difference [95% CI] |", "|---|---:|---:|---:|",
    ]
    for metric, label, percent in labels:
        full = report["aggregate"]["full_selected2d"][metric]
        ablated = report["aggregate"][MODEL][metric]
        delta = report["paired_difference_no_baseline_minus_full"][metric]
        factor = 100 if percent else 1
        fmt = ".2f" if percent else (".5f" if metric == "top1_regret" else ".6f")
        unit = "%" if percent else ""
        md = lambda x: f"{x*factor:{fmt}}{unit}"
        readme.append(f"| {label} | {md(full['estimate'])} [{md(full['ci95'][0])}, {md(full['ci95'][1])}] | {md(ablated['estimate'])} [{md(ablated['ci95'][0])}, {md(ablated['ci95'][1])}] | {md(delta['estimate'])} [{md(delta['ci95'][0])}, {md(delta['ci95'][1])}] |")
    readme += ["", f"Mean validation factual MSE: full `{report['validation_mse']['full_mean']:.6f}`, ablation `{report['validation_mse']['no_baseline_drivers_mean']:.6f}`, paired cohort difference `{report['validation_mse']['paired_mean_difference']:+.6f}`. Validation scores are selection data and should be interpreted descriptively.", "",
               "## Charts", "", "![Levels with seed-cluster intervals](baseline_driver_metrics.png)", "", "![Paired differences](baseline_driver_paired_differences.png)", "",
               "## Reproduction", "", "Run from the repository root: `python scripts/run_v5_baseline_driver_ablation.py`. Source cohort hashes are checked against the prior ablation freeze. See `protocol.json`, `frozen_selection.json`, `report.json`, and `paired_seed_differences.csv` for run details and per-seed values.", ""]
    (OUT / "README.md").write_text("\n".join(readme))
    print(json.dumps({"output": str(OUT), "aggregate": report["aggregate"],
                      "paired_difference": report["paired_difference_no_baseline_minus_full"],
                      "validation_mse": report["validation_mse"]}, indent=2))


if __name__ == "__main__":
    main()
