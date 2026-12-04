#!/usr/bin/env python3
"""Compare a one-step G-Transformer adaptation on the Selected 2D cohorts.

This is an adapted Transformer g-computation baseline, not an exact
reproduction of the original G-Transformer. Hyperparameters are selected by
factual validation MSE. Test predictions are frozen before oracle outcomes
are opened for scoring.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic.g_transformer import fit_predict

DATA = ROOT / "comparisons" / "food_recommendation_augmented" / "dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS = ROOT / "comparisons" / "food_recommendation_augmented" / "results_selected2d_confirmatory_v4" / "single_step_results"
PRED_DIR = RESULTS / "g_transformer_predictions"
SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))
METHODS = ("selected2d", "doflow", "g_transformer")

# Prespecified small grid. Common optimizer settings are fixed below.
GRID = (
    {"hidden_dim": 32, "layers": 1, "dropout": 0.1},
    {"hidden_dim": 64, "layers": 2, "dropout": 0.1},
)
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 100, 12, 32
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
BOOTSTRAP_DRAWS = 10000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cohort(key):
    folder = DATA / key
    manifest = json.loads((folder / "manifest.json").read_text())
    with np.load(folder / "observed.npz") as z:
        raw, contexts, actions = z["raw"], z["contexts"], z["actions"]
    return folder, manifest, raw, contexts, actions


def predict_all():
    if not RESULTS.is_dir():
        raise FileNotFoundError(f"Confirmatory results not found: {RESULTS}")
    PRED_DIR.mkdir(exist_ok=True)
    protocol = {
        "method": "G-Transformer-style one-step g-computation adaptation",
        "paper": "Xiong et al., MLHC 2024, G-Transformer",
        "implementation_note": (
            "Causal Transformer history encoder and candidate-food outcome "
            "distribution head for one-step expected GI/MH predictions. "
            "This is a benchmark adaptation, not an exact reproduction of "
            "the original multi-step G-Transformer."
        ),
        "seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "split": "saved cohort manifest; identical patient-disjoint 70/15/15 split",
        "grid": list(GRID),
        "training": {
            "objective": "Gaussian likelihood for next-step symptom logits",
            "selection": "minimum factual validation probability MSE; no oracle outcomes used",
            "max_epochs": MAX_EPOCHS, "early_stopping_patience": PATIENCE,
            "batch_size_patients": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        },
        "test_protocol": (
            "Each decision prediction uses a causal mask and only the factual "
            "prefix through that decision. All predictions are frozen before "
            "the scoring pass reads oracle outcomes."
        ),
        "reuse_note": (
            "These are the previously examined confirmatory cohorts, reused "
            "at the user's request. Results are a retrospective secondary "
            "comparison, not an untouched final evaluation."
        ),
        "baselines": "Frozen Selected 2D and DoFlow predictions from the same saved cohorts.",
    }
    (RESULTS / "g_transformer_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )

    frozen = {
        "protocol_sha256": digest(RESULTS / "g_transformer_protocol.json"),
        "test_oracle_scored": False,
        "selected_by_cohort": {},
        "test_prediction_sha256": {},
    }
    for scenario_i, scenario in enumerate(SCENARIOS):
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder, manifest, raw, contexts, actions = load_cohort(key)
            if len(manifest["splits"]["train"]) != 70 or len(manifest["splits"]["validation"]) != 15 or len(manifest["splits"]["test"]) != 15:
                raise ValueError(f"Unexpected cohort split in {key}")
            train = np.asarray(manifest["splits"]["train"], dtype=int)
            validation = np.asarray(manifest["splits"]["validation"], dtype=int)
            test = np.asarray(manifest["splits"]["test"], dtype=int)
            start = time.perf_counter()
            prediction, selection = fit_predict(
                raw, contexts, actions, train, validation, test,
                GRID, seed + scenario_i * 100000,
                max_epochs=MAX_EPOCHS, patience=PATIENCE,
                batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )
            elapsed = time.perf_counter() - start
            path = PRED_DIR / f"{key}.npz"
            np.savez_compressed(path, patient_ids=test, g_transformer=prediction)
            frozen["selected_by_cohort"][key] = {
                "selected_grid_index": selection["selected_grid_index"],
                "selected_setting": selection["selected_setting"],
                "selected_epoch": selection["selected_epoch"],
                "validation_factual_probability_mse": selection["validation_factual_probability_mse"],
                "grid_results": selection["grid_results"],
                "parameter_count": selection["parameter_count"],
                "fit_and_prediction_seconds": elapsed,
                "prediction_path": str(path.relative_to(ROOT)),
            }
            frozen["test_prediction_sha256"][key] = digest(path)
            print("FROZEN", key, "setting", selection["selected_grid_index"],
                  "validation_mse", selection["validation_factual_probability_mse"],
                  "seconds", round(elapsed, 2), flush=True)
    frozen["test_oracle_scored"] = False
    (RESULTS / "g_transformer_frozen_selection.json").write_text(
        json.dumps(frozen, indent=2) + "\n"
    )


def patient_scores(prediction, raw, actions, patient_ids, oracle_means):
    """Per-patient agreement, regret and factual probability MSE."""
    risk = prediction.mean(axis=-1)
    oracle_risk = oracle_means.mean(axis=-1)
    choice = np.argmin(risk, axis=-1)
    selected_risk = np.take_along_axis(oracle_risk, choice[..., None], axis=-1)[..., 0]
    optimum = oracle_risk.min(axis=-1)
    agreement = (selected_risk <= optimum + 1e-8).mean(axis=1)
    regret = (selected_risk - optimum).mean(axis=1)
    factual_action = actions[patient_ids, 1:prediction.shape[1] + 1]
    factual_prediction = prediction[
        np.arange(len(patient_ids))[:, None],
        np.arange(prediction.shape[1])[None, :],
        factual_action,
    ]
    factual_target = raw[patient_ids, 1:prediction.shape[1] + 1, -2:]
    factual_mse = ((factual_prediction - factual_target) ** 2).mean(axis=(1, 2))
    return np.c_[agreement, regret, factual_mse], oracle_risk, choice


def score_all():
    frozen_path = RESULTS / "g_transformer_frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    expected_keys = [f"{s}_{seed}" for s in SCENARIOS for seed in SEEDS]
    if list(frozen["selected_by_cohort"]) != expected_keys:
        raise ValueError("Predictions are not frozen for all expected cohorts")
    for key in expected_keys:
        path = ROOT / frozen["selected_by_cohort"][key]["prediction_path"]
        if digest(path) != frozen["test_prediction_sha256"][key]:
            raise ValueError(f"Prediction hash mismatch: {key}")

    per_patient = {method: {} for method in METHODS}
    per_cohort = {}
    margin_points = {method: [] for method in METHODS}
    cohort_records = []
    for key in expected_keys:
        folder, manifest, raw, contexts, actions = load_cohort(key)
        test = np.asarray(manifest["splits"]["test"], dtype=int)
        pred_path = ROOT / frozen["selected_by_cohort"][key]["prediction_path"]
        with np.load(pred_path) as z:
            gpred = z["g_transformer"]
            saved_test = z["patient_ids"]
        if not np.array_equal(saved_test, test):
            raise ValueError(f"Patient ordering mismatch in {key}")
        baseline_path = RESULTS / key / "test_predictions_unscored.npz"
        with np.load(baseline_path) as z:
            if not np.array_equal(z["patient_ids"], test):
                raise ValueError(f"Baseline patient ordering mismatch in {key}")
            predictions = {
                "selected2d": z["selected2d"],
                "doflow": z["doflow"],
                "g_transformer": gpred,
            }

        # First oracle read for this comparison happens only after every
        # candidate model prediction has been frozen and hash-verified above.
        with np.load(folder / "oracle.npz") as z:
            oracle = z["means"][test]
        oracle_risk = oracle.mean(axis=-1)
        margins = np.sort(oracle_risk, axis=-1)[..., 1] - np.sort(oracle_risk, axis=-1)[..., 0]
        rows = {}
        for method, pred in predictions.items():
            scores, _, choice = patient_scores(pred, raw, actions, test, oracle)
            per_patient[method][key] = scores
            rows[method] = {
                "agreement": float(scores[:, 0].mean()),
                "expected_regret": float(scores[:, 1].mean()),
                "factual_mse": float(scores[:, 2].mean()),
                "n_patients": int(len(test)),
                "n_decisions": int(len(test) * pred.shape[1]),
            }
            hits = (np.take_along_axis(
                oracle_risk, choice[..., None], axis=-1
            )[..., 0] <= oracle_risk.min(axis=-1) + 1e-8)
            margin_points[method].extend(
                zip(margins.ravel().tolist(), hits.ravel().astype(float).tolist())
            )
        per_cohort[key] = rows
        scenario, seed = key.rsplit("_", 1)
        for method in METHODS:
            cohort_records.append({
                "scenario": scenario, "seed": int(seed), "method": method,
                **rows[method],
                "selected_setting": (
                    frozen["selected_by_cohort"][key]["selected_grid_index"]
                    if method == "g_transformer" else None
                ),
            })
        print("SCORED", key, flush=True)

    rng = np.random.default_rng(20261019)
    report = {
        "protocol": json.loads((RESULTS / "g_transformer_protocol.json").read_text()),
        "frozen_selection_sha256": digest(frozen_path),
        "per_cohort": per_cohort,
        "aggregate_by_scenario": {},
        "aggregate_all": {},
        "patient_bootstrap": {},
        "seed_cluster_bootstrap": {},
        "paired_seed_differences": {},
        "runtime_and_parameters": {},
        "margin_curves": {},
    }
    metrics = ("agreement", "expected_regret", "factual_mse")
    for scenario in SCENARIOS:
        keys = [f"{scenario}_{seed}" for seed in SEEDS]
        report["aggregate_by_scenario"][scenario] = {}
        for method in METHODS:
            arr = np.concatenate([per_patient[method][k] for k in keys])
            report["aggregate_by_scenario"][scenario][method] = {
                metric: float(arr[:, j].mean()) for j, metric in enumerate(metrics)
            }
        report["paired_seed_differences"][scenario] = {}
        report["patient_bootstrap"][scenario] = {}
        for method in METHODS:
            report["patient_bootstrap"][scenario][method] = {}
            vals = np.concatenate([per_patient[method][k] for k in keys])
            for j, metric in enumerate(metrics):
                v = vals[:, j]
                draws = np.asarray([
                    v[rng.integers(len(v), size=len(v))].mean()
                    for _ in range(BOOTSTRAP_DRAWS)
                ])
                report["patient_bootstrap"][scenario][method][metric] = {
                    "mean": float(v.mean()),
                    "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                }
        for method in ("selected2d", "doflow"):
            diff = np.concatenate([
                per_patient["g_transformer"][k][:, 0] - per_patient[method][k][:, 0]
                for k in keys
            ])
            draws = np.asarray([
                diff[rng.integers(len(diff), size=len(diff))].mean()
                for _ in range(BOOTSTRAP_DRAWS)
            ])
            report["patient_bootstrap"][scenario][f"g_transformer_minus_{method}"] = {
                "agreement_difference": float(diff.mean()),
                "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            report["paired_seed_differences"][scenario][str(seed)] = {
                method: float(
                    per_patient["g_transformer"][key][:, 0].mean()
                    - per_patient[method][key][:, 0].mean()
                )
                for method in ("selected2d", "doflow")
            }

    all_keys = expected_keys
    report["patient_bootstrap"]["all_scenarios"] = {}
    for method in METHODS:
        arr = np.concatenate([per_patient[method][key] for key in all_keys])
        report["aggregate_all"][method] = {
            metric: float(arr[:, j].mean()) for j, metric in enumerate(metrics)
        }
        report["patient_bootstrap"]["all_scenarios"][method] = {}
        for j, metric in enumerate(metrics):
            vals = arr[:, j]
            draws = np.asarray([
                vals[rng.integers(len(vals), size=len(vals))].mean()
                for _ in range(BOOTSTRAP_DRAWS)
            ])
            report["patient_bootstrap"]["all_scenarios"][method][metric] = {
                "mean": float(vals.mean()),
                "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
    for method in ("selected2d", "doflow"):
        seed_diffs = []
        for seed in SEEDS:
            values = []
            for scenario in SCENARIOS:
                key = f"{scenario}_{seed}"
                values.extend(
                    per_patient["g_transformer"][key][:, 0]
                    - per_patient[method][key][:, 0]
                )
            seed_diffs.append(float(np.mean(values)))
        seed_diffs = np.asarray(seed_diffs)
        draws = np.asarray([
            seed_diffs[rng.integers(len(seed_diffs), size=len(seed_diffs))].mean()
            for _ in range(BOOTSTRAP_DRAWS)
        ])
        report["seed_cluster_bootstrap"][f"g_transformer_minus_{method}"] = {
            "mean": float(seed_diffs.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "per_seed": seed_diffs.tolist(),
        }

    for method, pts in margin_points.items():
        arr = np.asarray(pts, dtype=float)
        edges = np.unique(np.quantile(arr[:, 0], np.linspace(0, 1, 11)))
        curve = []
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (arr[:, 0] >= lo) & (
                (arr[:, 0] <= hi) if i == len(edges) - 2 else (arr[:, 0] < hi)
            )
            if mask.any():
                curve.append({
                    "mean_margin": float(arr[mask, 0].mean()),
                    "n_decisions": int(mask.sum()),
                    "agreement": float(arr[mask, 1].mean()),
                })
        report["margin_curves"][method] = curve

    settings = [json.loads((RESULTS / "g_transformer_frozen_selection.json").read_text())
                ["selected_by_cohort"][key] for key in all_keys]
    report["runtime_and_parameters"] = {
        "mean_fit_prediction_seconds_per_cohort": float(np.mean([
            x["fit_and_prediction_seconds"] for x in settings
        ])),
        "mean_parameter_count": float(np.mean([x["parameter_count"] for x in settings])),
        "parameter_count_range": [
            int(min(x["parameter_count"] for x in settings)),
            int(max(x["parameter_count"] for x in settings)),
        ],
        "selected_grid_counts": {
            str(i): int(sum(x["selected_grid_index"] == i for x in settings))
            for i in range(len(GRID))
        },
    }
    (RESULTS / "g_transformer_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    with (RESULTS / "g_transformer_cohort_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cohort_records[0].keys())
        writer.writeheader()
        writer.writerows(cohort_records)

    colors = {"selected2d": "#4c78a8", "doflow": "#f58518", "g_transformer": "#54a24b"}
    labels = {"selected2d": "Selected 2D", "doflow": "DoFlow",
              "g_transformer": "G-Transformer adaptation"}

    # Chart 1: overall and scenario top-1 agreement with patient bootstrap CIs.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for panel, scope in ((axes[0], "all_scenarios"), (axes[1], None)):
        names = ["all scenarios"] if scope else list(SCENARIOS)
        x = np.arange(len(names))
        width = 0.24
        for mi, method in enumerate(METHODS):
            means, low, high = [], [], []
            for name in names:
                section = (report["aggregate_all"] if scope
                           else report["aggregate_by_scenario"][name])
                means.append(section[method]["agreement"] * 100)
                ci = (report["patient_bootstrap"][scope][method]["agreement"]["ci95"]
                      if scope else report["patient_bootstrap"][name][method]["agreement"]["ci95"])
                low.append(means[-1] - ci[0] * 100)
                high.append(ci[1] * 100 - means[-1])
            panel.bar(x + (mi - 1) * width, means, width, label=labels[method],
                      color=colors[method], yerr=np.asarray([low, high]),
                      capsize=3, alpha=.9)
        panel.set_xticks(x, [v.replace("_", " ") for v in names])
        panel.set_ylabel("Oracle top-1 agreement (%)")
        panel.set_ylim(0, 100)
        panel.grid(axis="y", alpha=.25)
        panel.legend(fontsize=8)
    fig.suptitle("G-Transformer adaptation vs. frozen confirmatory baselines")
    fig.tight_layout()
    fig.savefig(RESULTS / "g_transformer_comparison.png", dpi=190)
    fig.savefig(RESULTS / "g_transformer_comparison.svg")
    plt.close(fig)

    # Chart 2: paired seed differences, pooling the three scenarios by seed.
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(SEEDS))
    for method, offset, color in (("selected2d", -0.12, colors["selected2d"]),
                                  ("doflow", 0.12, colors["doflow"])):
        vals = report["seed_cluster_bootstrap"][f"g_transformer_minus_{method}"]["per_seed"]
        ax.scatter(x + offset, np.asarray(vals) * 100, label=f"vs {labels[method]}",
                   color=color, s=35)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x, [str(s)[-2:] for s in SEEDS])
    ax.set_xlabel("Seed suffix (cohort results pooled across scenarios)")
    ax.set_ylabel("G-Transformer agreement difference (percentage points)")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "g_transformer_paired_seed_differences.png", dpi=190)
    fig.savefig(RESULTS / "g_transformer_paired_seed_differences.svg")
    plt.close(fig)

    # Chart 3: oracle-margin curves for the three methods.
    fig, ax = plt.subplots(figsize=(7, 5))
    for method in METHODS:
        curve = report["margin_curves"][method]
        ax.plot([p["mean_margin"] for p in curve],
                [p["agreement"] * 100 for p in curve], "o-",
                label=labels[method], color=colors[method])
    ax.set_xlabel("Oracle top-two burden margin")
    ax.set_ylabel("Oracle top-1 agreement (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "g_transformer_margin_curve.png", dpi=190)
    fig.savefig(RESULTS / "g_transformer_margin_curve.svg")
    plt.close(fig)

    with (RESULTS / "README.md").open("a") as f:
        f.write(
            "\n## G-Transformer adaptation comparison\n\n"
            "A one-step G-Transformer-style g-computation adaptation was fitted "
            "and scored on the same 45 saved cohorts (seeds 202701–202715; "
            "three scenarios). The causal Transformer uses factual histories "
            "and a candidate-food outcome-distribution head. Hyperparameters "
            "were selected by factual validation probability MSE only. Test "
            "predictions were frozen before the oracle scoring pass. This is "
            "an adaptation, not an exact reproduction of the original "
            "multi-step G-Transformer, and these already examined cohorts do "
            "not constitute an untouched final test.\n\n"
            "See g_transformer_report.json, g_transformer_protocol.json, "
            "g_transformer_cohort_metrics.csv, g_transformer_comparison.png, "
            "g_transformer_paired_seed_differences.png, and "
            "g_transformer_margin_curve.png.\n"
        )
    print(json.dumps({
        "aggregate_all": report["aggregate_all"],
        "patient_bootstrap": report["patient_bootstrap"]["all_scenarios"],
        "seed_cluster_bootstrap": report["seed_cluster_bootstrap"],
        "runtime": report["runtime_and_parameters"],
    }, indent=2), flush=True)


def main():
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    predict_all()
    score_all()


if __name__ == "__main__":
    main()
