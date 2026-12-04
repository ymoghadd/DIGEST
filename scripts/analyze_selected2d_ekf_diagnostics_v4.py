"""Analyze EKF predictive uncertainty and patient-response adaptation.

Uses the frozen Selected 2D settings and test-patient splits from the
202701-202715 confirmatory cohorts. It reads factual observed outcomes only;
no oracle file or baseline model is loaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "comparisons" / "food_recommendation_augmented"
DATA = HERE / "dataset_serving_scaled_v4_selected2d_confirmatory"
RESULTS = HERE / "results_selected2d_confirmatory_v4" / "single_step_results"
OUT = RESULTS / "ekf_uncertainty_adaptation"
CATALOG = HERE / "dataset_serving_scaled_v4" / "food_catalog.json"
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic import selected2d

SCENARIOS = ("no_predictive", "weak", "moderate")
SEEDS = tuple(range(202701, 202716))
HEADS = ("GI", "Mental health")


def save_figure(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def bootstrap_patient(values, patient_ids, rng, reps=3000, statistic="mean"):
    """Patient-cluster percentile interval for a scalar transition metric."""
    ids = np.unique(patient_ids)
    groups = [values[patient_ids == p] for p in ids]
    draws = []
    for _ in range(reps):
        chosen = rng.integers(len(ids), size=len(ids))
        if statistic == "mean":
            draws.append(np.mean([np.mean(groups[i]) for i in chosen]))
        else:
            n = sum(len(groups[i]) for i in chosen)
            total = sum(float(np.sum(groups[i])) for i in chosen)
            total_sq = sum(float(np.sum(groups[i] ** 2)) for i in chosen)
            draws.append(np.sqrt(max(0.0, (total_sq - total * total / n) / max(1, n - 1))))
    draws = np.asarray(draws)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text())
    doses, families, response = selected2d.catalog_features(catalog)
    frozen = json.loads((RESULTS / "frozen_selection.json").read_text())
    all_rows = []
    trajectory_rows = []
    cohort_meta = []

    for scenario in SCENARIOS:
        for seed in SEEDS:
            key = f"{scenario}_{seed}"
            folder = DATA / key
            manifest = json.loads((folder / "manifest.json").read_text())
            arrays = np.load(folder / "observed.npz")
            raw, contexts, actions = (arrays[n] for n in ("raw", "contexts", "actions"))
            test = np.asarray(manifest["splits"]["test"], int)
            setting = frozen["selected_by_cohort"][key]["selected2d"]
            model = selected2d.fit(
                raw, contexts, actions,
                np.asarray(manifest["splits"]["train"], int),
                float(setting["decay"]), float(setting["ridge"]),
                doses, families, response,
                use_fourier="structured_action_centered", rolling_history_window=0,
            )
            model["patient_prior_variance"] *= float(setting["patient_prior_multiplier"])
            traces = []
            pred, _ = selected2d.predict(
                raw, contexts, actions, test, model, doses, families, response,
                filter_trace_records=traces,
            )
            # Confirm that instrumenting the filter left the frozen predictions
            # exactly unchanged on the original confirmatory patient order.
            archived = np.load(RESULTS / key / "test_predictions_unscored.npz")
            if not np.array_equal(archived["patient_ids"], test):
                raise RuntimeError(f"Test-patient ordering mismatch for {key}")
            delta = float(np.max(np.abs(pred - archived["selected2d"])))
            if delta != 0.0:
                raise RuntimeError(f"Diagnostic instrumentation changed predictions for {key}: {delta}")
            cohort_meta.append({"cohort": key, "test_patients": len(test),
                                "decisions": int(pred.shape[0] * pred.shape[1]),
                                "max_prediction_difference": delta})

            test_lookup = {int(patient): j for j, patient in enumerate(test)}
            for row in traces:
                patient = int(row["patient"])
                pi = test_lookup[patient]
                food = int(row["logged_food"])
                obs = np.asarray(row["observed_next"], float)
                eta = np.asarray(row["food_logit_mean"])[food]
                total_var = np.asarray(row["food_logit_variance"])[food]
                patient_var = np.asarray(row["food_patient_variance"])[food]
                eta_obs = logit(np.clip(obs, 1e-6, 1 - 1e-6))
                for h in range(2):
                    sd = float(np.sqrt(max(total_var[h], 1e-12)))
                    z = float((eta_obs[h] - eta[h]) / sd)
                    all_rows.append({
                        "cohort": key, "scenario": scenario, "seed": seed,
                        "patient": patient, "step": int(row["step"]),
                        "prefix_after_update": int(row["step"] + 1),
                        "head": HEADS[h], "observed": float(obs[h]),
                        "predicted_probability": float(expit(eta[h])),
                        "predicted_logit": float(eta[h]), "observed_logit": float(eta_obs[h]),
                        "logit_error": float(eta_obs[h] - eta[h]),
                        "predictive_logit_sd": sd,
                        "patient_component_logit_sd": float(np.sqrt(max(patient_var[h], 0))),
                        "standardized_error": z,
                    })
                # One trace row per patient-step, retaining all ten coefficients.
                prior_mean = np.asarray(row["theta_prior_mean"])
                prior_sd = np.sqrt(np.maximum(np.diag(np.asarray(row["theta_prior_covariance"])), 1e-12))
                post_mean = np.asarray(row["theta_mean_post"])
                post_cov = np.asarray(row["theta_covariance_post"])
                post_sd = np.sqrt(np.maximum(np.diag(post_cov), 1e-12))
                for j in range(len(post_mean)):
                    direction = j % 5 + 1
                    head = HEADS[j // 5]
                    trajectory_rows.append({
                        "cohort": key, "scenario": scenario, "seed": seed,
                        "patient": patient, "prefix": int(row["step"] + 1),
                        "head": head, "direction": direction,
                        "standardized_mean_shift": float((post_mean[j] - prior_mean[j]) / prior_sd[j]),
                        "posterior_sd_ratio": float(post_sd[j] / prior_sd[j]),
                    })
            print("DIAGNOSTIC", key, "trace_rows", len(traces), flush=True)

    # Metrics: logit-scale standardized residual diagnostics and interval coverage.
    import pandas as pd
    df = pd.DataFrame(all_rows)
    traj = pd.DataFrame(trajectory_rows)
    df.to_csv(OUT / "predictive_uncertainty_rows.csv", index=False)
    traj.to_csv(OUT / "posterior_direction_trajectories.csv", index=False)
    rng = np.random.default_rng(4802026)
    metrics = {}
    for head in HEADS:
        sub = df[df["head"] == head]
        z = sub.standardized_error.to_numpy()
        # Patient indices are cohort-local; combine cohort and patient so the
        # cluster bootstrap samples actual held-out patients, not reused IDs.
        patient_ids = (sub.cohort.astype(str) + ":" + sub.patient.astype(str)).to_numpy()
        metrics[head] = {
            "n_patients": int(sub[["cohort", "patient"]].drop_duplicates().shape[0]),
            "n_one_step_predictions": int(len(sub)),
            "standardized_residual_mean": float(z.mean()),
            "standardized_residual_sd": float(z.std(ddof=1)),
            "standardized_residual_mean_patient_bootstrap_95ci": bootstrap_patient(z, patient_ids, rng),
            "standardized_residual_sd_patient_bootstrap_95ci": bootstrap_patient(z, patient_ids, rng, statistic="sd"),
            "central_interval_coverage": {
                str(level): float(np.mean(np.abs(z) <= norm.ppf((1 + level) / 2)))
                for level in (.50, .80, .90, .95)
            },
            "mean_predictive_logit_sd": float(sub.predictive_logit_sd.mean()),
            "mean_patient_component_logit_sd": float(sub.patient_component_logit_sd.mean()),
            "mean_absolute_probability_error": float(np.mean(np.abs(sub.observed - sub.predicted_probability))),
        }

    # Reliability plot: does predictive spread track actual forecast error?
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, head in zip(axes, HEADS):
        sub = df[df["head"] == head]
        z = sub.standardized_error.to_numpy()
        sd = sub.predictive_logit_sd.to_numpy()
        # Equal-count bins, based on forecast-time uncertainty only.
        order = np.argsort(sd)
        bins = np.array_split(order, 10)
        xs, ys = [], []
        for ix in bins:
            if len(ix) < 10:
                continue
            xs.append(float(np.sqrt(np.mean(sd[ix] ** 2))))
            ys.append(float(np.sqrt(np.mean((z[ix] * sd[ix]) ** 2))))
        lim = max(max(xs, default=1), max(ys, default=1)) * 1.08
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="ideal calibration")
        ax.plot(xs, ys, "o-", lw=1.8, label="observed logit RMSE")
        ax.set(xlabel="Predicted logit SD (bin RMS)", ylabel="Observed logit RMSE",
               title=head, xlim=(0, lim), ylim=(0, lim))
        ax.grid(alpha=.25)
        ax.legend(frameon=False)
    fig.suptitle("Selected 2D one-step predictive uncertainty calibration")
    save_figure(fig, "predictive_uncertainty_reliability")

    # Central interval coverage versus nominal coverage.
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    nominal = np.array([.50, .80, .90, .95])
    ax.plot(nominal, nominal, "k--", label="ideal")
    for head in HEADS:
        coverage = np.array([metrics[head]["central_interval_coverage"][str(x)] for x in nominal])
        ax.plot(nominal, coverage, "o-", lw=2, label=head)
    ax.set(xlabel="Nominal central interval coverage", ylabel="Observed coverage",
           title="Forecast interval coverage (logit-normal approximation)", xlim=(.45, 1), ylim=(.45, 1))
    ax.grid(alpha=.25); ax.legend(frameon=False)
    save_figure(fig, "predictive_interval_coverage")

    # Posterior mean movement from the prior, in prior-SD units.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, head in zip(axes, HEADS):
        sub = traj[traj["head"] == head]
        for direction in range(1, 6):
            d = sub[sub.direction == direction]
            grouped = d.groupby("prefix").standardized_mean_shift.apply(
                lambda x: np.median(np.abs(x.to_numpy())))
            qlo = d.groupby("prefix").standardized_mean_shift.apply(
                lambda x: np.quantile(np.abs(x.to_numpy()), .25))
            qhi = d.groupby("prefix").standardized_mean_shift.apply(
                lambda x: np.quantile(np.abs(x.to_numpy()), .75))
            x = grouped.index.to_numpy()
            ax.plot(x, grouped.to_numpy(), label=f"Direction {direction}")
            ax.fill_between(x, qlo.to_numpy(), qhi.to_numpy(), alpha=.10)
        ax.set(title=head, xlabel="Factual observations assimilated", ylabel="Median |posterior mean − prior mean| / prior SD")
        ax.grid(alpha=.25)
    axes[-1].legend(frameon=False, ncol=1, fontsize=8)
    fig.suptitle("Patient food-response estimates adapt as factual history accumulates")
    save_figure(fig, "food_response_direction_adaptation")

    # Posterior uncertainty contraction by coefficient direction.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, head in zip(axes, HEADS):
        sub = traj[traj["head"] == head]
        for direction in range(1, 6):
            d = sub[sub.direction == direction]
            grouped = d.groupby("prefix").posterior_sd_ratio.median()
            qlo = d.groupby("prefix").posterior_sd_ratio.quantile(.25)
            qhi = d.groupby("prefix").posterior_sd_ratio.quantile(.75)
            x = grouped.index.to_numpy()
            ax.plot(x, grouped.to_numpy(), label=f"Direction {direction}")
            ax.fill_between(x, qlo.to_numpy(), qhi.to_numpy(), alpha=.10)
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set(title=head, xlabel="Factual observations assimilated", ylabel="Posterior SD / prior SD")
        ax.grid(alpha=.25)
    axes[-1].legend(frameon=False, ncol=1, fontsize=8)
    fig.suptitle("Uncertainty in patient food-response directions over the factual prefix")
    save_figure(fig, "food_response_direction_uncertainty")

    adaptation_summary = {}
    for head in HEADS:
        adaptation_summary[head] = {}
        for prefix in (1, 5, 10, 20, 29):
            part = traj[(traj["head"] == head) & (traj.prefix == prefix)]
            adaptation_summary[head][str(prefix)] = {
                "median_absolute_posterior_mean_shift_in_prior_sd": float(
                    part.standardized_mean_shift.abs().median()),
                "median_posterior_sd_over_prior_sd": float(part.posterior_sd_ratio.median()),
            }
    report = {
        "purpose": "Direct evaluation of Selected 2D EKF predictive uncertainty and factual-prefix adaptation",
        "cohort_source": str(DATA.relative_to(ROOT)),
        "confirmatory_results_source": str(RESULTS.relative_to(ROOT)),
        "seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "n_cohorts": len(cohort_meta),
        "n_test_patients": int(df[["cohort", "patient"]].drop_duplicates().shape[0]),
        "n_factual_one_step_predictions": int(len(df)),
        "patient_disjoint_split": "Original manifest test patient IDs and exact saved order in all 45 cohorts",
        "factual_prefix_protocol": "At each step predict the logged food's next observed GI/MH before assimilating that next observation; then record the posterior update.",
        "oracle_access": False,
        "baseline_reruns": False,
        "frozen_prediction_reproduction": {
            "all_exact": all(x["max_prediction_difference"] == 0 for x in cohort_meta),
            "max_abs_difference": max(x["max_prediction_difference"] for x in cohort_meta),
        },
        "uncertainty_method": "Predictive logit variance from the EKF state, patient coefficient, population coefficient, process, and observation components; residuals use observed outcomes transformed by clipped logit. Interval coverage is a Gaussian/logit-normal approximation, not a calibrated guarantee.",
        "metrics_by_head": metrics,
        "adaptation_by_prefix": adaptation_summary,
        "cohort_checks": cohort_meta,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    readme = f'''# Selected 2D EKF uncertainty and adaptation diagnostics

This diagnostic uses the exact 45 confirmatory cohorts and patient splits from
`../README.md` (seeds 202701–202715 in No Predictive, Weak, and Moderate;
675 held-out patients total). It refits only Selected 2D using the already
frozen factual-validation settings. No DoFlow/other baselines are rerun and no
oracle outcomes are loaded. Diagnostic instrumentation reproduces all frozen
Selected 2D prediction arrays exactly.

## Figures

- `predictive_uncertainty_reliability.png`: predicted logit spread against
  observed factual logit RMSE in uncertainty bins.
- `predictive_interval_coverage.png`: observed coverage of nominal central
  intervals based on a Gaussian/logit-normal predictive approximation.
- `food_response_direction_adaptation.png`: median absolute posterior shift
  from each patient's prior, in prior-SD units, as factual observations accrue.
- `food_response_direction_uncertainty.png`: posterior/prior SD ratio for
  each of the five response directions per symptom head.

The calibration analysis scores each logged food's next GI/MH observation
before updating on that observation. It measures full one-step predictive
uncertainty, not just the patient-coefficient contribution; the latter is
reported separately in the row-level CSV. Coverage is an approximate model
diagnostic and does not establish calibrated uncertainty under distribution
shift. Direction labels are the model's five fixed catalog/PCA response
directions, not individual nutrients.

Detailed results and methodology: `report.json`;
transition-level factual diagnostics: `predictive_uncertainty_rows.csv`;
posterior paths: `posterior_direction_trajectories.csv`.
These are synthetic benchmark diagnostics, not clinical evidence.
'''
    (OUT / "README.md").write_text(readme)
    print(json.dumps({"output": str(OUT), "metrics_by_head": metrics,
                      "predictions_exact": report["frozen_prediction_reproduction"]["all_exact"]}, indent=2))


if __name__ == "__main__":
    main()
