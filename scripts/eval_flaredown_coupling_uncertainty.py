#!/usr/bin/env python
"""Eval-only bootstrap/permutation uncertainty for Flaredown coupling metrics."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from digest.data_sources import DEFAULT_FLAREDOWN_ROOT, load_flaredown_population_dataset
from digest.evaluation import (
    _ablate_gi_history,
    _ablate_mh_history,
    _burden,
    _explicit_coupling_ablated_model,
    _iter_evaluation_transitions,
    _predict_transition_risk,
    _regression_slope,
    _select_short_horizon_mh,
    _spearman,
    evaluate_model,
)
from digest.model import JointSymptomRiskModel, _transition_context
from digest.schemas import ContextFeatures, SymptomState


def _split_trajectories_by_patient_lists(
    trajectories: list,
    *,
    train_patients: list[str],
    validation_patients: list[str],
    test_patients: list[str],
) -> tuple[list, list, list]:
    by_patient = {trajectory.patient_id.split("::", 1)[-1]: trajectory for trajectory in trajectories}
    train = [by_patient[patient_id] for patient_id in train_patients if patient_id in by_patient]
    validation = [by_patient[patient_id] for patient_id in validation_patients if patient_id in by_patient]
    test = [by_patient[patient_id] for patient_id in test_patients if patient_id in by_patient]
    return train, validation, test


def _quantile(values: list[float], probability: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = probability * (len(ordered) - 1)
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _percentile_interval(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values) if values else 0.0,
        "lower_95": _quantile(values, 0.025),
        "upper_95": _quantile(values, 0.975),
    }


def _cross_domain_dependence_pairs(
    trajectories: list,
    model: JointSymptomRiskModel,
    *,
    adapt_patients: bool,
    direction: str,
) -> tuple[list[float], list[float], int]:
    predictions: list[float] = []
    observations: list[float] = []
    transition_count = 0
    for _trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
    ):
        transition_count += 1
        transition_context = ContextFeatures(values=_transition_context(previous, target))
        if direction == "mh_to_gi":
            if _burden(previous.symptoms.mh) <= 1e-12:
                continue
            base_risk = working_model.predict_next_risk(
                target.food,
                previous.symptoms,
                transition_context,
                history=history,
            )
            predicted_base_burden = _burden(base_risk.gi)
            observed_target_burden = _burden(target.symptoms.gi)
            observed_previous_burden = _burden(previous.symptoms.gi)
            ablated_previous = SymptomState(
                gi=dict(previous.symptoms.gi),
                mh={name: 0.0 for name in previous.symptoms.mh},
            )
            ablated_history = _ablate_mh_history(history)
        else:
            if _burden(previous.symptoms.gi) <= 1e-12:
                continue
            base_risk = working_model.predict_next_risk(
                target.food,
                previous.symptoms,
                transition_context,
                history=history,
            )
            target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
            previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
            predicted_short_horizon_mh = {
                symptom: base_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_base_burden = (
                base_risk.mh_burden
                if base_risk.mh_burden is not None
                else _burden(predicted_short_horizon_mh)
            )
            observed_target_burden = _burden(target_short_horizon_mh)
            observed_previous_burden = _burden(previous_short_horizon_mh)
            ablated_previous = SymptomState(
                gi={name: 0.0 for name in previous.symptoms.gi},
                mh=dict(previous.symptoms.mh),
            )
            ablated_history = _ablate_gi_history(history)
        ablated_risk = working_model.predict_next_risk(
            target.food,
            ablated_previous,
            transition_context,
            history=ablated_history,
        )
        if direction == "mh_to_gi":
            predicted_ablated_burden = _burden(ablated_risk.gi)
        else:
            ablated_short_horizon_mh = {
                symptom: ablated_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_ablated_burden = (
                ablated_risk.mh_burden
                if ablated_risk.mh_burden is not None
                else _burden(ablated_short_horizon_mh)
            )
        predictions.append(predicted_base_burden - predicted_ablated_burden)
        observations.append(observed_target_burden - observed_previous_burden)
    return predictions, observations, transition_count


def _explicit_coupling_pairs(
    trajectories: list,
    model: JointSymptomRiskModel,
    *,
    adapt_patients: bool,
    direction: str,
) -> tuple[list[float], list[float], int]:
    predictions: list[float] = []
    observations: list[float] = []
    transition_count = 0
    for _trajectory, previous, target, history, working_model in _iter_evaluation_transitions(
        trajectories,
        model,
        adapt_patients=adapt_patients,
    ):
        transition_count += 1
        if direction == "mh_to_gi":
            if _burden(previous.symptoms.mh) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history)
            predicted_base_burden = _burden(base_risk.gi)
            observed_target_burden = _burden(target.symptoms.gi)
            observed_previous_burden = _burden(previous.symptoms.gi)
        else:
            if _burden(previous.symptoms.gi) <= 1e-12:
                continue
            base_risk = _predict_transition_risk(working_model, previous, target, history)
            target_short_horizon_mh = _select_short_horizon_mh(target.symptoms.mh)
            previous_short_horizon_mh = _select_short_horizon_mh(previous.symptoms.mh)
            predicted_short_horizon_mh = {
                symptom: base_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_base_burden = (
                base_risk.mh_burden
                if base_risk.mh_burden is not None
                else _burden(predicted_short_horizon_mh)
            )
            observed_target_burden = _burden(target_short_horizon_mh)
            observed_previous_burden = _burden(previous_short_horizon_mh)

        ablated_model = _explicit_coupling_ablated_model(working_model, direction=direction)
        if ablated_model is None:
            continue
        ablated_risk = _predict_transition_risk(ablated_model, previous, target, history)
        if direction == "mh_to_gi":
            predicted_ablated_burden = _burden(ablated_risk.gi)
        else:
            ablated_short_horizon_mh = {
                symptom: ablated_risk.mh.get(symptom, 0.0)
                for symptom in target_short_horizon_mh
            }
            predicted_ablated_burden = (
                ablated_risk.mh_burden
                if ablated_risk.mh_burden is not None
                else _burden(ablated_short_horizon_mh)
            )
        predictions.append(predicted_base_burden - predicted_ablated_burden)
        observations.append(observed_target_burden - observed_previous_burden)
    return predictions, observations, transition_count


def _patient_coupling_pair_cache(
    trajectories: list,
    model: JointSymptomRiskModel,
    *,
    adapt_patients: bool,
) -> list[dict[str, Any]]:
    cache: list[dict[str, Any]] = []
    for trajectory in trajectories:
        explicit_gi_predictions, explicit_gi_observations, explicit_gi_transitions = _explicit_coupling_pairs(
            [trajectory],
            model,
            adapt_patients=adapt_patients,
            direction="gi_to_mh",
        )
        explicit_reverse_predictions, explicit_reverse_observations, explicit_reverse_transitions = _explicit_coupling_pairs(
            [trajectory],
            model,
            adapt_patients=adapt_patients,
            direction="mh_to_gi",
        )
        dependence_gi_predictions, dependence_gi_observations, dependence_gi_transitions = _cross_domain_dependence_pairs(
            [trajectory],
            model,
            adapt_patients=adapt_patients,
            direction="gi_to_mh",
        )
        dependence_reverse_predictions, dependence_reverse_observations, dependence_reverse_transitions = _cross_domain_dependence_pairs(
            [trajectory],
            model,
            adapt_patients=adapt_patients,
            direction="mh_to_gi",
        )
        cache.append(
            {
                "patient_id": trajectory.patient_id,
                "explicit_gi_to_mh": {
                    "predictions": explicit_gi_predictions,
                    "observations": explicit_gi_observations,
                    "transition_count": explicit_gi_transitions,
                },
                "explicit_mh_to_gi": {
                    "predictions": explicit_reverse_predictions,
                    "observations": explicit_reverse_observations,
                    "transition_count": explicit_reverse_transitions,
                },
                "cross_domain_dependence_gi_to_mh": {
                    "predictions": dependence_gi_predictions,
                    "observations": dependence_gi_observations,
                    "transition_count": dependence_gi_transitions,
                },
                "cross_domain_dependence_mh_to_gi": {
                    "predictions": dependence_reverse_predictions,
                    "observations": dependence_reverse_observations,
                    "transition_count": dependence_reverse_transitions,
                },
            }
        )
    return cache


def _flatten_cached_pairs(patient_cache: list[dict[str, Any]], direction: str) -> tuple[list[float], list[float], int]:
    predictions: list[float] = []
    observations: list[float] = []
    transition_count = 0
    for patient in patient_cache:
        pairs = patient[direction]
        predictions.extend(pairs["predictions"])
        observations.extend(pairs["observations"])
        transition_count += pairs["transition_count"]
    return predictions, observations, transition_count


def _permutation_report(
    predictions: list[float],
    observations: list[float],
    *,
    permutations: int,
    rng: Random,
) -> dict[str, Any]:
    observed_spearman = _spearman(predictions, observations) if len(predictions) >= 2 else 0.0
    observed_slope = _regression_slope(predictions, observations) if len(predictions) >= 2 else 0.0
    null_spearman: list[float] = []
    shuffled = list(observations)
    for _ in range(permutations):
        rng.shuffle(shuffled)
        null_spearman.append(_spearman(predictions, shuffled))
    two_sided = (1 + sum(abs(value) >= abs(observed_spearman) for value in null_spearman)) / (permutations + 1)
    greater = (1 + sum(value >= observed_spearman for value in null_spearman)) / (permutations + 1)
    return {
        "observed_spearman": observed_spearman,
        "observed_slope": observed_slope,
        "null_spearman": _percentile_interval(null_spearman),
        "empirical_p_two_sided": two_sided,
        "empirical_p_greater": greater,
    }


def _bootstrap_report(
    patient_cache: list[dict[str, Any]],
    *,
    resamples: int,
    rng: Random,
) -> dict[str, Any]:
    explicit_values: list[float] = []
    reverse_explicit_values: list[float] = []
    dependence_values: list[float] = []
    reverse_dependence_values: list[float] = []
    if not patient_cache:
        return {}
    for _ in range(resamples):
        sample = [patient_cache[rng.randrange(len(patient_cache))] for _ in range(len(patient_cache))]
        explicit_predictions, explicit_observations, _transition_count = _flatten_cached_pairs(sample, "explicit_gi_to_mh")
        reverse_explicit_predictions, reverse_explicit_observations, _reverse_transition_count = _flatten_cached_pairs(sample, "explicit_mh_to_gi")
        dependence_predictions, dependence_observations, _dependence_transition_count = _flatten_cached_pairs(sample, "cross_domain_dependence_gi_to_mh")
        reverse_dependence_predictions, reverse_dependence_observations, _reverse_dependence_transition_count = _flatten_cached_pairs(sample, "cross_domain_dependence_mh_to_gi")
        explicit_values.append(_spearman(explicit_predictions, explicit_observations) if len(explicit_predictions) >= 2 else 0.0)
        reverse_explicit_values.append(
            _spearman(reverse_explicit_predictions, reverse_explicit_observations) if len(reverse_explicit_predictions) >= 2 else 0.0
        )
        dependence_values.append(_spearman(dependence_predictions, dependence_observations) if len(dependence_predictions) >= 2 else 0.0)
        reverse_dependence_values.append(
            _spearman(reverse_dependence_predictions, reverse_dependence_observations) if len(reverse_dependence_predictions) >= 2 else 0.0
        )
    return {
        "explicit_coupling_spearman": _percentile_interval(explicit_values),
        "reverse_explicit_coupling_spearman": _percentile_interval(reverse_explicit_values),
        "cross_domain_dependence_spearman": _percentile_interval(dependence_values),
        "reverse_cross_domain_dependence_spearman": _percentile_interval(reverse_dependence_values),
        # Backward-compatible aliases: coupling now means explicit architectural coupling.
        "coupling_spearman": _percentile_interval(explicit_values),
        "reverse_coupling_spearman": _percentile_interval(reverse_explicit_values),
    }


def _summarize_run(
    run: dict[str, Any],
    *,
    trajectories: list,
    resamples: int,
    permutations: int,
    rng: Random,
    adapt_patients: bool,
    max_test_patients: int | None,
) -> dict[str, Any]:
    summary_path = Path(run["summary_path"])
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = dict(summary_payload.get("split_manifest", {}))
    train, validation, test = _split_trajectories_by_patient_lists(
        trajectories,
        train_patients=list(manifest.get("train_patients", [])),
        validation_patients=list(manifest.get("validation_patients", [])),
        test_patients=list(manifest.get("test_patients", [])),
    )
    if not train or not validation or not test:
        raise ValueError(f"Manifest in {summary_path} did not resolve to non-empty train/validation/test splits.")
    if max_test_patients is not None:
        test = test[:max_test_patients]

    print(f"Evaluating model_seed={run.get('model_seed')} on {len(test)} held-out patients...", flush=True)
    model = JointSymptomRiskModel.load(run["best_model_path"])
    observed = evaluate_model(test, model, adapt_patients=adapt_patients)
    patient_pair_cache = _patient_coupling_pair_cache(test, model, adapt_patients=adapt_patients)
    explicit_gi_to_mh_predictions, explicit_gi_to_mh_observations, explicit_transition_count = _flatten_cached_pairs(
        patient_pair_cache,
        "explicit_gi_to_mh",
    )
    explicit_mh_to_gi_predictions, explicit_mh_to_gi_observations, explicit_reverse_transition_count = _flatten_cached_pairs(
        patient_pair_cache,
        "explicit_mh_to_gi",
    )
    dependence_gi_to_mh_predictions, dependence_gi_to_mh_observations, dependence_transition_count = _flatten_cached_pairs(
        patient_pair_cache,
        "cross_domain_dependence_gi_to_mh",
    )
    dependence_mh_to_gi_predictions, dependence_mh_to_gi_observations, dependence_reverse_transition_count = _flatten_cached_pairs(
        patient_pair_cache,
        "cross_domain_dependence_mh_to_gi",
    )
    return {
        "model_seed": run.get("model_seed"),
        "model_path": str(run["best_model_path"]),
        "summary_path": str(summary_path),
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "observed_test": asdict(observed),
        "bootstrap": _bootstrap_report(
            patient_pair_cache,
            resamples=resamples,
            rng=rng,
        ),
        "permutation": {
            "explicit_gi_to_mh": {
                "transition_count": explicit_transition_count,
                "usable_transition_count": len(explicit_gi_to_mh_predictions),
                **_permutation_report(
                    explicit_gi_to_mh_predictions,
                    explicit_gi_to_mh_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
            "explicit_mh_to_gi": {
                "transition_count": explicit_reverse_transition_count,
                "usable_transition_count": len(explicit_mh_to_gi_predictions),
                **_permutation_report(
                    explicit_mh_to_gi_predictions,
                    explicit_mh_to_gi_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
            "cross_domain_dependence_gi_to_mh": {
                "transition_count": dependence_transition_count,
                "usable_transition_count": len(dependence_gi_to_mh_predictions),
                **_permutation_report(
                    dependence_gi_to_mh_predictions,
                    dependence_gi_to_mh_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
            "cross_domain_dependence_mh_to_gi": {
                "transition_count": dependence_reverse_transition_count,
                "usable_transition_count": len(dependence_mh_to_gi_predictions),
                **_permutation_report(
                    dependence_mh_to_gi_predictions,
                    dependence_mh_to_gi_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
            # Backward-compatible aliases.
            "gi_to_mh": {
                "transition_count": explicit_transition_count,
                "usable_transition_count": len(explicit_gi_to_mh_predictions),
                **_permutation_report(
                    explicit_gi_to_mh_predictions,
                    explicit_gi_to_mh_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
            "mh_to_gi": {
                "transition_count": explicit_reverse_transition_count,
                "usable_transition_count": len(explicit_mh_to_gi_predictions),
                **_permutation_report(
                    explicit_mh_to_gi_predictions,
                    explicit_mh_to_gi_observations,
                    permutations=permutations,
                    rng=rng,
                ),
            },
        },
    }


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {}
    return {
        "n_runs": len(runs),
        "mean_observed_explicit_coupling_spearman": mean(run["observed_test"]["explicit_coupling_spearman"] for run in runs),
        "mean_observed_reverse_explicit_coupling_spearman": mean(
            run["observed_test"]["reverse_explicit_coupling_spearman"] for run in runs
        ),
        "mean_observed_cross_domain_dependence_spearman": mean(
            run["observed_test"]["cross_domain_dependence_spearman"] for run in runs
        ),
        "mean_observed_reverse_cross_domain_dependence_spearman": mean(
            run["observed_test"]["reverse_cross_domain_dependence_spearman"] for run in runs
        ),
        "mean_observed_coupling_spearman": mean(run["observed_test"]["coupling_spearman"] for run in runs),
        "mean_observed_reverse_coupling_spearman": mean(run["observed_test"]["reverse_coupling_spearman"] for run in runs),
        "mean_observed_gi_auc": mean(run["observed_test"]["gi_auc"] for run in runs),
        "mean_observed_mh_auc": mean(run["observed_test"]["mh_auc"] for run in runs),
        "mean_bootstrap_explicit_coupling_spearman_lower_95": mean(
            run["bootstrap"]["explicit_coupling_spearman"]["lower_95"] for run in runs
        ),
        "mean_bootstrap_explicit_coupling_spearman_upper_95": mean(
            run["bootstrap"]["explicit_coupling_spearman"]["upper_95"] for run in runs
        ),
        "mean_bootstrap_cross_domain_dependence_spearman_lower_95": mean(
            run["bootstrap"]["cross_domain_dependence_spearman"]["lower_95"] for run in runs
        ),
        "mean_bootstrap_cross_domain_dependence_spearman_upper_95": mean(
            run["bootstrap"]["cross_domain_dependence_spearman"]["upper_95"] for run in runs
        ),
        "mean_permutation_explicit_gi_to_mh_p_two_sided": mean(
            run["permutation"]["explicit_gi_to_mh"]["empirical_p_two_sided"] for run in runs
        ),
        "mean_permutation_explicit_gi_to_mh_p_greater": mean(
            run["permutation"]["explicit_gi_to_mh"]["empirical_p_greater"] for run in runs
        ),
        "mean_permutation_cross_domain_dependence_gi_to_mh_p_two_sided": mean(
            run["permutation"]["cross_domain_dependence_gi_to_mh"]["empirical_p_two_sided"] for run in runs
        ),
        "mean_permutation_cross_domain_dependence_gi_to_mh_p_greater": mean(
            run["permutation"]["cross_domain_dependence_gi_to_mh"]["empirical_p_greater"] for run in runs
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", required=True, help="Flaredown suite directory containing multi_seed_summary.json.")
    parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT), help="Path to FlareDown.csv.")
    parser.add_argument("--output", default=None, help="Output JSON path. Defaults inside --suite-dir.")
    parser.add_argument("--resamples", type=int, default=500, help="Patient-level bootstrap resamples.")
    parser.add_argument("--permutations", type=int, default=1000, help="Transition-level permutation null samples.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for bootstrap/permutation.")
    parser.add_argument("--model-seeds", default=None, help="Optional comma-separated seed filter, for example 0,2.")
    parser.add_argument(
        "--max-test-patients",
        type=int,
        default=None,
        help="Optional cap for quick smoke tests. Omit for claim-quality full held-out evaluation.",
    )
    parser.add_argument("--no-adapt-patients", action="store_true", help="Disable patient adaptation during evaluation.")
    args = parser.parse_args(argv)

    suite_dir = Path(args.suite_dir)
    suite_summary_path = suite_dir / "multi_seed_summary.json"
    suite_summary = json.loads(suite_summary_path.read_text(encoding="utf-8"))
    output_path = Path(args.output) if args.output else suite_dir / "coupling_bootstrap_permutation.json"
    rng = Random(args.seed)

    trajectories = load_flaredown_population_dataset(args.flaredown_root, min_observations=2)
    selected_seeds = None
    if args.model_seeds:
        selected_seeds = {int(seed.strip()) for seed in args.model_seeds.split(",") if seed.strip()}
    suite_runs = [
        run
        for run in suite_summary.get("runs", [])
        if selected_seeds is None or int(run.get("model_seed")) in selected_seeds
    ]
    run_reports = [
        _summarize_run(
            run,
            trajectories=trajectories,
            resamples=args.resamples,
            permutations=args.permutations,
            rng=rng,
            adapt_patients=not args.no_adapt_patients,
            max_test_patients=args.max_test_patients,
        )
        for run in suite_runs
    ]
    payload = {
        "suite_dir": str(suite_dir),
        "suite_summary_path": str(suite_summary_path),
        "flaredown_root": str(Path(args.flaredown_root).expanduser()),
        "resamples": args.resamples,
        "permutations": args.permutations,
        "seed": args.seed,
        "model_seed_filter": sorted(selected_seeds) if selected_seeds is not None else None,
        "max_test_patients": args.max_test_patients,
        "adapt_patients": not args.no_adapt_patients,
        "metric_note": (
            "Bootstrap resamples held-out test patients. The permutation null shuffles observed "
            "burden deltas across usable held-out transitions while keeping model predictions fixed. "
            "Explicit coupling ablates only learned cross-domain coupling terms; cross-domain "
            "dependence ablates all previous-domain symptom/history signal."
        ),
        "aggregate": _aggregate_runs(run_reports),
        "runs": run_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(output_path)


if __name__ == "__main__":
    main()
