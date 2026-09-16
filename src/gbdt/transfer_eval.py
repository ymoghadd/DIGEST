from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from .data_sources import (
    DEFAULT_FLAREDOWN_ROOT,
    DEFAULT_IBS_MULTI_OMICS_ROOT,
    extract_ibs_multi_omics_patient_ids,
    load_flaredown_population_dataset,
    write_ibs_multi_omics_split_manifest,
)
from .evaluation import ablate_joint_model, benchmark_significance, bootstrap_evaluate_model, compare_models
from .baselines import make_proposal_baselines
from .llm_client import FrozenHuggingFaceRecommendationClient
from .model import JointSymptomRiskModel
from .transfer import (
    fine_tune_transfer_model,
    load_flaredown_transfer_split,
    load_ibs_transfer_split,
    train_transfer_model_from_scratch,
)


def _transition_applicability_diagnostics(trajectories: list, model: JointSymptomRiskModel) -> dict[str, int]:
    temporal_proxy_eligible = 0
    pathway_active = 0
    transition_count = 0
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        for previous, current in zip(ordered, ordered[1:], strict=False):
            del current
            transition_count += 1
            if previous.context.values.get("cohort_ai4fooddb_temporal", 0.0) >= 0.5:
                temporal_proxy_eligible += 1
            families = model.knowledge_graph.family_exposures(previous.food)
            if model.knowledge_graph.pathway_activations_from_families(families):
                pathway_active += 1
    return {
        "transition_count": transition_count,
        "temporal_proxy_eligible_transitions": temporal_proxy_eligible,
        "pathway_active_transitions": pathway_active,
    }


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


def _coupling_delta_report(proposed: dict[str, float], baseline: dict[str, float]) -> dict[str, object]:
    delta = {
        "coupling_spearman": float(proposed.get("coupling_spearman", 0.0)) - float(baseline.get("coupling_spearman", 0.0)),
        "coupling_slope": float(proposed.get("coupling_slope", 0.0)) - float(baseline.get("coupling_slope", 0.0)),
        "direct_gi_to_mh_coupling_spearman": float(proposed.get("direct_gi_to_mh_coupling_spearman", 0.0)) - float(baseline.get("direct_gi_to_mh_coupling_spearman", 0.0)),
        "mediated_gi_to_mh_coupling_spearman": float(proposed.get("mediated_gi_to_mh_coupling_spearman", 0.0)) - float(baseline.get("mediated_gi_to_mh_coupling_spearman", 0.0)),
        "combined_explicit_gi_to_mh_coupling_spearman": float(proposed.get("combined_explicit_gi_to_mh_coupling_spearman", 0.0)) - float(baseline.get("combined_explicit_gi_to_mh_coupling_spearman", 0.0)),
        "gi_auc": float(proposed.get("gi_auc", 0.0)) - float(baseline.get("gi_auc", 0.0)),
        "mh_auc": float(proposed.get("mh_auc", 0.0)) - float(baseline.get("mh_auc", 0.0)),
        "gi_brier": float(proposed.get("gi_brier", 0.0)) - float(baseline.get("gi_brier", 0.0)),
        "mh_brier": float(proposed.get("mh_brier", 0.0)) - float(baseline.get("mh_brier", 0.0)),
    }
    verdict = {
        "coupling_improved": delta["coupling_spearman"] > 0.0,
        "gi_prediction_not_hurt": delta["gi_auc"] >= 0.0 and delta["gi_brier"] <= 0.0,
        "mh_prediction_not_hurt": delta["mh_auc"] >= 0.0 and delta["mh_brier"] <= 0.0,
    }
    verdict["overall_pass"] = (
        verdict["coupling_improved"] and verdict["gi_prediction_not_hurt"] and verdict["mh_prediction_not_hurt"]
    )
    return {"delta_vs_no_coupling": delta, "verdict": verdict}


def _load_flaredown_manifest_from_summary(path: str | Path) -> dict[str, object]:
    summary_payload = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = dict(summary_payload.get("split_manifest", {}))
    if not manifest:
        raise ValueError(f"The supplied FlareDown summary at {path} does not contain split_manifest.")
    return manifest


def _coupling_evaluation_kwargs_from_summary(summary_payload: dict[str, object]) -> dict[str, object]:
    checkpoint_selection = dict(summary_payload.get("checkpoint_selection", {}))
    return {
        "coupling_target_mode": str(checkpoint_selection.get("coupling_target_mode", "one_step_delta")),
        "coupling_horizon": int(checkpoint_selection.get("coupling_horizon", 2)),
        "coupling_deadzone": float(checkpoint_selection.get("coupling_deadzone", 0.05)),
        "coupling_baseline_mode": str(checkpoint_selection.get("coupling_baseline_mode", "current")),
    }


def audit_split(
    *,
    split_manifest_path: str | Path,
    output_path: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
) -> Path:
    all_patient_ids = set(extract_ibs_multi_omics_patient_ids(ibs_root))
    train, validation, test, manifest, trajectories = load_ibs_transfer_split(split_manifest_path, ibs_root=ibs_root)
    manifest_ids = set(manifest.get("patient_ids", []))
    loaded_ids = {trajectory.patient_id.split("::", 1)[-1] for trajectory in trajectories}
    split_loaded_ids = {
        "train": [trajectory.patient_id.split("::", 1)[-1] for trajectory in train],
        "validation": [trajectory.patient_id.split("::", 1)[-1] for trajectory in validation],
        "test": [trajectory.patient_id.split("::", 1)[-1] for trajectory in test],
    }
    payload = {
        "all_extracted_patient_ids": sorted(all_patient_ids),
        "manifest_patient_ids": sorted(manifest_ids),
        "loaded_trajectory_patient_ids": sorted(loaded_ids),
        "dropped_manifest_patients": sorted(manifest_ids - loaded_ids),
        "loaded_without_manifest": sorted(loaded_ids - manifest_ids),
        "split_loaded_ids": split_loaded_ids,
        "counts": {
            "extracted_patients": len(all_patient_ids),
            "manifest_patients": len(manifest_ids),
            "loaded_trajectory_patients": len(loaded_ids),
            "dropped_manifest_patients": len(manifest_ids - loaded_ids),
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def bootstrap_transfer_metrics(
    *,
    model_path: str | Path,
    split_manifest_path: str | Path,
    output_path: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    resamples: int = 200,
    seed: int = 0,
) -> Path:
    _train, _validation, test, _manifest, _trajectories = load_ibs_transfer_split(split_manifest_path, ibs_root=ibs_root)
    model = JointSymptomRiskModel.load(model_path)
    intervals = bootstrap_evaluate_model(test, model, method_name="ibs_test", resamples=resamples, seed=seed)
    payload = {name: asdict(interval) for name, interval in intervals.items()}
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def run_transfer_suite(
    *,
    pretrained_model_path: str | Path,
    output_dir: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    seeds: list[int],
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    for seed in seeds:
        manifest_path = write_ibs_multi_omics_split_manifest(
            output / f"patient_split_seed_{seed}.json",
            root_dir=ibs_root,
            train_ratio=0.7,
            validation_ratio=0.15,
            seed=seed,
        )
        fine_tuned = fine_tune_transfer_model(
            pretrained_model_path=pretrained_model_path,
            split_manifest_path=manifest_path,
            output_dir=output / f"seed_{seed}" / "finetuned",
            ibs_root=ibs_root,
            epochs=epochs,
            learning_rate=learning_rate,
            prior_strength=prior_strength,
            l1_cross_domain=l1_cross_domain,
            llm_client=llm_client,
            max_report_patients=max_report_patients,
            llm_preference_weight=llm_preference_weight,
            llm_top_k=llm_top_k,
            llm_preference_refresh_epochs=llm_preference_refresh_epochs,
            llm_preference_lr_scale=llm_preference_lr_scale,
            llm_max_preference_transitions=llm_max_preference_transitions,
        )
        scratch = train_transfer_model_from_scratch(
            pretrained_model_path=pretrained_model_path,
            split_manifest_path=manifest_path,
            output_dir=output / f"seed_{seed}" / "scratch",
            ibs_root=ibs_root,
            epochs=epochs,
            learning_rate=learning_rate,
            prior_strength=prior_strength,
            l1_cross_domain=l1_cross_domain,
            llm_client=llm_client,
            max_report_patients=max_report_patients,
            llm_preference_weight=llm_preference_weight,
            llm_top_k=llm_top_k,
            llm_preference_refresh_epochs=llm_preference_refresh_epochs,
            llm_preference_lr_scale=llm_preference_lr_scale,
            llm_max_preference_transitions=llm_max_preference_transitions,
        )
        finetuned_test = fine_tuned.evaluation["test"]
        scratch_test = scratch.evaluation["test"]
        runs.append(
            {
                "seed": seed,
                "manifest_path": str(manifest_path),
                "finetuned_summary_path": str(fine_tuned.summary_path),
                "scratch_summary_path": str(scratch.summary_path),
                "finetuned_recommendation_report": str(fine_tuned.recommendation_report),
                "scratch_recommendation_report": str(scratch.recommendation_report),
                "finetuned_test": asdict(finetuned_test),
                "scratch_test": asdict(scratch_test),
                "test_metric_delta": {
                    "mh_auc": finetuned_test.mh_auc - scratch_test.mh_auc,
                    "mh_pr": finetuned_test.mh_pr - scratch_test.mh_pr,
                    "coupling_spearman": finetuned_test.coupling_spearman - scratch_test.coupling_spearman,
                    "coupling_slope": finetuned_test.coupling_slope - scratch_test.coupling_slope,
                },
            }
        )
    aggregate = {
        "n_runs": len(runs),
        "mean_finetuned_test_mh_auc": mean(run["finetuned_test"]["mh_auc"] for run in runs),
        "mean_scratch_test_mh_auc": mean(run["scratch_test"]["mh_auc"] for run in runs),
        "mean_finetuned_test_coupling_spearman": mean(run["finetuned_test"]["coupling_spearman"] for run in runs),
        "mean_scratch_test_coupling_spearman": mean(run["scratch_test"]["coupling_spearman"] for run in runs),
        "mean_delta_mh_auc": mean(run["test_metric_delta"]["mh_auc"] for run in runs),
        "mean_delta_coupling_spearman": mean(run["test_metric_delta"]["coupling_spearman"] for run in runs),
    }
    payload = {"seeds": seeds, "runs": runs, "aggregate": aggregate}
    summary_path = output / "suite_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return summary_path


def compare_transfer_models(
    *,
    model_path: str | Path,
    split_manifest_path: str | Path,
    output_path: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    scratch_model_path: str | Path | None = None,
    include_ablations: bool = True,
    include_baselines: bool = True,
    adapt_patients: bool = False,
) -> Path:
    train, validation, test, manifest, _trajectories = load_ibs_transfer_split(split_manifest_path, ibs_root=ibs_root)
    proposed_model = JointSymptomRiskModel.load(model_path)
    significance_cache: dict[tuple[int, bool], dict[str, list[float]]] = {}

    payload: dict[str, object] = {
        "model_path": str(model_path),
        "scratch_model_path": str(scratch_model_path) if scratch_model_path else None,
        "split_manifest_path": str(split_manifest_path),
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "loaded_manifest_counts": {
            "train_patients": len(manifest.get("train_patients", [])),
            "validation_patients": len(manifest.get("validation_patients", [])),
            "test_patients": len(manifest.get("test_patients", [])),
        },
        "diagnostics": _transition_applicability_diagnostics(test, proposed_model),
        "proposed_test": asdict(compare_models(test, {"proposed": proposed_model}, adapt_patients=adapt_patients)["proposed"]),
    }

    comparisons: dict[str, object] = {}
    significance: dict[str, object] = {}

    if scratch_model_path is not None:
        scratch_model = JointSymptomRiskModel.load(scratch_model_path)
        scratch_summary = compare_models(test, {"scratch": scratch_model}, adapt_patients=adapt_patients)["scratch"]
        comparisons["scratch"] = asdict(scratch_summary)
        significance["scratch_vs_proposed"] = {
            metric: asdict(
                benchmark_significance(
                    test,
                    proposed_model,
                    scratch_model,
                    metric=metric,
                    adapt_patients=adapt_patients,
                    score_cache=significance_cache,
                )
            )
            for metric in ("gi_brier", "mh_brier", "mh_short_horizon_burden_mae", "coupling_spearman")
        }

    if include_ablations:
        ablation_models = {
            "no_gba_coupling": ablate_joint_model(proposed_model, no_gba_coupling=True),
            "no_temporal_dependencies": ablate_joint_model(proposed_model, no_temporal_dependencies=True),
            "no_pathway_features": ablate_joint_model(proposed_model, no_pathway_features=True),
            "no_symptom_history": ablate_joint_model(proposed_model, no_symptom_history=True),
            "no_context_variables": ablate_joint_model(proposed_model, no_context_variables=True),
            "no_cohort_offsets": ablate_joint_model(proposed_model, no_cohort_offsets=True),
            "no_temporal_proxy": ablate_joint_model(proposed_model, no_temporal_proxy=True),
            "no_warmup_or_engineered_coupling": ablate_joint_model(proposed_model, no_warmup_or_engineered_coupling=True),
            "gi_only": ablate_joint_model(proposed_model, gi_only=True),
            "mh_only": ablate_joint_model(proposed_model, mh_only=True),
        }
        ablations = compare_models(test, ablation_models, adapt_patients=adapt_patients)
        comparisons["ablations"] = {name: asdict(summary) for name, summary in ablations.items()}
        significance["ablations_vs_proposed"] = {
            name: {
                metric: asdict(
                    benchmark_significance(
                        test,
                        proposed_model,
                        ablated_model,
                        metric=metric,
                        adapt_patients=adapt_patients,
                        score_cache=significance_cache,
                    )
                )
                for metric in ("gi_brier", "mh_brier", "mh_short_horizon_burden_mae", "coupling_spearman")
            }
            for name, ablated_model in ablation_models.items()
        }

    if include_baselines:
        baselines = make_proposal_baselines(train, proposed_model.knowledge_graph)
        baseline_summaries = compare_models(test, baselines, adapt_patients=adapt_patients)
        comparisons["baselines"] = {name: asdict(summary) for name, summary in baseline_summaries.items()}
        significance["baselines_vs_proposed"] = {
            name: {
                metric: asdict(
                    benchmark_significance(
                        test,
                        proposed_model,
                        baseline_model,
                        metric=metric,
                        adapt_patients=adapt_patients,
                        score_cache=significance_cache,
                    )
                )
                for metric in ("gi_brier", "mh_brier", "mh_short_horizon_burden_mae", "coupling_spearman")
            }
            for name, baseline_model in baselines.items()
        }

    payload["comparisons"] = comparisons
    payload["significance"] = significance
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def compare_flaredown_model(
    *,
    model_path: str | Path,
    output_path: str | Path,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    split_manifest_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    adapt_patients: bool = False,
) -> Path:
    summary_payload: dict[str, object] = {}
    if split_manifest_path is not None:
        manifest = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    elif summary_path is not None:
        summary_payload = json.loads(Path(summary_path).read_text(encoding="utf-8"))
        manifest = dict(summary_payload.get("split_manifest", {}))
        if not manifest:
            raise ValueError("The supplied FlareDown summary does not contain split_manifest.")
    else:
        raise ValueError("Provide either split_manifest_path or summary_path for FlareDown comparison.")

    trajectories = load_flaredown_population_dataset(flaredown_root, min_observations=2)
    train, validation, test = _split_trajectories_by_patient_lists(
        trajectories,
        train_patients=list(manifest.get("train_patients", [])),
        validation_patients=list(manifest.get("validation_patients", [])),
        test_patients=list(manifest.get("test_patients", [])),
    )
    if not train or not validation or not test:
        raise ValueError("FlareDown manifest did not resolve to non-empty train/validation/test sets.")

    print(
        "Evaluating FlareDown model "
        f"{Path(model_path).name} on {len(test)} held-out patients "
        f"(patient adaptation: {'on' if adapt_patients else 'off'})"
    )
    proposed_model = JointSymptomRiskModel.load(model_path)
    significance_cache: dict[tuple[int, bool], dict[str, list[float]]] = {}
    coupling_evaluation_kwargs = _coupling_evaluation_kwargs_from_summary(summary_payload)
    print("  evaluating proposed model")
    proposed_summary = asdict(
        compare_models(
            test,
            {"proposed": proposed_model},
            adapt_patients=adapt_patients,
            **coupling_evaluation_kwargs,
        )["proposed"]
    )
    ablation_models = {
        "no_gba_coupling": ablate_joint_model(proposed_model, no_gba_coupling=True),
        "no_temporal_dependencies": ablate_joint_model(proposed_model, no_temporal_dependencies=True),
        "no_pathway_features": ablate_joint_model(proposed_model, no_pathway_features=True),
        "no_symptom_history": ablate_joint_model(proposed_model, no_symptom_history=True),
        "no_context_variables": ablate_joint_model(proposed_model, no_context_variables=True),
        "no_cohort_offsets": ablate_joint_model(proposed_model, no_cohort_offsets=True),
        "no_temporal_proxy": ablate_joint_model(proposed_model, no_temporal_proxy=True),
        "no_warmup_or_engineered_coupling": ablate_joint_model(proposed_model, no_warmup_or_engineered_coupling=True),
        "gi_only": ablate_joint_model(proposed_model, gi_only=True),
        "mh_only": ablate_joint_model(proposed_model, mh_only=True),
    }
    print(f"  evaluating {len(ablation_models)} ablations")
    ablation_summaries: dict[str, dict[str, object]] = {}
    for name, model in ablation_models.items():
        print(f"    ablation {name}")
        ablation_summaries[name] = asdict(
            compare_models(
                test,
                {name: model},
                adapt_patients=adapt_patients,
                **coupling_evaluation_kwargs,
            )[name]
        )
    no_coupling_summary = ablation_summaries["no_warmup_or_engineered_coupling"]
    no_cohort_offsets_summary = ablation_summaries["no_cohort_offsets"]

    print("  computing significance against proposed model")
    ablation_significance: dict[str, dict[str, object]] = {}
    for name, ablated_model in ablation_models.items():
        print(f"    significance {name}")
        ablation_significance[name] = {
            metric: asdict(
                benchmark_significance(
                    test,
                    proposed_model,
                    ablated_model,
                    metric=metric,
                    adapt_patients=adapt_patients,
                    score_cache=significance_cache,
                )
            )
            for metric in ("gi_brier", "mh_brier", "mh_short_horizon_burden_mae", "coupling_spearman")
        }

    payload: dict[str, object] = {
        "model_path": str(model_path),
        "summary_path": str(summary_path) if summary_path is not None else None,
        "split_manifest_path": str(split_manifest_path) if split_manifest_path is not None else None,
        "dataset_root": str(Path(flaredown_root).expanduser()),
        "target_cohort": "flaredown",
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "loaded_manifest_counts": {
            "train_patients": len(manifest.get("train_patients", [])),
            "validation_patients": len(manifest.get("validation_patients", [])),
            "test_patients": len(manifest.get("test_patients", [])),
        },
        "diagnostics": _transition_applicability_diagnostics(test, proposed_model),
        "proposed_test": proposed_summary,
        "comparisons": {
            "no_warmup_or_engineered_coupling": no_coupling_summary,
            "no_cohort_offsets": no_cohort_offsets_summary,
            "ablations": ablation_summaries,
        },
        "significance": {
            "ablations_vs_proposed": ablation_significance,
        },
    }
    payload["significance"]["no_coupling_vs_proposed"] = payload["significance"]["ablations_vs_proposed"][
        "no_warmup_or_engineered_coupling"
    ]
    payload["significance"]["no_cohort_offsets_vs_proposed"] = payload["significance"]["ablations_vs_proposed"][
        "no_cohort_offsets"
    ]
    payload.update(_coupling_delta_report(proposed_summary, no_coupling_summary))
    payload["delta_vs_no_cohort_offsets"] = {
        "coupling_spearman": float(proposed_summary.get("coupling_spearman", 0.0))
        - float(no_cohort_offsets_summary.get("coupling_spearman", 0.0)),
        "coupling_slope": float(proposed_summary.get("coupling_slope", 0.0))
        - float(no_cohort_offsets_summary.get("coupling_slope", 0.0)),
        "gi_auc": float(proposed_summary.get("gi_auc", 0.0)) - float(no_cohort_offsets_summary.get("gi_auc", 0.0)),
        "mh_auc": float(proposed_summary.get("mh_auc", 0.0)) - float(no_cohort_offsets_summary.get("mh_auc", 0.0)),
        "gi_brier": float(proposed_summary.get("gi_brier", 0.0))
        - float(no_cohort_offsets_summary.get("gi_brier", 0.0)),
        "mh_brier": float(proposed_summary.get("mh_brier", 0.0))
        - float(no_cohort_offsets_summary.get("mh_brier", 0.0)),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def compare_flaredown_trained_models(
    *,
    coupled_model_path: str | Path,
    no_coupling_model_path: str | Path,
    coupled_summary_path: str | Path,
    no_coupling_summary_path: str | Path,
    output_path: str | Path,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
) -> Path:
    coupled_manifest = _load_flaredown_manifest_from_summary(coupled_summary_path)
    no_coupling_manifest = _load_flaredown_manifest_from_summary(no_coupling_summary_path)
    if (
        coupled_manifest.get("train_patients") != no_coupling_manifest.get("train_patients")
        or coupled_manifest.get("validation_patients") != no_coupling_manifest.get("validation_patients")
        or coupled_manifest.get("test_patients") != no_coupling_manifest.get("test_patients")
    ):
        raise ValueError("Coupled and no-coupling FlareDown runs must use the same patient split.")

    trajectories = load_flaredown_population_dataset(flaredown_root, min_observations=2)
    train, validation, test = _split_trajectories_by_patient_lists(
        trajectories,
        train_patients=list(coupled_manifest.get("train_patients", [])),
        validation_patients=list(coupled_manifest.get("validation_patients", [])),
        test_patients=list(coupled_manifest.get("test_patients", [])),
    )
    if not train or not validation or not test:
        raise ValueError("FlareDown manifest did not resolve to non-empty train/validation/test sets.")

    coupled_model = JointSymptomRiskModel.load(coupled_model_path)
    no_coupling_model = JointSymptomRiskModel.load(no_coupling_model_path)
    significance_cache: dict[tuple[int, bool], dict[str, list[float]]] = {}
    coupled_summary = asdict(compare_models(test, {"coupled": coupled_model})["coupled"])
    no_coupling_summary = asdict(compare_models(test, {"no_coupling": no_coupling_model})["no_coupling"])

    payload: dict[str, object] = {
        "target_cohort": "flaredown",
        "dataset_root": str(Path(flaredown_root).expanduser()),
        "coupled_model_path": str(coupled_model_path),
        "no_coupling_model_path": str(no_coupling_model_path),
        "coupled_summary_path": str(coupled_summary_path),
        "no_coupling_summary_path": str(no_coupling_summary_path),
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "coupled_test": coupled_summary,
        "no_coupling_test": no_coupling_summary,
        "significance": {
            "no_coupling_vs_coupled": {
                metric: asdict(
                    benchmark_significance(
                        test,
                        coupled_model,
                        no_coupling_model,
                        metric=metric,
                        score_cache=significance_cache,
                    )
                )
                for metric in ("gi_brier", "mh_brier", "mh_short_horizon_burden_mae", "coupling_spearman")
            }
        },
    }
    payload.update(_coupling_delta_report(coupled_summary, no_coupling_summary))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def compare_flaredown_suite(
    *,
    suite_dir: str | Path,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    force: bool = False,
    adapt_patients: bool = False,
) -> Path:
    suite_path = Path(suite_dir)
    suite_summary = json.loads((suite_path / "multi_seed_summary.json").read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = []
    suite_runs = suite_summary.get("runs", [])
    total_runs = len(suite_runs)
    for index, run in enumerate(suite_runs, start=1):
        model_seed = int(run["model_seed"])
        compare_path = suite_path / f"model_seed_{model_seed}" / "compare_no_coupling.json"
        print(
            f"[FlareDown compare {index}/{total_runs}] "
            f"seed={model_seed} output={compare_path}"
        )
        if force or not compare_path.exists():
            print(
                f"  generating per-seed comparison "
                f"(patient adaptation: {'on' if adapt_patients else 'off'})"
            )
            compare_flaredown_model(
                model_path=run["best_model_path"],
                summary_path=run["summary_path"],
                flaredown_root=flaredown_root,
                output_path=compare_path,
                adapt_patients=adapt_patients,
            )
        else:
            print("  reusing existing compare_no_coupling.json")
        payload = json.loads(compare_path.read_text(encoding="utf-8"))
        runs.append(
            {
                "model_seed": model_seed,
                "compare_path": str(compare_path),
                "proposed_test": payload["proposed_test"],
                "no_warmup_or_engineered_coupling": payload["comparisons"]["no_warmup_or_engineered_coupling"],
                "no_cohort_offsets": payload["comparisons"].get("no_cohort_offsets"),
                "delta_vs_no_coupling": payload["delta_vs_no_coupling"],
                "delta_vs_no_cohort_offsets": payload.get("delta_vs_no_cohort_offsets"),
                "verdict": payload["verdict"],
            }
        )

    aggregate = {
        "n_runs": len(runs),
        "mean_proposed_coupling_spearman": mean(run["proposed_test"]["coupling_spearman"] for run in runs),
        "mean_proposed_direct_gi_to_mh_coupling_spearman": mean(
            run["proposed_test"].get("direct_gi_to_mh_coupling_spearman", 0.0) for run in runs
        ),
        "mean_proposed_mediated_gi_to_mh_coupling_spearman": mean(
            run["proposed_test"].get("mediated_gi_to_mh_coupling_spearman", 0.0) for run in runs
        ),
        "mean_proposed_combined_explicit_gi_to_mh_coupling_spearman": mean(
            run["proposed_test"].get("combined_explicit_gi_to_mh_coupling_spearman", 0.0) for run in runs
        ),
        "mean_proposed_reverse_coupling_spearman": mean(
            run["proposed_test"].get("reverse_coupling_spearman", 0.0) for run in runs
        ),
        "mean_no_coupling_coupling_spearman": mean(
            run["no_warmup_or_engineered_coupling"]["coupling_spearman"] for run in runs
        ),
        "mean_no_coupling_reverse_coupling_spearman": mean(
            run["no_warmup_or_engineered_coupling"].get("reverse_coupling_spearman", 0.0) for run in runs
        ),
        "mean_delta_coupling_spearman": mean(run["delta_vs_no_coupling"]["coupling_spearman"] for run in runs),
        "mean_delta_gi_auc": mean(run["delta_vs_no_coupling"]["gi_auc"] for run in runs),
        "mean_delta_mh_auc": mean(run["delta_vs_no_coupling"]["mh_auc"] for run in runs),
        "mean_delta_gi_brier": mean(run["delta_vs_no_coupling"]["gi_brier"] for run in runs),
        "mean_delta_mh_brier": mean(run["delta_vs_no_coupling"]["mh_brier"] for run in runs),
        "mean_delta_vs_no_cohort_offsets_coupling_spearman": mean(
            run["delta_vs_no_cohort_offsets"]["coupling_spearman"]
            for run in runs
            if run.get("delta_vs_no_cohort_offsets") is not None
        ),
        "mean_delta_vs_no_cohort_offsets_gi_auc": mean(
            run["delta_vs_no_cohort_offsets"]["gi_auc"]
            for run in runs
            if run.get("delta_vs_no_cohort_offsets") is not None
        ),
        "mean_delta_vs_no_cohort_offsets_mh_auc": mean(
            run["delta_vs_no_cohort_offsets"]["mh_auc"]
            for run in runs
            if run.get("delta_vs_no_cohort_offsets") is not None
        ),
        "n_overall_pass": sum(1 for run in runs if run["verdict"]["overall_pass"]),
    }
    output = suite_path / "compare_no_coupling_suite_summary.json"
    output.write_text(
        json.dumps(
            {
                "suite_dir": str(suite_path),
                "target_cohort": "flaredown",
                "aggregate": aggregate,
                "runs": runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


def compare_transfer_suite(
    *,
    suite_dir: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    force: bool = False,
    adapt_patients: bool = False,
) -> Path:
    suite_path = Path(suite_dir)
    suite_summary = json.loads((suite_path / "suite_summary.json").read_text(encoding="utf-8"))
    seed_payloads: list[dict[str, Any]] = []
    missing_runs: list[int] = []
    for run in suite_summary.get("runs", []):
        seed = int(run["seed"])
        compare_path = suite_path / f"seed_{seed}" / "compare.json"
        if force or not compare_path.exists():
            compare_transfer_models(
                model_path=run["finetuned_summary_path"].replace("summary.json", "best_model.json"),
                scratch_model_path=run["scratch_summary_path"].replace("summary.json", "best_model.json"),
                split_manifest_path=run["manifest_path"],
                ibs_root=ibs_root,
                output_path=compare_path,
                adapt_patients=adapt_patients,
            )
        if compare_path.exists():
            seed_payload = json.loads(compare_path.read_text(encoding="utf-8"))
            seed_payloads.append({"seed": seed, "compare_path": str(compare_path), "payload": seed_payload})
        else:
            missing_runs.append(seed)

    aggregate: dict[str, Any] = {
        "n_completed": len(seed_payloads),
        "missing_compare_runs": missing_runs,
    }
    if seed_payloads:
        aggregate.update(
            {
                "mean_proposed_mh_auc": mean(item["payload"]["proposed_test"]["mh_auc"] for item in seed_payloads),
                "mean_proposed_coupling_spearman": mean(
                    item["payload"]["proposed_test"]["coupling_spearman"] for item in seed_payloads
                ),
                "mean_proposed_direct_gi_to_mh_coupling_spearman": mean(
                    item["payload"]["proposed_test"].get("direct_gi_to_mh_coupling_spearman", 0.0)
                    for item in seed_payloads
                ),
                "mean_proposed_mediated_gi_to_mh_coupling_spearman": mean(
                    item["payload"]["proposed_test"].get("mediated_gi_to_mh_coupling_spearman", 0.0)
                    for item in seed_payloads
                ),
                "mean_proposed_combined_explicit_gi_to_mh_coupling_spearman": mean(
                    item["payload"]["proposed_test"].get("combined_explicit_gi_to_mh_coupling_spearman", 0.0)
                    for item in seed_payloads
                ),
                "mean_proposed_reverse_coupling_spearman": mean(
                    item["payload"]["proposed_test"].get("reverse_coupling_spearman", 0.0) for item in seed_payloads
                ),
                "mean_scratch_mh_auc": mean(
                    item["payload"]["comparisons"]["scratch"]["mh_auc"]
                    for item in seed_payloads
                    if "scratch" in item["payload"].get("comparisons", {})
                ),
                "mean_scratch_coupling_spearman": mean(
                    item["payload"]["comparisons"]["scratch"]["coupling_spearman"]
                    for item in seed_payloads
                    if "scratch" in item["payload"].get("comparisons", {})
                ),
                "mean_lr_fg_mh_auc": mean(
                    item["payload"]["comparisons"]["baselines"]["lr_fg"]["mh_auc"]
                    for item in seed_payloads
                    if "baselines" in item["payload"].get("comparisons", {})
                ),
                "mean_lr_fg_coupling_spearman": mean(
                    item["payload"]["comparisons"]["baselines"]["lr_fg"]["coupling_spearman"]
                    for item in seed_payloads
                    if "baselines" in item["payload"].get("comparisons", {})
                ),
            }
        )
    output = suite_path / "compare_suite_summary.json"
    output.write_text(
        json.dumps(
            {
                "suite_dir": str(suite_path),
                "seeds": [item["seed"] for item in seed_payloads],
                "aggregate": aggregate,
                "runs": [
                    {
                        "seed": item["seed"],
                        "compare_path": item["compare_path"],
                        "proposed_test": item["payload"]["proposed_test"],
                        "scratch": item["payload"].get("comparisons", {}).get("scratch"),
                    }
                    for item in seed_payloads
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return output


def aggregate_compare_runs(
    *,
    compare_paths: list[str | Path],
    output_path: str | Path,
) -> Path:
    rows: list[dict[str, Any]] = []
    for index, path in enumerate(compare_paths):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        proposed = dict(payload.get("proposed_test", {}))
        scratch = dict(payload.get("comparisons", {}).get("scratch", {}))
        rows.append(
            {
                "run_index": index,
                "compare_path": str(path),
                "model_path": str(payload.get("model_path", "")),
                "split_manifest_path": str(payload.get("split_manifest_path", "")),
                "proposed_test": proposed,
                "scratch": scratch or None,
                "delta_vs_scratch": (
                    {
                        "mh_auc": float(proposed.get("mh_auc", 0.0)) - float(scratch.get("mh_auc", 0.0)),
                        "coupling_spearman": float(proposed.get("coupling_spearman", 0.0))
                        - float(scratch.get("coupling_spearman", 0.0)),
                    }
                    if scratch
                    else None
                ),
            }
        )

    def aggregate_metric(path: tuple[str, ...]) -> dict[str, float] | None:
        values: list[float] = []
        for row in rows:
            current: Any = row
            for key in path:
                if current is None or key not in current:
                    current = None
                    break
                current = current[key]
            if current is None:
                continue
            values.append(float(current))
        if not values:
            return None
        mean_value = mean(values)
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        return {
            "mean": mean_value,
            "std": variance ** 0.5,
            "min": min(values),
            "max": max(values),
            "n": float(len(values)),
        }

    aggregate = {
        "n_runs": len(rows),
        "proposed_test_mh_auc": aggregate_metric(("proposed_test", "mh_auc")),
        "proposed_test_gi_auc": aggregate_metric(("proposed_test", "gi_auc")),
        "proposed_test_coupling_spearman": aggregate_metric(("proposed_test", "coupling_spearman")),
        "proposed_test_direct_gi_to_mh_coupling_spearman": aggregate_metric(("proposed_test", "direct_gi_to_mh_coupling_spearman")),
        "proposed_test_mediated_gi_to_mh_coupling_spearman": aggregate_metric(("proposed_test", "mediated_gi_to_mh_coupling_spearman")),
        "proposed_test_combined_explicit_gi_to_mh_coupling_spearman": aggregate_metric(("proposed_test", "combined_explicit_gi_to_mh_coupling_spearman")),
        "proposed_test_coupling_slope": aggregate_metric(("proposed_test", "coupling_slope")),
        "proposed_test_reverse_coupling_spearman": aggregate_metric(("proposed_test", "reverse_coupling_spearman")),
        "proposed_test_reverse_coupling_slope": aggregate_metric(("proposed_test", "reverse_coupling_slope")),
        "delta_vs_scratch_mh_auc": aggregate_metric(("delta_vs_scratch", "mh_auc")),
        "delta_vs_scratch_coupling_spearman": aggregate_metric(("delta_vs_scratch", "coupling_spearman")),
    }
    payload = {
        "compare_paths": [str(path) for path in compare_paths],
        "aggregate": aggregate,
        "runs": rows,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def _metric_stats(rows: list[dict[str, Any]], metric: str) -> dict[str, float] | None:
    values: list[float] = []
    for row in rows:
        if metric not in row:
            continue
        value = row.get(metric)
        if value is None:
            continue
        values.append(float(value))
    if not values:
        return None
    mean_value = mean(values)
    variance = sum((value - mean_value) ** 2 for value in values) / len(values)
    return {
        "mean": mean_value,
        "std": variance ** 0.5,
        "min": min(values),
        "max": max(values),
        "n": float(len(values)),
    }


def _format_stats(stats: dict[str, float] | None, *, digits: int = 3) -> str:
    if stats is None:
        return "NA"
    return f"{stats['mean']:.{digits}f} +/- {stats['std']:.{digits}f}"


def _load_variant_runs(dataset: str, suite_root: Path, variant: str) -> list[dict[str, Any]]:
    if dataset == "flaredown":
        summary_path = suite_root / variant / "compare_no_coupling_suite_summary.json"
    else:
        summary_path = suite_root / variant / "aggregate_compare.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return [dict(run.get("proposed_test", {})) for run in payload.get("runs", [])]


def write_main_results_report(
    *,
    dataset: str,
    suite_root: str | Path,
    output_json: str | Path,
    output_markdown: str | Path | None = None,
    output_csv: str | Path | None = None,
) -> Path:
    root = Path(suite_root)
    variants = ("none", "gi_to_mh", "mh_to_gi", "both")
    variant_rows = {variant: _load_variant_runs(dataset, root, variant) for variant in variants}

    baseline_rows: list[dict[str, Any]] = []
    predictive_rows: list[dict[str, Any]] = []
    coupling_rows: list[dict[str, Any]] = []
    for variant in variants:
        rows = variant_rows[variant]
        if variant == "mh_to_gi":
            primary_coupling_stats = _metric_stats(rows, "reverse_explicit_coupling_spearman")
        else:
            primary_coupling_stats = _metric_stats(rows, "combined_explicit_gi_to_mh_coupling_spearman")
        baseline_rows.append(
            {
                "model": variant,
                "gi_auc": _metric_stats(rows, "gi_auc"),
                "mh_auc": _metric_stats(rows, "mh_auc"),
                "gi_brier": _metric_stats(rows, "gi_brier"),
                "mh_brier": _metric_stats(rows, "mh_brier"),
                "coupling_metric": primary_coupling_stats,
            }
        )
        predictive_rows.append(
            {
                "model": variant,
                "gi_auc": _metric_stats(rows, "gi_auc"),
                "mh_auc": _metric_stats(rows, "mh_auc"),
                "gi_pr": _metric_stats(rows, "gi_pr"),
                "mh_pr": _metric_stats(rows, "mh_pr"),
                "gi_brier": _metric_stats(rows, "gi_brier"),
                "mh_brier": _metric_stats(rows, "mh_brier"),
                "gi_ece": _metric_stats(rows, "gi_ece"),
                "mh_ece": _metric_stats(rows, "mh_ece"),
                "gi_burden_mae": _metric_stats(rows, "gi_burden_mae"),
                "mh_burden_mae": _metric_stats(rows, "mh_short_horizon_burden_mae"),
            }
        )
        coupling_rows.append(
            {
                "model": variant,
                "direct_gi_to_mh_coupling_spearman": _metric_stats(rows, "direct_gi_to_mh_coupling_spearman"),
                "mediated_gi_to_mh_coupling_spearman": _metric_stats(rows, "mediated_gi_to_mh_coupling_spearman"),
                "combined_explicit_gi_to_mh_coupling_spearman": _metric_stats(rows, "combined_explicit_gi_to_mh_coupling_spearman"),
                "cross_domain_dependence_spearman": _metric_stats(rows, "cross_domain_dependence_spearman"),
                "reverse_explicit_coupling_spearman": _metric_stats(rows, "reverse_explicit_coupling_spearman"),
                "reverse_cross_domain_dependence_spearman": _metric_stats(rows, "reverse_cross_domain_dependence_spearman"),
            }
        )

    payload = {
        "dataset": dataset,
        "suite_root": str(root),
        "variants": list(variants),
        "tables": {
            "baseline": baseline_rows,
            "predictive": predictive_rows,
            "coupling": coupling_rows,
        },
    }
    json_path = Path(output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Model", "GI AUC", "MH AUC", "GI Brier", "MH Brier", "Coupling metric"])
            for row in baseline_rows:
                writer.writerow(
                    [
                        row["model"],
                        _format_stats(row["gi_auc"]),
                        _format_stats(row["mh_auc"]),
                        _format_stats(row["gi_brier"]),
                        _format_stats(row["mh_brier"]),
                        _format_stats(row["coupling_metric"]),
                    ]
                )

    if output_markdown is not None:
        markdown_path = Path(output_markdown)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# {dataset} main results",
            "",
            "## Baseline table",
            "",
            "| Model | GI AUC | MH AUC | GI Brier | MH Brier | Coupling metric |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in baseline_rows:
            lines.append(
                f"| {row['model']} | {_format_stats(row['gi_auc'])} | {_format_stats(row['mh_auc'])} | "
                f"{_format_stats(row['gi_brier'])} | {_format_stats(row['mh_brier'])} | "
                f"{_format_stats(row['coupling_metric'])} |"
            )
        lines.extend(
            [
                "",
                "## Predictive performance",
                "",
                "| Model | GI AUC | MH AUC | GI PR-AUC | MH PR-AUC | GI Brier | MH Brier | GI ECE | MH ECE | GI burden MAE | MH burden MAE |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in predictive_rows:
            lines.append(
                f"| {row['model']} | {_format_stats(row['gi_auc'])} | {_format_stats(row['mh_auc'])} | "
                f"{_format_stats(row['gi_pr'])} | {_format_stats(row['mh_pr'])} | "
                f"{_format_stats(row['gi_brier'])} | {_format_stats(row['mh_brier'])} | "
                f"{_format_stats(row['gi_ece'])} | {_format_stats(row['mh_ece'])} | "
                f"{_format_stats(row['gi_burden_mae'])} | {_format_stats(row['mh_burden_mae'])} |"
            )
        lines.extend(
            [
                "",
                "## Coupling behavior",
                "",
                "| Model | Direct GI->MH | Mediated GI->MH | Combined explicit GI->MH | Cross-domain dependence | Explicit MH->GI | Reverse dependence |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in coupling_rows:
            lines.append(
                f"| {row['model']} | {_format_stats(row['direct_gi_to_mh_coupling_spearman'])} | "
                f"{_format_stats(row['mediated_gi_to_mh_coupling_spearman'])} | "
                f"{_format_stats(row['combined_explicit_gi_to_mh_coupling_spearman'])} | "
                f"{_format_stats(row['cross_domain_dependence_spearman'])} | "
                f"{_format_stats(row['reverse_explicit_coupling_spearman'])} | "
                f"{_format_stats(row['reverse_cross_domain_dependence_spearman'])} |"
            )
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return json_path


def audit_transfer_artifacts(
    *,
    single_run_dir: str | Path | None = None,
    suite_dir: str | Path | None = None,
    output_path: str | Path,
) -> Path:
    payload: dict[str, Any] = {}
    if single_run_dir is not None:
        run_dir = Path(single_run_dir)
        payload["single_run"] = {
            "directory": str(run_dir),
            "files": {
                name: (run_dir / name).exists()
                for name in ("best_model.json", "summary.json", "epoch_losses.tsv", "lr_attempts.tsv", "test_recommendations.json")
            },
        }
    if suite_dir is not None:
        root = Path(suite_dir)
        suite_summary_path = root / "suite_summary.json"
        suite_payload: dict[str, Any] = {
            "directory": str(root),
            "suite_summary_exists": suite_summary_path.exists(),
            "seed_runs": [],
        }
        if suite_summary_path.exists():
            suite_summary = json.loads(suite_summary_path.read_text(encoding="utf-8"))
            for run in suite_summary.get("runs", []):
                seed = int(run["seed"])
                seed_dir = root / f"seed_{seed}"
                suite_payload["seed_runs"].append(
                    {
                        "seed": seed,
                        "compare_exists": (seed_dir / "compare.json").exists(),
                        "finetuned_summary_exists": Path(run["finetuned_summary_path"]).exists(),
                        "scratch_summary_exists": Path(run["scratch_summary_path"]).exists(),
                        "manifest_exists": Path(run["manifest_path"]).exists(),
                    }
                )
        payload["suite"] = suite_payload
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IBS transfer-learning follow-up evaluation utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="Report which manifest patients were dropped by the IBS trajectory loader.")
    audit_parser.add_argument("--split-manifest", required=True)
    audit_parser.add_argument("--output", required=True)
    audit_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))

    scratch_parser = subparsers.add_parser("scratch", help="Train an IBS-only model from scratch on the held-out split.")
    scratch_parser.add_argument("--pretrained-model", required=True)
    scratch_parser.add_argument("--split-manifest", required=True)
    scratch_parser.add_argument("--output-dir", required=True)
    scratch_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    scratch_parser.add_argument("--epochs", type=int, default=20)
    scratch_parser.add_argument("--learning-rate", type=float, default=0.001)
    scratch_parser.add_argument("--prior-strength", type=float, default=0.02)
    scratch_parser.add_argument("--l1-cross-domain", type=float, default=0.0005)
    scratch_parser.add_argument("--use-llm", action="store_true")
    scratch_parser.add_argument("--llm-train", action="store_true")
    scratch_parser.add_argument("--llm-preference-weight", type=float, default=0.2)
    scratch_parser.add_argument("--llm-top-k", type=int, default=5)
    scratch_parser.add_argument("--llm-preference-refresh-epochs", type=int, default=5)
    scratch_parser.add_argument("--llm-preference-lr-scale", type=float, default=1.0)
    scratch_parser.add_argument("--llm-max-preference-transitions", type=int, default=None)

    bootstrap_parser = subparsers.add_parser("bootstrap", help="Bootstrap IBS test-set confidence intervals for a trained model.")
    bootstrap_parser.add_argument("--model", required=True)
    bootstrap_parser.add_argument("--split-manifest", required=True)
    bootstrap_parser.add_argument("--output", required=True)
    bootstrap_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    bootstrap_parser.add_argument("--resamples", type=int, default=200)
    bootstrap_parser.add_argument("--seed", type=int, default=0)

    artifact_parser = subparsers.add_parser(
        "artifact-audit",
        help="Audit single-run and multi-seed IBS artifact consistency.",
    )
    artifact_parser.add_argument("--output", required=True)
    artifact_parser.add_argument("--single-run-dir", default=None)
    artifact_parser.add_argument("--suite-dir", default=None)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Evaluate a fine-tuned IBS model against built-in ablations and proposal baselines on the held-out test split.",
    )
    compare_parser.add_argument("--model", required=True)
    compare_parser.add_argument("--split-manifest", required=True)
    compare_parser.add_argument("--output", required=True)
    compare_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    compare_parser.add_argument("--scratch-model", default=None)
    compare_parser.add_argument("--skip-ablations", action="store_true")
    compare_parser.add_argument("--skip-baselines", action="store_true")
    compare_parser.add_argument(
        "--no-adapt-patients",
        action="store_true",
        help="Deprecated alias that keeps cold-start evaluation.",
    )
    compare_parser.add_argument("--adapt-patients", action="store_true", help="Opt into sequential online personalization.")

    compare_flaredown_parser = subparsers.add_parser(
        "compare-flaredown",
        help="Evaluate a FlareDown fine-tuned model against the built-in no-coupling ablation on the held-out FlareDown test split.",
    )
    compare_flaredown_parser.add_argument("--model", required=True)
    compare_flaredown_parser.add_argument("--output", required=True)
    compare_flaredown_parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT))
    compare_flaredown_parser.add_argument("--split-manifest", default=None)
    compare_flaredown_parser.add_argument("--summary", default=None)
    compare_flaredown_parser.add_argument(
        "--no-adapt-patients",
        action="store_true",
        help="Deprecated alias that keeps cold-start evaluation.",
    )
    compare_flaredown_parser.add_argument("--adapt-patients", action="store_true", help="Opt into sequential online personalization.")

    compare_flaredown_trained_parser = subparsers.add_parser(
        "compare-flaredown-trained",
        help="Compare a coupled FlareDown fine-tune against a separately trained no-coupling FlareDown fine-tune on the same held-out FlareDown split.",
    )
    compare_flaredown_trained_parser.add_argument("--coupled-model", required=True)
    compare_flaredown_trained_parser.add_argument("--no-coupling-model", required=True)
    compare_flaredown_trained_parser.add_argument("--coupled-summary", required=True)
    compare_flaredown_trained_parser.add_argument("--no-coupling-summary", required=True)
    compare_flaredown_trained_parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT))
    compare_flaredown_trained_parser.add_argument("--output", required=True)

    compare_flaredown_suite_parser = subparsers.add_parser(
        "compare-flaredown-suite",
        help="Generate per-seed FlareDown no-coupling comparisons for a multi-seed suite and write an aggregate summary.",
    )
    compare_flaredown_suite_parser.add_argument("--suite-dir", required=True)
    compare_flaredown_suite_parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT))
    compare_flaredown_suite_parser.add_argument("--force", action="store_true")
    compare_flaredown_suite_parser.add_argument(
        "--no-adapt-patients",
        action="store_true",
        help="Deprecated alias that keeps cold-start evaluation.",
    )
    compare_flaredown_suite_parser.add_argument("--adapt-patients", action="store_true", help="Opt into sequential online personalization.")

    compare_suite_parser = subparsers.add_parser(
        "compare-suite",
        help="Generate missing per-seed compare.json files for a multi-seed IBS suite and write an aggregate comparison summary.",
    )
    compare_suite_parser.add_argument("--suite-dir", required=True)
    compare_suite_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    compare_suite_parser.add_argument("--force", action="store_true")
    compare_suite_parser.add_argument(
        "--no-adapt-patients",
        action="store_true",
        help="Deprecated alias that keeps cold-start evaluation.",
    )
    compare_suite_parser.add_argument("--adapt-patients", action="store_true", help="Opt into sequential online personalization.")

    aggregate_parser = subparsers.add_parser(
        "aggregate-compare",
        help="Aggregate multiple compare.json outputs from repeated evaluation runs into one summary JSON.",
    )
    aggregate_parser.add_argument("--output", required=True)
    aggregate_parser.add_argument(
        "--compare",
        action="append",
        dest="compare_paths",
        required=True,
        help="Path to a compare.json file. Repeat for multiple runs.",
    )

    report_parser = subparsers.add_parser(
        "main-results-report",
        help="Build rerunnable baseline, predictive, and coupling tables from a directional suite root.",
    )
    report_parser.add_argument("--dataset", choices=("flaredown", "ibs"), required=True)
    report_parser.add_argument("--suite-root", required=True)
    report_parser.add_argument("--output-json", required=True)
    report_parser.add_argument("--output-markdown", default=None)
    report_parser.add_argument("--output-csv", default=None)

    suite_parser = subparsers.add_parser("suite", help="Run multi-seed fine-tuned vs scratch IBS transfer evaluation.")
    suite_parser.add_argument("--pretrained-model", required=True)
    suite_parser.add_argument("--output-dir", required=True)
    suite_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    suite_parser.add_argument("--seeds", default="0,1,2", help="Comma-separated split seeds.")
    suite_parser.add_argument("--epochs", type=int, default=20)
    suite_parser.add_argument("--learning-rate", type=float, default=0.001)
    suite_parser.add_argument("--prior-strength", type=float, default=0.02)
    suite_parser.add_argument("--l1-cross-domain", type=float, default=0.0005)
    suite_parser.add_argument("--use-llm", action="store_true", help="Let a local OpenAI-compatible LLM choose among top-ranked recommendation candidates and generate recommendation text in per-run test reports.")
    suite_parser.add_argument("--llm-train", action="store_true", help="Use the frozen local LLM during training to provide top-K preference supervision.")
    suite_parser.add_argument("--llm-preference-weight", type=float, default=0.2)
    suite_parser.add_argument("--llm-top-k", type=int, default=5)
    suite_parser.add_argument("--llm-preference-refresh-epochs", type=int, default=5)
    suite_parser.add_argument("--llm-preference-lr-scale", type=float, default=1.0)
    suite_parser.add_argument("--llm-max-preference-transitions", type=int, default=None)
    suite_parser.add_argument("--max-report-patients", type=int, default=50, help="Maximum number of test patients to include in each per-run recommendation report.")

    args = parser.parse_args(argv)
    if args.command == "audit":
        path = audit_split(split_manifest_path=args.split_manifest, output_path=args.output, ibs_root=args.ibs_root)
    elif args.command == "artifact-audit":
        path = audit_transfer_artifacts(
            single_run_dir=args.single_run_dir,
            suite_dir=args.suite_dir,
            output_path=args.output,
        )
    elif args.command == "scratch":
        llm_client = FrozenHuggingFaceRecommendationClient() if (args.use_llm or args.llm_train) else None
        artifacts = train_transfer_model_from_scratch(
            pretrained_model_path=args.pretrained_model,
            split_manifest_path=args.split_manifest,
            output_dir=args.output_dir,
            ibs_root=args.ibs_root,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
            llm_client=llm_client,
            llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
            llm_top_k=args.llm_top_k,
            llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
            llm_preference_lr_scale=args.llm_preference_lr_scale,
            llm_max_preference_transitions=args.llm_max_preference_transitions,
        )
        path = artifacts.summary_path
    elif args.command == "bootstrap":
        path = bootstrap_transfer_metrics(
            model_path=args.model,
            split_manifest_path=args.split_manifest,
            output_path=args.output,
            ibs_root=args.ibs_root,
            resamples=args.resamples,
            seed=args.seed,
        )
    elif args.command == "compare":
        path = compare_transfer_models(
            model_path=args.model,
            split_manifest_path=args.split_manifest,
            output_path=args.output,
            ibs_root=args.ibs_root,
            scratch_model_path=args.scratch_model,
            include_ablations=not args.skip_ablations,
            include_baselines=not args.skip_baselines,
            adapt_patients=args.adapt_patients and not args.no_adapt_patients,
        )
    elif args.command == "compare-flaredown":
        path = compare_flaredown_model(
            model_path=args.model,
            output_path=args.output,
            flaredown_root=args.flaredown_root,
            split_manifest_path=args.split_manifest,
            summary_path=args.summary,
            adapt_patients=args.adapt_patients and not args.no_adapt_patients,
        )
    elif args.command == "compare-flaredown-trained":
        path = compare_flaredown_trained_models(
            coupled_model_path=args.coupled_model,
            no_coupling_model_path=args.no_coupling_model,
            coupled_summary_path=args.coupled_summary,
            no_coupling_summary_path=args.no_coupling_summary,
            flaredown_root=args.flaredown_root,
            output_path=args.output,
        )
    elif args.command == "compare-flaredown-suite":
        path = compare_flaredown_suite(
            suite_dir=args.suite_dir,
            flaredown_root=args.flaredown_root,
            force=args.force,
            adapt_patients=args.adapt_patients and not args.no_adapt_patients,
        )
    elif args.command == "compare-suite":
        path = compare_transfer_suite(
            suite_dir=args.suite_dir,
            ibs_root=args.ibs_root,
            force=args.force,
            adapt_patients=args.adapt_patients and not args.no_adapt_patients,
        )
    elif args.command == "aggregate-compare":
        path = aggregate_compare_runs(
            compare_paths=args.compare_paths,
            output_path=args.output,
        )
    elif args.command == "main-results-report":
        path = write_main_results_report(
            dataset=args.dataset,
            suite_root=args.suite_root,
            output_json=args.output_json,
            output_markdown=args.output_markdown,
            output_csv=args.output_csv,
        )
    else:
        seeds = [int(value) for value in str(args.seeds).split(",") if value.strip()]
        llm_client = FrozenHuggingFaceRecommendationClient() if (args.use_llm or args.llm_train) else None
        path = run_transfer_suite(
            pretrained_model_path=args.pretrained_model,
            output_dir=args.output_dir,
            ibs_root=args.ibs_root,
            seeds=seeds,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
            llm_client=llm_client,
            max_report_patients=args.max_report_patients,
            llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
            llm_top_k=args.llm_top_k,
            llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
            llm_preference_lr_scale=args.llm_preference_lr_scale,
            llm_max_preference_transitions=args.llm_max_preference_transitions,
        )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
