from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from .analysis import _build_test_recommendation_report, split_by_patient
from .data_sources import (
    DEFAULT_FLAREDOWN_ROOT,
    DEFAULT_IBS_MULTI_OMICS_ROOT,
    load_flaredown_population_dataset,
    load_ibs_multi_omics_population_dataset,
)
from .evaluation import (
    EvaluationSummary,
    coupling_prediction_contribution,
    evaluate_model,
    residual_coupling_diagnostic,
)
from .llm_client import FrozenHuggingFaceRecommendationClient
from .model import (
    CONDITIONAL_MH_COUPLING_AUX_WEIGHT,
    DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT,
    DEFAULT_COUPLING_DEADZONE,
    DEFAULT_COUPLING_DIRECTION_SCALE,
    DEFAULT_COUPLING_HORIZON,
    DIRECT_COUPLING_AUX_WEIGHT,
    JointSymptomRiskModel,
    ModelComponentConfig,
    PatientParameters,
    _iter_population_transition_targets,
    _prepare_population_transitions,
    _transition_context,
)
from .recommender import DigestRecommender
from .schemas import ContextFeatures


@dataclass(slots=True, frozen=True)
class TransferCurve:
    epochs: list[int]
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int
    stopped_early: bool
    lr_attempt_log: list[dict[str, float | int | bool | str]]
    stop_reason: str | None = None


@dataclass(slots=True, frozen=True)
class TransferArtifacts:
    output_dir: Path
    best_model_path: Path
    summary_path: Path
    recommendation_report: Path
    loss_plot: Path
    epoch_loss_log: Path
    lr_attempt_log: Path
    curve: TransferCurve
    evaluation: dict[str, EvaluationSummary]


def _parse_seed_list(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed must be provided.")
    return seeds


def _coupling_scale_for_epoch(epoch: int, *, final_scale: float, warmup_epochs: int) -> float:
    if final_scale <= 0.0:
        raise ValueError("Coupling weight scale must be positive.")
    if warmup_epochs <= 1 or final_scale == 1.0:
        return final_scale
    progress = min(max((epoch - 1) / float(warmup_epochs - 1), 0.0), 1.0)
    return 1.0 + (final_scale - 1.0) * progress


def _coefficient_summary(values: dict[str, dict[str, float]] | dict[str, float]) -> dict[str, float | int]:
    flattened: list[float] = []
    for value in values.values():
        if isinstance(value, dict):
            flattened.extend(float(inner) for inner in value.values())
        else:
            flattened.append(float(value))
    abs_values = [abs(value) for value in flattened]
    active_values = [value for value in abs_values if value > 1e-12]
    return {
        "total_count": len(flattened),
        "active_count": len(active_values),
        "l1_magnitude": sum(abs_values),
        "max_abs_magnitude": max(abs_values, default=0.0),
    }


def _cross_domain_coupling_diagnostics(model: JointSymptomRiskModel) -> dict[str, object]:
    config = model.component_config
    rho = _coefficient_summary(model.parameters.rho)
    rho_burden = _coefficient_summary(model.parameters.rho_mh_burden)
    psi = _coefficient_summary(model.parameters.psi)
    gi_to_mh_enabled = config.gi_to_mh_enabled()
    mh_to_gi_enabled = config.mh_to_gi_enabled()
    return {
        "component_config": config.to_dict(),
        "enabled": {
            "gi_to_mh": gi_to_mh_enabled,
            "mh_to_gi": mh_to_gi_enabled,
        },
        "raw_parameter_blocks": {
            "rho_gi_to_mh": rho,
            "rho_mh_burden_gi_to_mh": rho_burden,
            "psi_mh_to_gi": psi,
        },
        "effective_parameter_blocks": {
            "rho_gi_to_mh": rho if gi_to_mh_enabled else _coefficient_summary({}),
            "rho_mh_burden_gi_to_mh": rho_burden if gi_to_mh_enabled else _coefficient_summary({}),
            "psi_mh_to_gi": psi if mh_to_gi_enabled else _coefficient_summary({}),
        },
        "engineered_feature_note": {
            "symptom_history_enabled": config.use_symptom_history,
            "patient_warmup_enabled": config.use_patient_warmup,
            "lagged_gi_context_features_enabled": gi_to_mh_enabled,
            "coupling_metrics_ablate_history_and_previous_symptoms": True,
        },
    }


def _update_main_metric_anchor(
    anchor: dict[str, float] | None,
    summary: EvaluationSummary,
) -> dict[str, float]:
    if anchor is None:
        return {
            "gi_auc": summary.gi_auc,
            "mh_auc": summary.mh_auc,
            "gi_brier": summary.gi_brier,
            "mh_brier": summary.mh_brier,
        }
    return {
        "gi_auc": max(anchor["gi_auc"], summary.gi_auc),
        "mh_auc": max(anchor["mh_auc"], summary.mh_auc),
        "gi_brier": min(anchor["gi_brier"], summary.gi_brier),
        "mh_brier": min(anchor["mh_brier"], summary.mh_brier),
    }


def _within_coupling_guardrails(
    summary: EvaluationSummary,
    anchor: dict[str, float] | None,
    *,
    gi_auc_drop_tolerance: float,
    mh_auc_drop_tolerance: float,
    gi_brier_increase_tolerance: float,
    mh_brier_increase_tolerance: float,
) -> bool:
    if anchor is None:
        return True
    return (
        summary.gi_auc >= anchor["gi_auc"] - gi_auc_drop_tolerance
        and summary.mh_auc >= anchor["mh_auc"] - mh_auc_drop_tolerance
        and summary.gi_brier <= anchor["gi_brier"] + gi_brier_increase_tolerance
        and summary.mh_brier <= anchor["mh_brier"] + mh_brier_increase_tolerance
    )


def _is_better_coupling_checkpoint(
    candidate: EvaluationSummary,
    incumbent: EvaluationSummary | None,
    *,
    min_coupling_improvement: float,
) -> bool:
    if incumbent is None:
        return True
    if candidate.coupling_spearman > incumbent.coupling_spearman + min_coupling_improvement:
        return True
    if abs(candidate.coupling_spearman - incumbent.coupling_spearman) <= min_coupling_improvement:
        if candidate.coupling_slope > incumbent.coupling_slope + min_coupling_improvement:
            return True
        if abs(candidate.coupling_slope - incumbent.coupling_slope) <= min_coupling_improvement:
            candidate_main_score = candidate.gi_auc + candidate.mh_auc - candidate.gi_brier - candidate.mh_brier
            incumbent_main_score = incumbent.gi_auc + incumbent.mh_auc - incumbent.gi_brier - incumbent.mh_brier
            return candidate_main_score > incumbent_main_score
    return False


def _write_llm_preference_cache(
    rows: list[dict[str, object]],
    output_dir: Path,
    *,
    name: str,
) -> Path:
    path = output_dir / name
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return path


def _prepare_llm_preference_rows(
    model: JointSymptomRiskModel,
    trajectories: list,
    candidate_foods: list,
    llm_client: FrozenHuggingFaceRecommendationClient | None,
    *,
    top_k: int = 5,
    max_transitions: int | None = None,
) -> tuple[list[tuple[object, object, object, ContextFeatures, list]], list[dict[str, object]]]:
    if llm_client is None or not llm_client.available():
        return [], []
    recommender = DigestRecommender(model=model)
    preference_rows: list[tuple[object, object, object, ContextFeatures, list]] = []
    cache_rows: list[dict[str, object]] = []
    for index, (previous, current, history) in enumerate(_iter_population_transition_targets(trajectories), start=1):
        if max_transitions is not None and index > max_transitions:
            break
        context = ContextFeatures(values=_transition_context(previous, current))
        recommendation = recommender.recommend(
            candidate_foods,
            previous.symptoms,
            context,
            history=history,
            llm_client=llm_client,
        )
        ranked = recommendation.ranked_candidates[: max(top_k, 2)]
        chosen_food = recommendation.chosen_food
        chosen_rank = next(
            (rank for rank, score in enumerate(ranked, start=1) if score.food.food_id == chosen_food.food_id),
            None,
        )
        cache_rows.append(
            {
                "previous_food_id": previous.food.food_id,
                "target_food_id": current.food.food_id,
                "selection_source": recommendation.selection_source,
                "chosen_food_id": chosen_food.food_id,
                "chosen_rank_within_top_k": chosen_rank,
                "candidate_ids": [score.food.food_id for score in ranked],
                "llm_rationale": recommendation.llm_rationale,
            }
        )
        if recommendation.selection_source != "llm":
            continue
        for score in ranked:
            if score.food.food_id == chosen_food.food_id:
                continue
            preference_rows.append((chosen_food, score.food, previous.symptoms, context, list(history)))
    return preference_rows, cache_rows


def load_ibs_transfer_split(
    split_manifest_path: str | Path,
    *,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
) -> tuple[list, list, list, dict[str, object], list]:
    trajectories = load_ibs_multi_omics_population_dataset(ibs_root)
    manifest = _load_split_manifest(split_manifest_path)
    train, validation, test = _split_trajectories_by_manifest(trajectories, manifest)
    return train, validation, test, manifest, trajectories


_FLAREDOWN_SPLIT_CACHE_VERSION = 1


def _flaredown_split_cache_path(
    *,
    flaredown_root: str | Path,
    max_patients: int | None,
    min_observations: int,
    train_ratio: float,
    validation_ratio: float,
    split_seed: int,
) -> Path | None:
    csv_path = Path(flaredown_root).expanduser()
    try:
        stat = csv_path.stat()
    except OSError:
        return None
    payload = {
        "version": _FLAREDOWN_SPLIT_CACHE_VERSION,
        "path": str(csv_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "max_patients": max_patients,
        "min_observations": min_observations,
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "split_seed": split_seed,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return csv_path.parent / ".digest_cache" / f"flaredown_transfer_split_{digest}.pkl"


def _load_flaredown_split_cache(path: Path) -> tuple[list, list, list, dict[str, object], list] | None:
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except (OSError, pickle.PickleError, EOFError, AttributeError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != _FLAREDOWN_SPLIT_CACHE_VERSION:
        return None
    try:
        return (
            payload["train"],
            payload["validation"],
            payload["test"],
            payload["manifest"],
            payload["trajectories"],
        )
    except KeyError:
        return None


def _write_flaredown_split_cache(
    path: Path,
    *,
    train: list,
    validation: list,
    test: list,
    manifest: dict[str, object],
    trajectories: list,
) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
        with temp_path.open("wb") as handle:
            pickle.dump(
                {
                    "version": _FLAREDOWN_SPLIT_CACHE_VERSION,
                    "train": train,
                    "validation": validation,
                    "test": test,
                    "manifest": manifest,
                    "trajectories": trajectories,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        temp_path.replace(path)
    except OSError:
        return


def load_flaredown_transfer_split(
    *,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    max_patients: int | None = None,
    min_observations: int = 2,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    split_seed: int = 0,
) -> tuple[list, list, list, dict[str, object], list]:
    cache_path = None
    if os.environ.get("DIGEST_FLAREDOWN_SPLIT_CACHE", "1") != "0":
        cache_path = _flaredown_split_cache_path(
            flaredown_root=flaredown_root,
            max_patients=max_patients,
            min_observations=min_observations,
            train_ratio=train_ratio,
            validation_ratio=validation_ratio,
            split_seed=split_seed,
        )
        if cache_path is not None:
            cached = _load_flaredown_split_cache(cache_path)
            if cached is not None:
                return cached

    trajectories = load_flaredown_population_dataset(
        flaredown_root,
        max_patients=max_patients,
        min_observations=min_observations,
    )
    split = split_by_patient(trajectories, train_ratio=train_ratio, validation_ratio=validation_ratio, seed=split_seed)
    manifest = {
        "dataset_root": str(Path(flaredown_root).expanduser()),
        "patient_ids": [trajectory.patient_id.split("::", 1)[-1] for trajectory in trajectories],
        "train_patients": [trajectory.patient_id.split("::", 1)[-1] for trajectory in split.train],
        "validation_patients": [trajectory.patient_id.split("::", 1)[-1] for trajectory in split.validation],
        "test_patients": [trajectory.patient_id.split("::", 1)[-1] for trajectory in split.test],
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "test_ratio": max(0.0, 1.0 - train_ratio - validation_ratio),
        "split_seed": split_seed,
    }
    if cache_path is not None:
        _write_flaredown_split_cache(
            cache_path,
            train=split.train,
            validation=split.validation,
            test=split.test,
            manifest=manifest,
            trajectories=trajectories,
        )
    return split.train, split.validation, split.test, manifest, trajectories


def _load_split_manifest(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_trajectories_by_manifest(
    trajectories: list,
    manifest: dict[str, object],
) -> tuple[list, list, list]:
    by_patient = {trajectory.patient_id.split("::", 1)[-1]: trajectory for trajectory in trajectories}

    def resolve(ids: list[str]) -> list:
        return [by_patient[patient_id] for patient_id in ids if patient_id in by_patient]

    train = resolve(list(manifest.get("train_patients", [])))
    validation = resolve(list(manifest.get("validation_patients", [])))
    test = resolve(list(manifest.get("test_patients", [])))
    return train, validation, test


def _write_epoch_loss_log(curve: TransferCurve, output_dir: Path) -> Path:
    path = output_dir / "epoch_losses.tsv"
    lines = ["epoch\ttrain_loss\tvalidation_loss\tis_best_epoch"]
    for epoch, train_loss, validation_loss in zip(curve.epochs, curve.train_loss, curve.validation_loss, strict=False):
        lines.append(f"{epoch}\t{train_loss:.10f}\t{validation_loss:.10f}\t{int(epoch == curve.best_epoch)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _plot_losses(curve: TransferCurve, output_dir: Path) -> Path:
    path = output_dir / "loss_curves.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(curve.epochs, curve.train_loss, label="train")
    ax.plot(curve.epochs, curve.validation_loss, label="validation")
    ax.axvline(curve.best_epoch, color="black", linestyle="--", linewidth=1, label="best validation epoch")
    ax.set_title("Transfer Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _write_lr_attempt_log(curve: TransferCurve, output_dir: Path) -> Path:
    path = output_dir / "lr_attempts.tsv"
    lines = ["epoch\tlearning_rate\ttrain_loss\tvalidation_loss\taccepted\tbest_validation_before_attempt"]
    for row in curve.lr_attempt_log:
        lines.append(
            "\t".join(
                [
                    str(row["epoch"]),
                    f"{float(row['learning_rate']):.10f}",
                    f"{float(row['train_loss']):.10f}",
                    f"{float(row['validation_loss']):.10f}",
                    str(int(bool(row["accepted"]))),
                    f"{float(row['best_validation_before_attempt']):.10f}",
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _candidate_food_library(trajectories: list) -> list:
    unique_foods: dict[str, object] = {}
    for trajectory in trajectories:
        for observation in trajectory.observations:
            unique_foods.setdefault(observation.food.food_id, observation.food)
    return list(unique_foods.values())


def _evaluation_method_prefix(summary_payload: dict[str, object]) -> str:
    cohort = str(summary_payload.get("target_cohort") or "ibs_multi_omics").strip()
    return cohort or "ibs_multi_omics"


def _transfer_result_buckets(
    evaluation: dict[str, EvaluationSummary],
    *,
    target_cohort: str,
    component_config: ModelComponentConfig,
) -> dict[str, object]:
    target_bucket = "observed_label_evaluation" if target_cohort == "flaredown" else "proxy_task_recovery"
    return {
        target_bucket: {
            "description": (
                "Use Flaredown as observed-label evaluation."
                if target_bucket == "observed_label_evaluation"
                else "Use IBS multi-omics as proxy-task recovery unless replaced with direct clinical outcomes."
            ),
            "target_cohort": target_cohort,
            "evaluation": {name: asdict(summary) for name, summary in evaluation.items()},
        },
        "mechanistic_interpretability_analysis": {
            "description": "Interpret transferred pathway effects and counterfactual family attributions descriptively, not as standalone predictive validation.",
            "modeling_scope": {
                "component_config": component_config.to_dict(),
                "structural_feature_policy": "pathway_only"
                if (
                    component_config.use_pathway_features
                    and not component_config.use_compound_features
                    and not component_config.use_family_features
                )
                else "mixed_feature_stack",
                "temporal_proxy_policy": "disabled_by_default"
                if not component_config.use_temporal_proxy
                else "enabled",
            },
        },
    }


def _train_transfer_model(
    *,
    initial_model: JointSymptomRiskModel,
    priors: PatientParameters,
    train: list,
    validation: list,
    output_dir: str | Path,
    summary_payload: dict[str, object],
    test: list,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0003,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    coupling_weight_scale: float = 1.0,
    coupling_warmup_epochs: int = 1,
    select_best_by_coupling: bool = False,
    coupling_metric_min_improvement: float = 1e-3,
    gi_auc_drop_tolerance: float = 0.005,
    mh_auc_drop_tolerance: float = 0.005,
    gi_brier_increase_tolerance: float = 0.002,
    mh_brier_increase_tolerance: float = 0.002,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> TransferArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model = initial_model
    train_transitions = _prepare_population_transitions(
        train,
        coupling_horizon=coupling_horizon,
        coupling_deadzone=coupling_deadzone,
        coupling_baseline_mode=coupling_baseline_mode,
    )
    epochs_axis: list[int] = []
    train_loss: list[float] = []
    validation_loss: list[float] = []
    best_epoch = 1
    best_validation = float("inf")
    best_loss_epoch = 1
    best_loss_parameters = model.parameters.clone()
    best_parameters = model.parameters.clone()
    best_validation_metrics: EvaluationSummary | None = None
    main_metric_anchor: dict[str, float] | None = None
    stopped_early = False
    stop_reason: str | None = None
    lr_attempt_log: list[dict[str, float | int | bool | str]] = []
    patience_remaining = early_stopping_patience
    candidate_foods = _candidate_food_library(train)
    train_preference_rows: list[tuple[object, object, object, ContextFeatures, list]] = []
    validation_preference_rows: list[tuple[object, object, object, ContextFeatures, list]] = []
    llm_train_cache_path: Path | None = None
    llm_validation_cache_path: Path | None = None

    prefix = _evaluation_method_prefix(summary_payload)

    def record_epoch(epoch: int, current_train_loss: float, current_validation_loss: float) -> bool:
        nonlocal best_loss_epoch, best_validation, best_loss_parameters
        epochs_axis.append(epoch)
        train_loss.append(current_train_loss)
        validation_loss.append(current_validation_loss)
        improved = current_validation_loss < (best_validation - min_improvement)
        if improved:
            best_validation = current_validation_loss
            best_loss_epoch = epoch
            best_loss_parameters = model.parameters.clone()
        progress_curve = TransferCurve(
            epochs=epochs_axis,
            train_loss=train_loss,
            validation_loss=validation_loss,
            best_epoch=best_loss_epoch,
            stopped_early=False,
            lr_attempt_log=lr_attempt_log,
            stop_reason=None,
        )
        _write_epoch_loss_log(progress_curve, output)
        _write_lr_attempt_log(progress_curve, output)
        return improved

    for epoch in tqdm(range(1, epochs + 1), desc="transfer", unit="epoch"):
        if llm_preference_weight > 0.0 and llm_client is not None and (
            epoch == 1 or (epoch - 1) % max(llm_preference_refresh_epochs, 1) == 0
        ):
            train_preference_rows, train_cache_rows = _prepare_llm_preference_rows(
                model,
                train,
                candidate_foods,
                llm_client,
                top_k=llm_top_k,
                max_transitions=llm_max_preference_transitions,
            )
            validation_preference_rows, validation_cache_rows = _prepare_llm_preference_rows(
                model,
                validation,
                candidate_foods,
                llm_client,
                top_k=llm_top_k,
                max_transitions=llm_max_preference_transitions,
            )
            llm_train_cache_path = _write_llm_preference_cache(train_cache_rows, output, name="llm_preference_cache_train.json")
            llm_validation_cache_path = _write_llm_preference_cache(
                validation_cache_rows,
                output,
                name="llm_preference_cache_validation.json",
            )
        candidate_lr = learning_rate
        accepted = False
        snapshot = model.parameters.clone()
        coupling_scale = _coupling_scale_for_epoch(epoch, final_scale=coupling_weight_scale, warmup_epochs=coupling_warmup_epochs)
        direct_coupling_weight = DIRECT_COUPLING_AUX_WEIGHT * coupling_scale
        conditional_coupling_weight = CONDITIONAL_MH_COUPLING_AUX_WEIGHT * coupling_scale
        while candidate_lr >= learning_rate * min_learning_rate_ratio:
            model.parameters = snapshot.clone()
            model.parameters.train_epoch(
                train_transitions,
                model.knowledge_graph,
                priors,
                learning_rate=candidate_lr,
                prior_strength=prior_strength,
                l1_cross_domain=l1_cross_domain,
                direct_coupling_weight=direct_coupling_weight,
                conditional_mh_coupling_weight=conditional_coupling_weight,
                component_config=model.component_config,
                coupling_target_mode=coupling_target_mode,
                coupling_direction_scale=coupling_direction_scale,
                coupling_aux_reg_weight=coupling_aux_reg_weight,
            )
            if model.component_config.use_patient_effects:
                model.parameters.update_hierarchical_patient_scales(
                    train_transitions,
                    initial_scale=model.component_config.patient_effect_prior_scale,
                )
            if llm_preference_weight > 0.0 and train_preference_rows:
                model.train_preference_epoch(
                    train_preference_rows,
                    priors,
                    learning_rate=candidate_lr * llm_preference_lr_scale,
                    prior_strength=prior_strength,
                    preference_weight=llm_preference_weight,
                )
            current_train_loss = model.training_loss(
                train,
                direct_coupling_weight=direct_coupling_weight,
                conditional_mh_coupling_weight=conditional_coupling_weight,
            )
            current_validation_loss = model.training_loss(
                validation,
                direct_coupling_weight=direct_coupling_weight,
                conditional_mh_coupling_weight=conditional_coupling_weight,
            )
            train_preference_loss = (
                model.preference_loss(train_preference_rows) if llm_preference_weight > 0.0 and train_preference_rows else 0.0
            )
            validation_preference_loss = (
                model.preference_loss(validation_preference_rows)
                if llm_preference_weight > 0.0 and validation_preference_rows
                else 0.0
            )
            current_train_loss += llm_preference_weight * train_preference_loss
            current_validation_loss += llm_preference_weight * validation_preference_loss
            validation_ok = current_validation_loss <= best_validation + min_improvement
            lr_attempt_log.append(
                {
                    "epoch": epoch,
                    "learning_rate": candidate_lr,
                    "train_loss": current_train_loss,
                    "validation_loss": current_validation_loss,
                    "train_preference_loss": train_preference_loss,
                    "validation_preference_loss": validation_preference_loss,
                    "coupling_weight_scale": coupling_scale,
                    "accepted": validation_ok,
                    "best_validation_before_attempt": best_validation,
                }
            )
            if validation_ok:
                improved_loss = record_epoch(epoch, current_train_loss, current_validation_loss)
                current_model = JointSymptomRiskModel(
                    knowledge_graph=model.knowledge_graph,
                    parameters=model.parameters.clone(),
                    treatment_model=model.treatment_model,
                    component_config=model.component_config,
                )
                current_validation_metrics = evaluate_model(
                    validation,
                    current_model,
                    method_name=f"{prefix}_validation",
                    adapt_patients=adapt_patients,
                    coupling_target_mode=coupling_target_mode,
                    coupling_horizon=coupling_horizon,
                    coupling_deadzone=coupling_deadzone,
                    coupling_baseline_mode=coupling_baseline_mode,
                )
                if select_best_by_coupling:
                    main_metric_anchor = _update_main_metric_anchor(main_metric_anchor, current_validation_metrics)
                    if _within_coupling_guardrails(
                        current_validation_metrics,
                        main_metric_anchor,
                        gi_auc_drop_tolerance=gi_auc_drop_tolerance,
                        mh_auc_drop_tolerance=mh_auc_drop_tolerance,
                        gi_brier_increase_tolerance=gi_brier_increase_tolerance,
                        mh_brier_increase_tolerance=mh_brier_increase_tolerance,
                    ) and _is_better_coupling_checkpoint(
                        current_validation_metrics,
                        best_validation_metrics,
                        min_coupling_improvement=coupling_metric_min_improvement,
                    ):
                        best_epoch = epoch
                        best_parameters = model.parameters.clone()
                        best_validation_metrics = current_validation_metrics
                        patience_remaining = early_stopping_patience
                    else:
                        patience_remaining -= 1
                else:
                    if improved_loss:
                        best_epoch = epoch
                        best_parameters = model.parameters.clone()
                        best_validation_metrics = current_validation_metrics
                        patience_remaining = early_stopping_patience
                    else:
                        patience_remaining -= 1
                accepted = True
                break
            candidate_lr *= lr_decay
        if not accepted:
            model.parameters = best_loss_parameters.clone()
            rejected_train_loss = model.training_loss(
                train,
                direct_coupling_weight=direct_coupling_weight,
                conditional_mh_coupling_weight=conditional_coupling_weight,
            )
            rejected_validation_loss = model.training_loss(
                validation,
                direct_coupling_weight=direct_coupling_weight,
                conditional_mh_coupling_weight=conditional_coupling_weight,
            )
            epochs_axis.append(epoch)
            train_loss.append(rejected_train_loss)
            validation_loss.append(rejected_validation_loss)
            patience_remaining -= 1
            if patience_remaining <= 0:
                stopped_early = True
                stop_reason = f"no_acceptable_lr_patience_epoch_{epoch}"
                break
            continue
        if patience_remaining <= 0:
            stopped_early = True
            stop_reason = (
                f"coupling_checkpoint_patience_epoch_{epoch}"
                if select_best_by_coupling
                else f"early_stopping_patience_epoch_{epoch}"
            )
            break

    best_model = JointSymptomRiskModel(
        knowledge_graph=model.knowledge_graph,
        parameters=best_parameters,
        treatment_model=model.treatment_model,
        component_config=model.component_config,
    )
    if use_meta_coupling_policy and validation:
        best_model = best_model.fit_meta_coupling_policy(validation)
    curve = TransferCurve(
        epochs=epochs_axis,
        train_loss=train_loss,
        validation_loss=validation_loss,
        best_epoch=best_epoch,
        stopped_early=stopped_early,
        lr_attempt_log=lr_attempt_log,
        stop_reason=stop_reason,
    )
    evaluation_kwargs = {
        "adapt_patients": adapt_patients,
        "coupling_target_mode": coupling_target_mode,
        "coupling_horizon": coupling_horizon,
        "coupling_deadzone": coupling_deadzone,
        "coupling_baseline_mode": coupling_baseline_mode,
    }
    evaluation = {
        "train": evaluate_model(train, best_model, method_name=f"{prefix}_train", **evaluation_kwargs),
        "validation": evaluate_model(
            validation,
            best_model,
            method_name=f"{prefix}_validation",
            **evaluation_kwargs,
        ),
        "test": evaluate_model(test, best_model, method_name=f"{prefix}_test", **evaluation_kwargs),
    }
    coupling_contribution = {
        "validation": coupling_prediction_contribution(validation, best_model, adapt_patients=adapt_patients),
        "test": coupling_prediction_contribution(test, best_model, adapt_patients=adapt_patients),
    }
    residual_direction = {
        "train": residual_coupling_diagnostic(train, best_model),
        "validation": residual_coupling_diagnostic(validation, best_model),
        "test": residual_coupling_diagnostic(test, best_model),
    }
    recommendation_report = _build_test_recommendation_report(
        best_model,
        test,
        output,
        food_library=_candidate_food_library(train),
        llm_client=llm_client,
        judge_client=judge_client,
        max_patients=max_report_patients,
        adapt_patients=adapt_patients,
    )
    loss_plot = _plot_losses(curve, output)
    epoch_loss_log = _write_epoch_loss_log(curve, output)
    lr_log = _write_lr_attempt_log(curve, output)
    best_model_path = best_model.save(output / "best_model.json")
    summary = {
        **summary_payload,
        "best_epoch": curve.best_epoch,
        "stopped_early": curve.stopped_early,
        "stop_reason": curve.stop_reason,
        "methodology": {
            "component_config": best_model.component_config.to_dict(),
            "coupling_knob": {
                "value": "on" if best_model.component_config.use_cross_domain_coupling else "off",
                "direction": best_model.component_config.cross_domain_direction,
            },
            "population_patient_policy": {
                "patient_effects_enabled": best_model.component_config.use_patient_effects,
                "patient_effect_prior_scale": best_model.component_config.patient_effect_prior_scale,
                "learned_patient_scales": {
                    "gi": best_model.parameters.patient_scale_gi,
                    "mh": best_model.parameters.patient_scale_mh,
                    "gi_burden": best_model.parameters.patient_scale_gi_burden,
                    "mh_burden": best_model.parameters.patient_scale_mh_burden,
                },
                "evaluation_mode": "online_adapted" if adapt_patients else "cold_start_population",
            },
            "cross_domain_coupling_diagnostics": _cross_domain_coupling_diagnostics(best_model),
            "result_bucket_note": (
                "Report transferred results as proxy-task recovery or observed-label evaluation "
                "depending on the target cohort, and keep interpretability analyses separate."
            ),
        },
        "best_model_path": str(best_model_path),
        "loss_plot": str(loss_plot),
        "epoch_loss_log": str(epoch_loss_log),
        "lr_attempt_log": str(lr_log),
        "llm_preference_training": {
            "enabled": llm_preference_weight > 0.0,
            "preference_weight": llm_preference_weight,
            "top_k": llm_top_k,
            "refresh_epochs": llm_preference_refresh_epochs,
            "lr_scale": llm_preference_lr_scale,
            "max_transitions": llm_max_preference_transitions,
            "train_pairs": len(train_preference_rows),
            "validation_pairs": len(validation_preference_rows),
            "train_cache_path": str(llm_train_cache_path) if llm_train_cache_path is not None else None,
            "validation_cache_path": str(llm_validation_cache_path) if llm_validation_cache_path is not None else None,
        },
        "checkpoint_selection": {
            "strategy": "validation_coupling_under_main_metric_guardrails" if select_best_by_coupling else "validation_loss",
            "best_validation_loss_epoch": best_loss_epoch,
            "best_validation_loss": best_validation,
            "coupling_weight_scale": coupling_weight_scale,
            "coupling_warmup_epochs": coupling_warmup_epochs,
            "direct_coupling_weight_final": DIRECT_COUPLING_AUX_WEIGHT * coupling_weight_scale,
            "conditional_mh_coupling_weight_final": CONDITIONAL_MH_COUPLING_AUX_WEIGHT * coupling_weight_scale,
            "coupling_metric_min_improvement": coupling_metric_min_improvement,
            "coupling_target_mode": coupling_target_mode,
            "coupling_horizon": coupling_horizon,
            "coupling_deadzone": coupling_deadzone,
            "coupling_direction_scale": coupling_direction_scale,
            "coupling_aux_reg_weight": coupling_aux_reg_weight,
            "coupling_baseline_mode": coupling_baseline_mode,
            "meta_coupling_policy_enabled": use_meta_coupling_policy,
            "meta_coupling_policy": best_model.meta_coupling_policy,
            "gi_auc_drop_tolerance": gi_auc_drop_tolerance,
            "mh_auc_drop_tolerance": mh_auc_drop_tolerance,
            "gi_brier_increase_tolerance": gi_brier_increase_tolerance,
            "mh_brier_increase_tolerance": mh_brier_increase_tolerance,
        },
        "recommendation_report": str(recommendation_report),
        "evaluation": {name: asdict(summary) for name, summary in evaluation.items()},
        "coupling_prediction_contribution": coupling_contribution,
        "residual_coupling_diagnostic": residual_direction,
        "result_buckets": _transfer_result_buckets(
            evaluation,
            target_cohort=str(summary_payload.get("target_cohort", "")),
            component_config=best_model.component_config,
        ),
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return TransferArtifacts(
        output_dir=output,
        best_model_path=best_model_path,
        summary_path=summary_path,
        recommendation_report=recommendation_report,
        loss_plot=loss_plot,
        epoch_loss_log=epoch_loss_log,
        lr_attempt_log=lr_log,
        curve=curve,
        evaluation=evaluation,
    )


def fine_tune_transfer_model(
    *,
    pretrained_model_path: str | Path,
    split_manifest_path: str | Path,
    output_dir: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    coupling_weight_scale: float = 1.0,
    coupling_warmup_epochs: int = 1,
    select_best_by_coupling: bool = False,
    coupling_metric_min_improvement: float = 1e-3,
    gi_auc_drop_tolerance: float = 0.005,
    mh_auc_drop_tolerance: float = 0.005,
    gi_brier_increase_tolerance: float = 0.002,
    mh_brier_increase_tolerance: float = 0.002,
    component_config: ModelComponentConfig | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> TransferArtifacts:
    pretrained = JointSymptomRiskModel.load(pretrained_model_path)
    train, validation, test, _manifest, _trajectories = load_ibs_transfer_split(
        split_manifest_path,
        ibs_root=ibs_root,
    )
    if not train:
        raise ValueError("No IBS train trajectories matched the split manifest.")
    if not validation:
        raise ValueError("No IBS validation trajectories matched the split manifest.")
    if not test:
        raise ValueError("No IBS test trajectories matched the split manifest.")

    parameters = pretrained.parameters.clone()
    parameters.ensure_support(train, pretrained.knowledge_graph)
    priors = pretrained.parameters.clone()
    priors.ensure_support(train, pretrained.knowledge_graph)
    model = JointSymptomRiskModel(
        knowledge_graph=pretrained.knowledge_graph,
        parameters=parameters,
        treatment_model=pretrained.treatment_model,
        component_config=component_config or pretrained.component_config,
    )
    summary_payload = {
        "pretrained_model_path": str(pretrained_model_path),
        "target_cohort": "ibs_multi_omics",
        "split_manifest_path": str(split_manifest_path),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
    }
    return _train_transfer_model(
        initial_model=model,
        priors=priors,
        train=train,
        validation=validation,
        test=test,
        output_dir=output_dir,
        summary_payload=summary_payload,
        llm_client=llm_client,
        judge_client=judge_client,
        max_report_patients=max_report_patients,
        epochs=epochs,
        learning_rate=learning_rate,
        prior_strength=prior_strength,
        l1_cross_domain=l1_cross_domain,
        lr_decay=lr_decay,
        min_learning_rate_ratio=min_learning_rate_ratio,
        early_stopping_patience=early_stopping_patience,
        min_improvement=min_improvement,
        coupling_weight_scale=coupling_weight_scale,
        coupling_warmup_epochs=coupling_warmup_epochs,
        select_best_by_coupling=select_best_by_coupling,
        coupling_metric_min_improvement=coupling_metric_min_improvement,
        gi_auc_drop_tolerance=gi_auc_drop_tolerance,
        mh_auc_drop_tolerance=mh_auc_drop_tolerance,
        gi_brier_increase_tolerance=gi_brier_increase_tolerance,
        mh_brier_increase_tolerance=mh_brier_increase_tolerance,
        coupling_target_mode=coupling_target_mode,
        coupling_horizon=coupling_horizon,
        coupling_deadzone=coupling_deadzone,
        coupling_direction_scale=coupling_direction_scale,
        coupling_aux_reg_weight=coupling_aux_reg_weight,
        coupling_baseline_mode=coupling_baseline_mode,
        use_meta_coupling_policy=use_meta_coupling_policy,
        llm_preference_weight=llm_preference_weight,
        llm_top_k=llm_top_k,
        llm_preference_refresh_epochs=llm_preference_refresh_epochs,
        llm_preference_lr_scale=llm_preference_lr_scale,
        llm_max_preference_transitions=llm_max_preference_transitions,
        adapt_patients=adapt_patients,
    )


def fine_tune_flaredown_model(
    *,
    pretrained_model_path: str | Path,
    output_dir: str | Path,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    max_flaredown_patients: int | None = None,
    min_observations: int = 2,
    split_seed: int = 0,
    model_seed: int = 0,
    model_seed_scale: float = 1e-3,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    coupling_weight_scale: float = 2.0,
    coupling_warmup_epochs: int = 8,
    select_best_by_coupling: bool = True,
    coupling_metric_min_improvement: float = 1e-3,
    gi_auc_drop_tolerance: float = 0.005,
    mh_auc_drop_tolerance: float = 0.005,
    gi_brier_increase_tolerance: float = 0.002,
    mh_brier_increase_tolerance: float = 0.002,
    component_config: ModelComponentConfig | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> TransferArtifacts:
    pretrained = JointSymptomRiskModel.load(pretrained_model_path)
    train, validation, test, manifest, _trajectories = load_flaredown_transfer_split(
        flaredown_root=flaredown_root,
        max_patients=max_flaredown_patients,
        min_observations=min_observations,
        split_seed=split_seed,
    )
    if not train or not validation or not test:
        raise ValueError("Flaredown split did not resolve to non-empty train/validation/test sets.")

    parameters = pretrained.parameters.clone()
    parameters.ensure_support(train, pretrained.knowledge_graph)
    parameters.apply_seeded_noise(model_seed, scale=model_seed_scale)
    priors = pretrained.parameters.clone()
    priors.ensure_support(train, pretrained.knowledge_graph)
    model = JointSymptomRiskModel(
        knowledge_graph=pretrained.knowledge_graph,
        parameters=parameters,
        treatment_model=pretrained.treatment_model,
        component_config=component_config or pretrained.component_config,
    )
    summary_payload = {
        "pretrained_model_path": str(pretrained_model_path),
        "target_cohort": "flaredown",
        "dataset_root": str(Path(flaredown_root).expanduser()),
        "split_manifest": manifest,
        "split_seed": split_seed,
        "model_seed": model_seed,
        "model_seed_scale": model_seed_scale,
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
    }
    return _train_transfer_model(
        initial_model=model,
        priors=priors,
        train=train,
        validation=validation,
        test=test,
        output_dir=output_dir,
        summary_payload=summary_payload,
        llm_client=llm_client,
        judge_client=judge_client,
        max_report_patients=max_report_patients,
        epochs=epochs,
        learning_rate=learning_rate,
        prior_strength=prior_strength,
        l1_cross_domain=l1_cross_domain,
        lr_decay=lr_decay,
        min_learning_rate_ratio=min_learning_rate_ratio,
        early_stopping_patience=early_stopping_patience,
        min_improvement=min_improvement,
        coupling_weight_scale=coupling_weight_scale,
        coupling_warmup_epochs=coupling_warmup_epochs,
        select_best_by_coupling=select_best_by_coupling,
        coupling_metric_min_improvement=coupling_metric_min_improvement,
        gi_auc_drop_tolerance=gi_auc_drop_tolerance,
        mh_auc_drop_tolerance=mh_auc_drop_tolerance,
        gi_brier_increase_tolerance=gi_brier_increase_tolerance,
        mh_brier_increase_tolerance=mh_brier_increase_tolerance,
        coupling_target_mode=coupling_target_mode,
        coupling_horizon=coupling_horizon,
        coupling_deadzone=coupling_deadzone,
        coupling_direction_scale=coupling_direction_scale,
        coupling_aux_reg_weight=coupling_aux_reg_weight,
        coupling_baseline_mode=coupling_baseline_mode,
        use_meta_coupling_policy=use_meta_coupling_policy,
        llm_preference_weight=llm_preference_weight,
        llm_top_k=llm_top_k,
        llm_preference_refresh_epochs=llm_preference_refresh_epochs,
        llm_preference_lr_scale=llm_preference_lr_scale,
        llm_max_preference_transitions=llm_max_preference_transitions,
        adapt_patients=adapt_patients,
    )


def train_flaredown_model_from_scratch(
    *,
    schema_model_path: str | Path,
    output_dir: str | Path,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    max_flaredown_patients: int | None = None,
    min_observations: int = 2,
    split_seed: int = 0,
    model_seed: int = 0,
    model_seed_scale: float = 1e-3,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    coupling_weight_scale: float = 2.0,
    coupling_warmup_epochs: int = 8,
    select_best_by_coupling: bool = True,
    coupling_metric_min_improvement: float = 1e-3,
    gi_auc_drop_tolerance: float = 0.005,
    mh_auc_drop_tolerance: float = 0.005,
    gi_brier_increase_tolerance: float = 0.002,
    mh_brier_increase_tolerance: float = 0.002,
    component_config: ModelComponentConfig | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> TransferArtifacts:
    schema_model = JointSymptomRiskModel.load(schema_model_path)
    train, validation, test, manifest, _trajectories = load_flaredown_transfer_split(
        flaredown_root=flaredown_root,
        max_patients=max_flaredown_patients,
        min_observations=min_observations,
        split_seed=split_seed,
    )
    if not train or not validation or not test:
        raise ValueError("Flaredown split did not resolve to non-empty train/validation/test sets.")

    parameters = PatientParameters.from_population(train, schema_model.knowledge_graph)
    parameters.ensure_support(train, schema_model.knowledge_graph)
    parameters.apply_seeded_noise(model_seed, scale=model_seed_scale)
    priors = parameters.clone()
    model = JointSymptomRiskModel(
        knowledge_graph=schema_model.knowledge_graph,
        parameters=parameters,
        treatment_model=None,
        component_config=component_config or schema_model.component_config,
    )
    summary_payload = {
        "schema_model_path": str(schema_model_path),
        "target_cohort": "flaredown",
        "training_mode": "scratch",
        "dataset_root": str(Path(flaredown_root).expanduser()),
        "split_manifest": manifest,
        "split_seed": split_seed,
        "model_seed": model_seed,
        "model_seed_scale": model_seed_scale,
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
    }
    return _train_transfer_model(
        initial_model=model,
        priors=priors,
        train=train,
        validation=validation,
        test=test,
        output_dir=output_dir,
        summary_payload=summary_payload,
        llm_client=llm_client,
        judge_client=judge_client,
        max_report_patients=max_report_patients,
        epochs=epochs,
        learning_rate=learning_rate,
        prior_strength=prior_strength,
        l1_cross_domain=l1_cross_domain,
        lr_decay=lr_decay,
        min_learning_rate_ratio=min_learning_rate_ratio,
        early_stopping_patience=early_stopping_patience,
        min_improvement=min_improvement,
        coupling_weight_scale=coupling_weight_scale,
        coupling_warmup_epochs=coupling_warmup_epochs,
        select_best_by_coupling=select_best_by_coupling,
        coupling_metric_min_improvement=coupling_metric_min_improvement,
        gi_auc_drop_tolerance=gi_auc_drop_tolerance,
        mh_auc_drop_tolerance=mh_auc_drop_tolerance,
        gi_brier_increase_tolerance=gi_brier_increase_tolerance,
        mh_brier_increase_tolerance=mh_brier_increase_tolerance,
        coupling_target_mode=coupling_target_mode,
        coupling_horizon=coupling_horizon,
        coupling_deadzone=coupling_deadzone,
        coupling_direction_scale=coupling_direction_scale,
        coupling_aux_reg_weight=coupling_aux_reg_weight,
        coupling_baseline_mode=coupling_baseline_mode,
        use_meta_coupling_policy=use_meta_coupling_policy,
        llm_preference_weight=llm_preference_weight,
        llm_top_k=llm_top_k,
        llm_preference_refresh_epochs=llm_preference_refresh_epochs,
        llm_preference_lr_scale=llm_preference_lr_scale,
        llm_max_preference_transitions=llm_max_preference_transitions,
        adapt_patients=adapt_patients,
    )


def fine_tune_flaredown_suite(
    *,
    pretrained_model_path: str | Path,
    output_dir: str | Path,
    model_seeds: list[int],
    scratch_init: bool = False,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    max_flaredown_patients: int | None = None,
    min_observations: int = 2,
    split_seed: int = 0,
    model_seed_scale: float = 1e-3,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    coupling_weight_scale: float = 2.0,
    coupling_warmup_epochs: int = 8,
    select_best_by_coupling: bool = True,
    coupling_metric_min_improvement: float = 1e-3,
    gi_auc_drop_tolerance: float = 0.005,
    mh_auc_drop_tolerance: float = 0.005,
    gi_brier_increase_tolerance: float = 0.002,
    mh_brier_increase_tolerance: float = 0.002,
    component_config: ModelComponentConfig | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, object]] = []
    for model_seed in model_seeds:
        seed_output = output / f"model_seed_{model_seed}"
        train_one = train_flaredown_model_from_scratch if scratch_init else fine_tune_flaredown_model
        model_path_kwarg = {"schema_model_path" if scratch_init else "pretrained_model_path": pretrained_model_path}
        artifacts = train_one(
            **model_path_kwarg,
            output_dir=seed_output,
            flaredown_root=flaredown_root,
            max_flaredown_patients=max_flaredown_patients,
            min_observations=min_observations,
            split_seed=split_seed,
            model_seed=model_seed,
            model_seed_scale=model_seed_scale,
            epochs=epochs,
            learning_rate=learning_rate,
            prior_strength=prior_strength,
            l1_cross_domain=l1_cross_domain,
            llm_client=llm_client,
            judge_client=judge_client,
            max_report_patients=max_report_patients,
            lr_decay=lr_decay,
            min_learning_rate_ratio=min_learning_rate_ratio,
            early_stopping_patience=early_stopping_patience,
            min_improvement=min_improvement,
            coupling_weight_scale=coupling_weight_scale,
            coupling_warmup_epochs=coupling_warmup_epochs,
            select_best_by_coupling=select_best_by_coupling,
            coupling_metric_min_improvement=coupling_metric_min_improvement,
            gi_auc_drop_tolerance=gi_auc_drop_tolerance,
            mh_auc_drop_tolerance=mh_auc_drop_tolerance,
            gi_brier_increase_tolerance=gi_brier_increase_tolerance,
            mh_brier_increase_tolerance=mh_brier_increase_tolerance,
            component_config=component_config,
            coupling_target_mode=coupling_target_mode,
            coupling_horizon=coupling_horizon,
            coupling_deadzone=coupling_deadzone,
            coupling_direction_scale=coupling_direction_scale,
            coupling_aux_reg_weight=coupling_aux_reg_weight,
            coupling_baseline_mode=coupling_baseline_mode,
            use_meta_coupling_policy=use_meta_coupling_policy,
            llm_preference_weight=llm_preference_weight,
            llm_top_k=llm_top_k,
            llm_preference_refresh_epochs=llm_preference_refresh_epochs,
            llm_preference_lr_scale=llm_preference_lr_scale,
            llm_max_preference_transitions=llm_max_preference_transitions,
            adapt_patients=adapt_patients,
        )
        test_summary = artifacts.evaluation["test"]
        runs.append(
            {
                "model_seed": model_seed,
                "output_dir": str(artifacts.output_dir),
                "best_model_path": str(artifacts.best_model_path),
                "summary_path": str(artifacts.summary_path),
                "recommendation_report": str(artifacts.recommendation_report),
                "loss_plot": str(artifacts.loss_plot),
                "test": asdict(test_summary),
            }
        )
    aggregate = {
        "n_runs": len(runs),
        "mean_test_mh_auc": mean(run["test"]["mh_auc"] for run in runs),
        "mean_test_gi_auc": mean(run["test"]["gi_auc"] for run in runs),
        "mean_test_coupling_spearman": mean(run["test"]["coupling_spearman"] for run in runs),
        "mean_test_coupling_slope": mean(run["test"]["coupling_slope"] for run in runs),
    }
    summary_path = output / "multi_seed_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "target_cohort": "flaredown",
                "pretrained_model_path": str(pretrained_model_path),
                "training_mode": "scratch" if scratch_init else "finetune",
                "flaredown_root": str(Path(flaredown_root).expanduser()),
                "split_seed": split_seed,
                "model_seeds": model_seeds,
                "aggregate": aggregate,
                "runs": runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary_path


def train_transfer_model_from_scratch(
    *,
    pretrained_model_path: str | Path,
    split_manifest_path: str | Path,
    output_dir: str | Path,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    epochs: int = 20,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_report_patients: int = 50,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    llm_preference_weight: float = 0.0,
    llm_top_k: int = 5,
    llm_preference_refresh_epochs: int = 5,
    llm_preference_lr_scale: float = 1.0,
    llm_max_preference_transitions: int | None = None,
    adapt_patients: bool = False,
) -> TransferArtifacts:
    pretrained = JointSymptomRiskModel.load(pretrained_model_path)
    train, validation, test, _manifest, _trajectories = load_ibs_transfer_split(
        split_manifest_path,
        ibs_root=ibs_root,
    )
    if not train or not validation or not test:
        raise ValueError("IBS split manifest did not resolve to non-empty train/validation/test sets.")
    parameters = PatientParameters.from_population(train, pretrained.knowledge_graph)
    parameters.ensure_support(train, pretrained.knowledge_graph)
    priors = parameters.clone()
    model = JointSymptomRiskModel(
        knowledge_graph=pretrained.knowledge_graph,
        parameters=parameters,
        treatment_model=None,
        component_config=pretrained.component_config,
    )
    summary_payload = {
        "pretrained_model_path": str(pretrained_model_path),
        "split_manifest_path": str(split_manifest_path),
        "training_mode": "scratch",
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
    }
    return _train_transfer_model(
        initial_model=model,
        priors=priors,
        train=train,
        validation=validation,
        test=test,
        output_dir=output_dir,
        summary_payload=summary_payload,
        llm_client=llm_client,
        max_report_patients=max_report_patients,
        epochs=epochs,
        learning_rate=learning_rate,
        prior_strength=prior_strength,
        l1_cross_domain=l1_cross_domain,
        lr_decay=lr_decay,
        min_learning_rate_ratio=min_learning_rate_ratio,
        early_stopping_patience=early_stopping_patience,
        min_improvement=min_improvement,
        llm_preference_weight=llm_preference_weight,
        llm_top_k=llm_top_k,
        llm_preference_refresh_epochs=llm_preference_refresh_epochs,
        llm_preference_lr_scale=llm_preference_lr_scale,
        llm_max_preference_transitions=llm_max_preference_transitions,
        adapt_patients=adapt_patients,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained model on Flaredown or IBS trajectories.")
    parser.add_argument("--pretrained-model", required=True, help="Path to the pretrained AI4FoodDB temporal model JSON.")
    parser.add_argument("--target-cohort", choices=("ibs_multi_omics", "flaredown"), default="ibs_multi_omics")
    parser.add_argument("--split-manifest", default=None, help="Path to the IBS patient-level split manifest JSON. Required for --target-cohort ibs_multi_omics.")
    parser.add_argument("--output-dir", required=True, help="Output directory for the fine-tuned model and summary.")
    parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT), help="Root directory for the IBS multi-omics workbooks.")
    parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT), help="Path to the Flaredown CSV export.")
    parser.add_argument("--max-flaredown-patients", type=int, default=None, help="Optional cap on Flaredown patients when --target-cohort flaredown is used.")
    parser.add_argument("--flaredown-min-observations", type=int, default=2, help="Minimum retained Flaredown check-ins per patient.")
    parser.add_argument("--split-seed", type=int, default=0, help="Patient-level split seed for Flaredown.")
    parser.add_argument("--model-seed", type=int, default=0, help="Model initialization seed for Flaredown fine-tuning.")
    parser.add_argument("--model-seeds", default=None, help="Comma-separated Flaredown model seeds for multi-seed fine-tuning. When provided, one run is written per seed.")
    parser.add_argument("--model-seed-scale", type=float, default=1e-3, help="Magnitude of deterministic parameter noise used to realize different model seeds.")
    parser.add_argument("--scratch-init", action="store_true", help="For Flaredown, initialize parameters from Flaredown train patients instead of pretrained weights. The supplied pretrained model is still used as the knowledge-graph/schema template.")
    parser.add_argument("--epochs", type=int, default=20, help="Fine-tuning epochs.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Fine-tuning learning rate.")
    parser.add_argument("--prior-strength", type=float, default=0.02, help="L2-style pull toward pretrained parameters.")
    parser.add_argument("--l1-cross-domain", type=float, default=0.0005, help="Cross-domain shrinkage strength during fine-tuning.")
    parser.add_argument("--coupling-weight-scale", type=float, default=None, help="Final multiplier applied to the coupling auxiliary losses during fine-tuning.")
    parser.add_argument("--coupling-warmup-epochs", type=int, default=None, help="Number of epochs used to linearly ramp coupling loss from its base weight to --coupling-weight-scale.")
    parser.add_argument("--select-best-by-coupling", action="store_true", help="Select the best checkpoint by validation coupling, subject to main-metric guardrails.")
    parser.add_argument("--no-select-best-by-coupling", action="store_true", help="Select transfer checkpoints by validation loss, including for Flaredown.")
    parser.add_argument("--coupling-metric-min-improvement", type=float, default=1e-3, help="Minimum validation coupling improvement required to replace the best checkpoint.")
    parser.add_argument("--gi-auc-drop-tolerance", type=float, default=0.005, help="Maximum allowed validation GI AUC drop when selecting by coupling.")
    parser.add_argument("--mh-auc-drop-tolerance", type=float, default=0.005, help="Maximum allowed validation MH AUC drop when selecting by coupling.")
    parser.add_argument("--gi-brier-increase-tolerance", type=float, default=0.002, help="Maximum allowed validation GI Brier increase when selecting by coupling.")
    parser.add_argument("--mh-brier-increase-tolerance", type=float, default=0.002, help="Maximum allowed validation MH Brier increase when selecting by coupling.")
    parser.add_argument("--coupling-target-mode", choices=("one_step_delta", "lagged_direction"), default="one_step_delta", help="Supervision target used for the GI-to-MH coupling auxiliary objective.")
    parser.add_argument("--coupling-horizon", type=int, default=DEFAULT_COUPLING_HORIZON, help="Future horizon used when --coupling-target-mode lagged_direction is selected.")
    parser.add_argument("--coupling-deadzone", type=float, default=DEFAULT_COUPLING_DEADZONE, help="Absolute future-burden delta below this threshold is ignored by the lagged directional coupling objective.")
    parser.add_argument("--coupling-dir-scale", type=float, default=DEFAULT_COUPLING_DIRECTION_SCALE, help="Scale factor applied before the directional coupling sigmoid.")
    parser.add_argument("--coupling-aux-reg-weight", type=float, default=0.0, help="Optional small regression weight on the lagged future MH burden delta target.")
    parser.add_argument("--adaptive-coupling-loss-weight", type=float, default=DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT, help="Auxiliary logistic loss weight for --cross-domain-direction adaptive. Ignored by fixed coupling directions.")
    parser.add_argument("--coupling-baseline-mode", choices=("current", "past_window_mean"), default="current", help="Baseline burden used when constructing the lagged coupling target.")
    parser.add_argument("--use-meta-coupling-policy", action="store_true", help="Learn a validation-set meta-policy that selects both, gi_to_mh, mh_to_gi, or none per transition.")
    parser.add_argument("--coupling", choices=("off", "on"), default="off", help="Primary coupling knob. off is the default population baseline.")
    parser.add_argument("--disable-cross-domain-coupling", action="store_true", help="Deprecated alias that forces --coupling off.")
    parser.add_argument("--cross-domain-direction", choices=("none", "gi_to_mh", "mh_to_gi", "both", "adaptive"), default="gi_to_mh", help="Direction used only when --coupling on.")
    parser.add_argument("--use-patient-effects", action="store_true", help="Enable Gaussian-partial-pooled patient intercept deviations.")
    parser.add_argument("--patient-effect-prior-scale", type=float, default=0.5, help="Gaussian prior scale for patient intercept deviations.")
    parser.add_argument("--fixed-coupling-coefficient", type=float, default=None, help="Use a pre-estimated, non-learnable direct coupling coefficient. Requires --coupling on.")
    parser.add_argument("--disable-compound-features", action="store_true", help="Ablation: disable direct compound/trigger features.")
    parser.add_argument("--disable-family-features", action="store_true", help="Ablation: disable compound-family features.")
    parser.add_argument("--use-cohort-offsets", action="store_true", help="Opt into cohort-specific offsets. Off by default.")
    parser.add_argument("--disable-cohort-offsets", action="store_true", help="Deprecated alias that keeps cohort-specific offsets off.")
    parser.add_argument("--disable-patient-warmup", action="store_true", help="Disable symptom-history warmup transitions during fine-tuning and evaluation.")
    parser.add_argument("--adapt-patients", action="store_true", help="Opt into sequential online personalization using each patient's labeled prefix.")
    parser.add_argument("--no-adapt-patients", action="store_true", help="Deprecated alias that forces cold-start evaluation.")
    parser.add_argument("--use-llm", action="store_true", help="Use the frozen local LLM for recommendation report generation.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Use a second local LLM pass to judge each exported recommendation.")
    parser.add_argument("--llm-judge-model", default=None, help="Optional model name for the LLM judge. Defaults to the same local model used for --use-llm.")
    parser.add_argument("--llm-train", action="store_true", help="Use the frozen local LLM during training to provide top-K preference supervision.")
    parser.add_argument("--llm-preference-weight", type=float, default=0.2, help="Auxiliary weight for frozen-LLM pairwise preference training.")
    parser.add_argument("--llm-top-k", type=int, default=5, help="Top-K candidate foods passed to the frozen LLM.")
    parser.add_argument("--llm-preference-refresh-epochs", type=int, default=5, help="Refresh frozen-LLM preference cache every N epochs.")
    parser.add_argument("--llm-preference-lr-scale", type=float, default=1.0, help="Learning-rate multiplier for the frozen-LLM preference update.")
    parser.add_argument("--llm-max-preference-transitions", type=int, default=None, help="Optional cap on transitions used to query frozen-LLM preferences.")
    args = parser.parse_args(argv)
    llm_client = FrozenHuggingFaceRecommendationClient() if (args.use_llm or args.llm_train) else None
    judge_client = (
        FrozenHuggingFaceRecommendationClient(
            model=args.llm_judge_model or (llm_client.model if llm_client is not None else "qwen3:8b"),
            system_prompt=(
                "You are a strict reviewer of dietary recommendations. "
                "Judge whether the recommendation is reasonable from the supplied symptoms and predicted risks only. "
                "Be concise and do not invent evidence."
            ),
        )
        if args.use_llm_judge
        else None
    )

    model_seeds = _parse_seed_list(args.model_seeds) if args.model_seeds else None
    coupling_weight_scale = args.coupling_weight_scale
    coupling_warmup_epochs = args.coupling_warmup_epochs
    select_best_by_coupling = args.select_best_by_coupling
    coupling_enabled = args.coupling == "on" and not args.disable_cross_domain_coupling and args.cross_domain_direction != "none"
    component_config_override = replace(
        ModelComponentConfig(),
        use_compound_features=not args.disable_compound_features,
        use_family_features=not args.disable_family_features,
        use_cross_domain_coupling=coupling_enabled,
        cross_domain_direction=args.cross_domain_direction if coupling_enabled else "none",
        use_cohort_offsets=args.use_cohort_offsets and not args.disable_cohort_offsets,
        use_patient_warmup=not args.disable_patient_warmup,
        use_patient_effects=args.use_patient_effects,
        patient_effect_prior_scale=max(args.patient_effect_prior_scale, 1e-6),
        fixed_coupling_coefficient=args.fixed_coupling_coefficient if coupling_enabled else None,
        use_meta_coupling_policy=args.use_meta_coupling_policy and coupling_enabled,
        adaptive_coupling_loss_weight=args.adaptive_coupling_loss_weight,
    )
    adapt_patients = args.adapt_patients and not args.no_adapt_patients
    if args.target_cohort == "flaredown":
        if coupling_weight_scale is None:
            coupling_weight_scale = 2.0
        if coupling_warmup_epochs is None:
            coupling_warmup_epochs = 8
        if not coupling_enabled:
            select_best_by_coupling = False
        elif args.no_select_best_by_coupling:
            select_best_by_coupling = False
        elif not args.select_best_by_coupling:
            select_best_by_coupling = True
    else:
        if coupling_weight_scale is None:
            coupling_weight_scale = 1.0
        if coupling_warmup_epochs is None:
            coupling_warmup_epochs = 1

    if model_seeds is not None:
        if args.target_cohort != "flaredown":
            raise ValueError("--model-seeds is only supported when --target-cohort flaredown is used.")
        summary_path = fine_tune_flaredown_suite(
            pretrained_model_path=args.pretrained_model,
            output_dir=args.output_dir,
            model_seeds=model_seeds,
            scratch_init=args.scratch_init,
            flaredown_root=args.flaredown_root,
            max_flaredown_patients=args.max_flaredown_patients,
            min_observations=args.flaredown_min_observations,
            split_seed=args.split_seed,
            model_seed_scale=args.model_seed_scale,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
            coupling_weight_scale=coupling_weight_scale,
            coupling_warmup_epochs=coupling_warmup_epochs,
            select_best_by_coupling=select_best_by_coupling,
            coupling_metric_min_improvement=args.coupling_metric_min_improvement,
            gi_auc_drop_tolerance=args.gi_auc_drop_tolerance,
            mh_auc_drop_tolerance=args.mh_auc_drop_tolerance,
            gi_brier_increase_tolerance=args.gi_brier_increase_tolerance,
            mh_brier_increase_tolerance=args.mh_brier_increase_tolerance,
            component_config=component_config_override,
            coupling_target_mode=args.coupling_target_mode,
            coupling_horizon=args.coupling_horizon,
            coupling_deadzone=args.coupling_deadzone,
            coupling_direction_scale=args.coupling_dir_scale,
            coupling_aux_reg_weight=args.coupling_aux_reg_weight,
            coupling_baseline_mode=args.coupling_baseline_mode,
            use_meta_coupling_policy=args.use_meta_coupling_policy,
            llm_client=llm_client,
            judge_client=judge_client,
            llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
            llm_top_k=args.llm_top_k,
            llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
            llm_preference_lr_scale=args.llm_preference_lr_scale,
            llm_max_preference_transitions=args.llm_max_preference_transitions,
            adapt_patients=adapt_patients,
        )
        print(f"transfer suite complete: {args.output_dir}")
        print(summary_path)
        return 0

    if args.target_cohort == "ibs_multi_omics":
        if not args.split_manifest:
            raise ValueError("--split-manifest is required when --target-cohort ibs_multi_omics is used.")
        artifacts = fine_tune_transfer_model(
            pretrained_model_path=args.pretrained_model,
            split_manifest_path=args.split_manifest,
            output_dir=args.output_dir,
            ibs_root=args.ibs_root,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
            coupling_weight_scale=coupling_weight_scale,
            coupling_warmup_epochs=coupling_warmup_epochs,
            select_best_by_coupling=select_best_by_coupling,
            coupling_metric_min_improvement=args.coupling_metric_min_improvement,
            gi_auc_drop_tolerance=args.gi_auc_drop_tolerance,
            mh_auc_drop_tolerance=args.mh_auc_drop_tolerance,
            gi_brier_increase_tolerance=args.gi_brier_increase_tolerance,
            mh_brier_increase_tolerance=args.mh_brier_increase_tolerance,
            component_config=component_config_override,
            coupling_target_mode=args.coupling_target_mode,
            coupling_horizon=args.coupling_horizon,
            coupling_deadzone=args.coupling_deadzone,
            coupling_direction_scale=args.coupling_dir_scale,
            coupling_aux_reg_weight=args.coupling_aux_reg_weight,
            coupling_baseline_mode=args.coupling_baseline_mode,
            use_meta_coupling_policy=args.use_meta_coupling_policy,
            llm_client=llm_client,
            judge_client=judge_client,
            llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
            llm_top_k=args.llm_top_k,
            llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
            llm_preference_lr_scale=args.llm_preference_lr_scale,
            llm_max_preference_transitions=args.llm_max_preference_transitions,
            adapt_patients=adapt_patients,
        )
    else:
        if args.scratch_init:
            artifacts = train_flaredown_model_from_scratch(
                schema_model_path=args.pretrained_model,
                output_dir=args.output_dir,
                flaredown_root=args.flaredown_root,
                max_flaredown_patients=args.max_flaredown_patients,
                min_observations=args.flaredown_min_observations,
                split_seed=args.split_seed,
                model_seed=args.model_seed,
                model_seed_scale=args.model_seed_scale,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                prior_strength=args.prior_strength,
                l1_cross_domain=args.l1_cross_domain,
                coupling_weight_scale=coupling_weight_scale,
                coupling_warmup_epochs=coupling_warmup_epochs,
                select_best_by_coupling=select_best_by_coupling,
                coupling_metric_min_improvement=args.coupling_metric_min_improvement,
                gi_auc_drop_tolerance=args.gi_auc_drop_tolerance,
                mh_auc_drop_tolerance=args.mh_auc_drop_tolerance,
                gi_brier_increase_tolerance=args.gi_brier_increase_tolerance,
                mh_brier_increase_tolerance=args.mh_brier_increase_tolerance,
                component_config=component_config_override,
                coupling_target_mode=args.coupling_target_mode,
                coupling_horizon=args.coupling_horizon,
                coupling_deadzone=args.coupling_deadzone,
                coupling_direction_scale=args.coupling_dir_scale,
                coupling_aux_reg_weight=args.coupling_aux_reg_weight,
                coupling_baseline_mode=args.coupling_baseline_mode,
                use_meta_coupling_policy=args.use_meta_coupling_policy,
                llm_client=llm_client,
                judge_client=judge_client,
                llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
                llm_top_k=args.llm_top_k,
                llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
                llm_preference_lr_scale=args.llm_preference_lr_scale,
                llm_max_preference_transitions=args.llm_max_preference_transitions,
                adapt_patients=adapt_patients,
            )
        else:
            artifacts = fine_tune_flaredown_model(
                pretrained_model_path=args.pretrained_model,
                output_dir=args.output_dir,
                flaredown_root=args.flaredown_root,
                max_flaredown_patients=args.max_flaredown_patients,
                min_observations=args.flaredown_min_observations,
                split_seed=args.split_seed,
                model_seed=args.model_seed,
                model_seed_scale=args.model_seed_scale,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                prior_strength=args.prior_strength,
                l1_cross_domain=args.l1_cross_domain,
                coupling_weight_scale=coupling_weight_scale,
                coupling_warmup_epochs=coupling_warmup_epochs,
                select_best_by_coupling=select_best_by_coupling,
                coupling_metric_min_improvement=args.coupling_metric_min_improvement,
                gi_auc_drop_tolerance=args.gi_auc_drop_tolerance,
                mh_auc_drop_tolerance=args.mh_auc_drop_tolerance,
                gi_brier_increase_tolerance=args.gi_brier_increase_tolerance,
                mh_brier_increase_tolerance=args.mh_brier_increase_tolerance,
                component_config=component_config_override,
                coupling_target_mode=args.coupling_target_mode,
                coupling_horizon=args.coupling_horizon,
                coupling_deadzone=args.coupling_deadzone,
                coupling_direction_scale=args.coupling_dir_scale,
                coupling_aux_reg_weight=args.coupling_aux_reg_weight,
                coupling_baseline_mode=args.coupling_baseline_mode,
                use_meta_coupling_policy=args.use_meta_coupling_policy,
                llm_client=llm_client,
                judge_client=judge_client,
                llm_preference_weight=args.llm_preference_weight if args.llm_train else 0.0,
                llm_top_k=args.llm_top_k,
                llm_preference_refresh_epochs=args.llm_preference_refresh_epochs,
                llm_preference_lr_scale=args.llm_preference_lr_scale,
                llm_max_preference_transitions=args.llm_max_preference_transitions,
                adapt_patients=adapt_patients,
            )
    print(f"transfer complete: {artifacts.output_dir}")
    print(artifacts.epoch_loss_log)
    print(artifacts.best_model_path)
    print(artifacts.summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
