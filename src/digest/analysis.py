from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from .data_sources import (
    DEFAULT_AI4FOODDB_ROOT,
    DEFAULT_FLAREDOWN_ROOT,
    DEFAULT_FOODB_ROOT,
    DEFAULT_FOODATLAS_ROOT,
    DEFAULT_FOODNEXTDB_ROOT,
    DEFAULT_IBS_MULTI_OMICS_ROOT,
    DEFAULT_NHANES_ROOT,
    load_ai4fooddb_population_dataset,
    load_ai4fooddb_temporal_population_dataset,
    load_augmented_population_dataset,
    load_flaredown_population_dataset,
    load_foodb_food_items,
    load_ibs_multi_omics_population_dataset,
    load_nhanes_population_dataset,
)
from .evaluation import (
    OffPolicyEvaluationSummary,
    RecommendationOutcomeSummary,
    coupling_prediction_contribution,
    evaluate_model,
    evaluate_recommendation_outcomes,
    evaluate_recommendation_policy_offline,
    residual_coupling_diagnostic,
    train_test_split_by_patient,
)
from .knowledge_graph import MechanisticKnowledgeGraph
from .llm_client import FrozenHuggingFaceRecommendationClient
from .model import (
    DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT,
    DEFAULT_COUPLING_DEADZONE,
    DEFAULT_COUPLING_DIRECTION_SCALE,
    DEFAULT_COUPLING_HORIZON,
    JointSymptomRiskModel,
    ModelComponentConfig,
    PatientParameters,
    _prepare_population_transitions,
    _transition_context,
)
from .recommender import DigestRecommender
from .schemas import ContextFeatures, FoodItem, PatientTrajectory


@dataclass(slots=True, frozen=True)
class DatasetSplit:
    train: list[PatientTrajectory]
    validation: list[PatientTrajectory]
    test: list[PatientTrajectory]


@dataclass(slots=True, frozen=True)
class TrainingCurve:
    epochs: list[int]
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int
    stopped_early: bool = False
    lr_attempt_log: list[dict[str, float | int | bool | str]] | None = None
    stop_reason: str | None = None


@dataclass(slots=True, frozen=True)
class TestRecommendationRecord:
    patient_id: str
    previous_time_index: int
    target_time_index: int
    observed_food: str
    recommended_food: str
    recommended_explanation: str
    selection_source: str
    llm_selection_rationale: str | None
    llm_recommendation: str | None
    llm_judge_evaluation: str | None
    previous_gi: dict[str, float]
    previous_mh: dict[str, float]
    context: dict[str, float]
    ground_truth_gi: dict[str, float]
    ground_truth_mh: dict[str, float]
    predicted_gi: dict[str, float]
    predicted_mh: dict[str, float]


def _food_report_label(food: FoodItem) -> str:
    top_labels = str(food.metadata.get("top_labels") or "").strip()
    if top_labels:
        labels = [label.strip() for label in top_labels.split("|") if label.strip()]
        if labels:
            return ", ".join(labels)
    observed_foods = str(food.metadata.get("foods") or "").strip()
    if observed_foods:
        labels = [label.strip() for label in observed_foods.split("|") if label.strip()]
        if labels:
            return ", ".join(labels)
    return food.name


def _report_explanation_label(explanation: str, *foods: FoodItem) -> str:
    normalized = explanation
    for food in foods:
        label = _food_report_label(food)
        if label != food.name:
            normalized = normalized.replace(food.name, label)
    return normalized


@dataclass(slots=True, frozen=True)
class AnalysisArtifacts:
    output_dir: Path
    split: DatasetSplit
    curve: TrainingCurve
    evaluation: dict[str, EvaluationSummary]
    cohort_evaluation: dict[str, dict[str, EvaluationSummary]]
    prediction_diagnostics: dict[str, dict[str, float]]
    recommendation_outcome_evaluation: RecommendationOutcomeSummary
    sensitivity_analysis: list[dict[str, float | int]]
    off_policy_evaluation: OffPolicyEvaluationSummary
    best_model_path: Path
    recommendation_report: Path
    epoch_loss_log: Path
    plot_paths: list[Path]


def split_by_patient(
    trajectories: list[PatientTrajectory],
    train_ratio: float = 0.7,
    validation_ratio: float = 0.2,
    seed: int = 0,
    *,
    stratify_outcomes: bool = False,
) -> DatasetSplit:
    train, validation, test = train_test_split_by_patient(
        trajectories,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
        stratify_outcomes=stratify_outcomes,
    )
    return DatasetSplit(
        train=train,
        validation=validation,
        test=test,
    )


def _cohort_key(patient_id: str) -> str:
    if patient_id.startswith("flaredown::"):
        return "flaredown"
    if patient_id.startswith("ibs_multi_omics::"):
        return "ibs_multi_omics"
    if patient_id.startswith("ai4fooddb-temporal::"):
        return "ai4fooddb_temporal"
    if patient_id.startswith("ai4fooddb::"):
        return "ai4fooddb"
    return "nhanes"


def _candidate_foods_for_patient(
    anchor_food: FoodItem,
    knowledge_graph: MechanisticKnowledgeGraph,
    food_library: list[FoodItem],
    limit: int = 12,
) -> list[FoodItem]:
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        overlap = set(left).intersection(right)
        if not overlap:
            return 1.0 if left == right and left else 0.0
        dot = sum(left[key] * right[key] for key in overlap)
        left_norm = sum(value * value for value in left.values()) ** 0.5
        right_norm = sum(value * value for value in right.values()) ** 0.5
        return dot / max(left_norm * right_norm, 1e-9)

    target_families = knowledge_graph.family_exposures(anchor_food)
    ranked_candidates: list[tuple[float, FoodItem]] = []
    for food in food_library:
        if food.food_id == anchor_food.food_id:
            continue
        candidate_families = knowledge_graph.family_exposures(food)
        if target_families and candidate_families:
            cosine = _cosine(target_families, candidate_families)
        else:
            cosine = _cosine(anchor_food.compounds, food.compounds)
        ranked_candidates.append((cosine, food))
    ranked_candidates.sort(key=lambda item: item[0], reverse=True)
    unique: dict[str, FoodItem] = {}
    for _score, food in ranked_candidates:
        unique.setdefault(food.food_id, food)
        if len(unique) >= limit:
            break
    return list(unique.values()) or food_library[:limit] or [anchor_food]


def train_with_curves(
    train: list[PatientTrajectory],
    validation: list[PatientTrajectory],
    test: list[PatientTrajectory],
    knowledge_graph: MechanisticKnowledgeGraph,
    food_library: list[FoodItem] | None = None,
    *,
    epochs: int = 40,
    learning_rate: float = 0.001,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.0005,
    lr_decay: float = 0.5,
    min_learning_rate_ratio: float = 1.0 / 512.0,
    early_stopping_patience: int = 5,
    min_improvement: float = 1e-4,
    component_config: ModelComponentConfig | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    adaptive_coupling_loss_weight: float = DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
) -> tuple[JointSymptomRiskModel, TrainingCurve]:
    config = component_config or ModelComponentConfig()
    parameters = PatientParameters.from_population(train, knowledge_graph)
    parameters.ensure_support(train, knowledge_graph)
    priors = parameters.clone()
    priors.ensure_support(train, knowledge_graph)
    model = JointSymptomRiskModel(knowledge_graph=knowledge_graph, parameters=parameters, component_config=config)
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
    best_parameters = parameters.clone()
    stopped_early = False
    stop_reason: str | None = None
    lr_attempt_log: list[dict[str, float | int | bool | str]] = []
    patience_remaining = early_stopping_patience

    def _record_epoch(epoch: int, current_train_loss: float, current_validation_loss: float) -> None:
        nonlocal best_epoch, best_validation, best_parameters, patience_remaining
        epochs_axis.append(epoch)
        train_loss.append(current_train_loss)
        validation_loss.append(current_validation_loss)
        improved = current_validation_loss < (best_validation - min_improvement)
        if improved:
            best_validation = current_validation_loss
            best_epoch = epoch
            best_parameters = model.parameters.clone()
            patience_remaining = early_stopping_patience
        else:
            patience_remaining -= 1

    for epoch in tqdm(range(1, epochs + 1), desc="training", unit="epoch"):
        candidate_lr = learning_rate
        accepted = False
        snapshot = model.parameters.clone()
        while candidate_lr >= learning_rate * min_learning_rate_ratio:
            model.parameters = snapshot.clone()
            model.parameters.train_epoch(
                train_transitions,
                knowledge_graph,
                priors,
                learning_rate=candidate_lr,
                prior_strength=prior_strength,
                l1_cross_domain=l1_cross_domain,
                component_config=config,
                coupling_target_mode=coupling_target_mode,
                coupling_direction_scale=coupling_direction_scale,
                coupling_aux_reg_weight=coupling_aux_reg_weight,
            )
            if config.use_patient_effects:
                model.parameters.update_hierarchical_patient_scales(
                    train_transitions,
                    initial_scale=config.patient_effect_prior_scale,
                )
            current_train_loss = model.training_loss(train)
            current_validation_loss = model.training_loss(validation) if validation else current_train_loss

            validation_ok = current_validation_loss <= best_validation + min_improvement
            lr_attempt_log.append(
                {
                    "epoch": epoch,
                    "learning_rate": candidate_lr,
                    "train_loss": current_train_loss,
                    "validation_loss": current_validation_loss,
                    "accepted": validation_ok,
                    "best_validation_before_attempt": best_validation,
                }
            )
            if validation_ok:
                _record_epoch(epoch, current_train_loss, current_validation_loss)
                accepted = True
                break
            candidate_lr *= lr_decay

        if not accepted:
            model.parameters = best_parameters.clone()
            rejected_train_loss = model.training_loss(train)
            rejected_validation_loss = model.training_loss(validation) if validation else rejected_train_loss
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
            stop_reason = f"early_stopping_patience_epoch_{epoch}"
            break

    best_model = JointSymptomRiskModel(
        knowledge_graph=knowledge_graph,
        parameters=best_parameters,
        component_config=config,
    ).fit_treatment_assignment(
        train,
        candidate_foods=food_library,
    )
    if use_meta_coupling_policy and validation:
        best_model = best_model.fit_meta_coupling_policy(validation)
    return (
        best_model,
        TrainingCurve(
            epochs=epochs_axis,
            train_loss=train_loss,
            validation_loss=validation_loss,
            best_epoch=best_epoch,
            stopped_early=stopped_early,
            lr_attempt_log=lr_attempt_log,
            stop_reason=stop_reason,
        ),
    )


def _plot_losses(curve: TrainingCurve, output_dir: Path) -> Path:
    path = output_dir / "loss_curves.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve.epochs, curve.train_loss, label="train")
    ax.plot(curve.epochs, curve.validation_loss, label="validation")
    ax.axvline(curve.best_epoch, color="black", linestyle="--", linewidth=1, label="best validation epoch")
    ax.set_title("DIGEST Loss Curves")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _write_epoch_loss_log(curve: TrainingCurve, output_dir: Path) -> Path:
    path = output_dir / "epoch_losses.tsv"
    lines = ["epoch\ttrain_loss\tvalidation_loss\tis_best_epoch"]
    for epoch, train_loss, validation_loss in zip(
        curve.epochs,
        curve.train_loss,
        curve.validation_loss,
        strict=False,
    ):
        lines.append(
            f"{epoch}\t{train_loss:.10f}\t{validation_loss:.10f}\t{int(epoch == curve.best_epoch)}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_lr_attempt_log(curve: TrainingCurve, output_dir: Path) -> Path:
    path = output_dir / "lr_attempts.tsv"
    lines = [
        "epoch\tlearning_rate\ttrain_loss\tvalidation_loss\taccepted\tbest_validation_before_attempt"
    ]
    for row in curve.lr_attempt_log or []:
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


def _cohort_subset(trajectories: list[PatientTrajectory], cohort: str) -> list[PatientTrajectory]:
    return [trajectory for trajectory in trajectories if _cohort_key(trajectory.patient_id) == cohort]


def _prediction_diagnostics(
    trajectories: list[PatientTrajectory],
    model: JointSymptomRiskModel,
) -> dict[str, float]:
    gi_values: list[float] = []
    mh_values: list[float] = []
    for trajectory in trajectories:
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        if len(ordered) < 2:
            continue
        adapted = model.adapt_to_patient(PatientTrajectory(patient_id=trajectory.patient_id, observations=[ordered[0]]))
        previous = ordered[0]
        target = ordered[1]
        risk = adapted.predict_next_risk(
            target.food,
            previous.symptoms,
            ContextFeatures(values=_transition_context(previous, target)),
            history=[previous],
        )
        gi_values.extend(risk.gi.values())
        mh_values.extend(risk.mh.values())

    def _stats(values: list[float], prefix: str) -> dict[str, float]:
        if not values:
            return {
                f"{prefix}_mean": 0.0,
                f"{prefix}_std": 0.0,
                f"{prefix}_min": 0.0,
                f"{prefix}_max": 0.0,
            }
        mean_value = sum(values) / len(values)
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        return {
            f"{prefix}_mean": mean_value,
            f"{prefix}_std": variance ** 0.5,
            f"{prefix}_min": min(values),
            f"{prefix}_max": max(values),
        }

    diagnostics = {}
    diagnostics.update(_stats(gi_values, "gi_prediction"))
    diagnostics.update(_stats(mh_values, "mh_prediction"))
    return diagnostics


def _transition_count(trajectories: list[PatientTrajectory]) -> int:
    return sum(max(len(trajectory.observations) - 1, 0) for trajectory in trajectories)


def _evaluation_bucket_definitions() -> dict[str, dict[str, object]]:
    return {
        "proxy_task_recovery": {
            "description": "Metrics on cohorts with proxy-derived or weakly supervised labels. Treat these as task-recovery checks, not biological validation.",
            "cohorts": ["ai4fooddb", "ai4fooddb_temporal", "ibs_multi_omics"],
        },
        "observed_label_evaluation": {
            "description": "Metrics on cohorts with more directly observed symptom labels. Use these for primary predictive claims.",
            "cohorts": ["flaredown", "nhanes"],
        },
        "mechanistic_interpretability_analysis": {
            "description": "Descriptive diagnostics for pathway priors, counterfactual attribution, and sensitivity. Do not read these as held-out predictive validation.",
            "cohorts": [],
        },
    }


def _result_bucket_payload(
    evaluation: dict[str, EvaluationSummary],
    cohort_evaluation: dict[str, dict[str, EvaluationSummary]],
    prediction_diagnostics: dict[str, dict[str, float]],
    sensitivity_analysis: list[dict[str, float | int]],
    *,
    component_config: dict[str, bool],
) -> dict[str, object]:
    payload: dict[str, object] = {}
    for bucket_name, definition in _evaluation_bucket_definitions().items():
        cohorts = list(definition["cohorts"])
        if cohorts:
            payload[bucket_name] = {
                "description": definition["description"],
                "cohorts": cohorts,
                "cohort_evaluation": {
                    split_name: {
                        cohort: asdict(summary)
                        for cohort, summary in summaries.items()
                        if cohort in cohorts
                    }
                    for split_name, summaries in cohort_evaluation.items()
                },
            }
            continue
        payload[bucket_name] = {
            "description": definition["description"],
            "modeling_scope": {
                "component_config": component_config,
                "structural_feature_policy": "pathway_only"
                if (
                    component_config.get("use_pathway_features")
                    and not component_config.get("use_compound_features")
                    and not component_config.get("use_family_features")
                )
                else "mixed_feature_stack",
                "temporal_proxy_policy": "disabled_by_default"
                if not component_config.get("use_temporal_proxy")
                else "enabled",
            },
            "prediction_diagnostics": prediction_diagnostics,
            "sensitivity_analysis": sensitivity_analysis,
            "split_evaluation_context": {name: asdict(summary) for name, summary in evaluation.items()},
        }
    return payload


def _plot_split_summary(evaluation: dict[str, EvaluationSummary], output_dir: Path) -> Path:
    path = output_dir / "split_metric_summary.png"
    labels = list(evaluation.keys())
    gi_auc = [evaluation[label].gi_auc for label in labels]
    mh_auc = [evaluation[label].mh_auc for label in labels]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    ax.bar([value - width / 2 for value in x], gi_auc, width=width, label="GI AUC")
    ax.bar([value + width / 2 for value in x], mh_auc, width=width, label="MH AUC")
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Split-Level AUC Summary")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_test_prediction_distributions(
    model: JointSymptomRiskModel,
    test: list[PatientTrajectory],
    output_dir: Path,
) -> Path:
    gi_values: list[float] = []
    mh_values: list[float] = []
    for trajectory in tqdm(test, desc="collecting test predictions", unit="patient", leave=False):
        if len(trajectory.observations) < 2:
            continue
        adapted = model.adapt_to_patient(PatientTrajectory(patient_id=trajectory.patient_id, observations=[trajectory.observations[0]]))
        previous = trajectory.observations[0]
        target = trajectory.observations[1]
        risk = adapted.predict_next_risk(
            target.food,
            previous.symptoms,
            ContextFeatures(values=_transition_context(previous, target)),
            history=[previous],
        )
        gi_values.extend(risk.gi.values())
        mh_values.extend(risk.mh.values())
    path = output_dir / "test_prediction_distributions.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(gi_values, bins=20, color="#2c7fb8", alpha=0.8)
    axes[0].set_title("GI Predicted Risk Distribution")
    axes[0].set_xlabel("Predicted GI risk")
    axes[1].hist(mh_values, bins=20, color="#d95f0e", alpha=0.8)
    axes[1].set_title("MH Predicted Risk Distribution")
    axes[1].set_xlabel("Predicted MH risk")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_test_burden_scatter(
    model: JointSymptomRiskModel,
    test: list[PatientTrajectory],
    output_dir: Path,
) -> Path:
    predicted: list[float] = []
    observed: list[float] = []
    for trajectory in tqdm(test, desc="collecting burden scatter", unit="patient", leave=False):
        if len(trajectory.observations) < 2:
            continue
        adapted = model.adapt_to_patient(PatientTrajectory(patient_id=trajectory.patient_id, observations=[trajectory.observations[0]]))
        previous = trajectory.observations[0]
        target = trajectory.observations[1]
        risk = adapted.predict_next_risk(
            target.food,
            previous.symptoms,
            ContextFeatures(values=_transition_context(previous, target)),
            history=[previous],
        )
        gi_total, mh_total = risk.aggregate()
        predicted.append(gi_total + mh_total)
        observed.append(sum(target.symptoms.gi.values()) + sum(target.symptoms.mh.values()))
    path = output_dir / "test_burden_scatter.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(predicted, observed, alpha=0.4, s=12, color="#1b9e77")
    ax.set_title("Predicted vs Observed Test Symptom Burden")
    ax.set_xlabel("Predicted joint burden")
    ax.set_ylabel("Observed joint burden")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_test_ground_truth_prevalence(
    test: list[PatientTrajectory],
    output_dir: Path,
) -> Path:
    gi_counts: dict[str, float] = {}
    mh_counts: dict[str, float] = {}
    total = 0
    for trajectory in test:
        if len(trajectory.observations) < 2:
            continue
        total += 1
        target = trajectory.observations[1]
        for symptom, value in target.symptoms.gi.items():
            gi_counts[symptom] = gi_counts.get(symptom, 0.0) + value
        for symptom, value in target.symptoms.mh.items():
            mh_counts[symptom] = mh_counts.get(symptom, 0.0) + value
    labels = list(gi_counts) + list(mh_counts)
    values = [gi_counts[name] / max(total, 1) for name in gi_counts] + [mh_counts[name] / max(total, 1) for name in mh_counts]
    colors = ["#3182bd"] * len(gi_counts) + ["#e6550d"] * len(mh_counts)
    path = output_dir / "test_ground_truth_prevalence.png"
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(labels, values, color=colors)
    ax.set_title("Test Ground-Truth Symptom Prevalence")
    ax.set_ylabel("Prevalence")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _build_test_recommendation_report(
    model: JointSymptomRiskModel,
    test: list[PatientTrajectory],
    output_dir: Path,
    food_library: list[FoodItem] | None = None,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    max_patients: int = 50,
    adapt_patients: bool = False,
) -> Path:
    report: list[dict[str, object]] = []
    limited_test = test[:max_patients]
    candidate_library = food_library or []
    if not candidate_library and limited_test and all(
        trajectory.patient_id.startswith("ai4fooddb-temporal::") or trajectory.patient_id.startswith("flaredown::")
        for trajectory in limited_test
    ):
        observed_foods: dict[str, FoodItem] = {}
        for trajectory in limited_test:
            for observation in trajectory.observations:
                observed_foods.setdefault(observation.food.food_id, observation.food)
        candidate_library = list(observed_foods.values())
    for trajectory in tqdm(limited_test, desc="building test recommendation report", unit="patient", leave=False):
        ordered = sorted(trajectory.observations, key=lambda observation: observation.time_index)
        if len(ordered) < 2:
            continue
        for index, (previous, target) in enumerate(zip(ordered, ordered[1:], strict=False), start=1):
            working_model = (
                model.adapt_to_patient(
                    PatientTrajectory(patient_id=trajectory.patient_id, observations=ordered[:index])
                )
                if adapt_patients
                else model
            )
            recommender = DigestRecommender(model=working_model)
            candidates = _candidate_foods_for_patient(
                previous.food,
                model.knowledge_graph,
                candidate_library or [target.food],
            )
            recommendation = recommender.recommend(
                candidates,
                previous.symptoms,
                ContextFeatures(values=_transition_context(previous, target)),
                history=ordered[:index],
                llm_client=llm_client,
            )
            chosen_score = next(
                (
                    score
                    for score in recommendation.ranked_candidates
                    if score.food.food_id == recommendation.chosen_food.food_id
                ),
                recommendation.ranked_candidates[0],
            )
            llm_text: str | None = None
            if llm_client is not None and llm_client.available():
                prompt = recommender.build_llm_prompt(recommendation, previous.symptoms, previous.context)
                try:
                    llm_text = llm_client.generate(prompt)
                except Exception as exc:
                    llm_text = f"LLM generation failed: {type(exc).__name__}: {exc}"
            judge_text: str | None = None
            if judge_client is not None and judge_client.available():
                judge_prompt = (
                    "Review this diet recommendation for symptom management.\n"
                    f"Previous symptoms GI={json.dumps(previous.symptoms.gi, sort_keys=True)} "
                    f"MH={json.dumps(previous.symptoms.mh, sort_keys=True)}.\n"
                    f"Observed next food: {_food_report_label(target.food)}.\n"
                    f"Recommended food: {_food_report_label(recommendation.chosen_food)}.\n"
                    f"Selection source: {recommendation.selection_source}.\n"
                    f"Predicted GI risk: {json.dumps(chosen_score.risk.gi, sort_keys=True)}.\n"
                    f"Predicted MH risk: {json.dumps(chosen_score.risk.mh, sort_keys=True)}.\n"
                    "Answer in 2 lines max: first line 'verdict: reasonable' or "
                    "'verdict: questionable'; second line a brief justification."
                )
                try:
                    judge_text = judge_client.generate(judge_prompt)
                except Exception as exc:
                    judge_text = f"LLM judge failed: {type(exc).__name__}: {exc}"
            record = TestRecommendationRecord(
                patient_id=trajectory.patient_id,
                previous_time_index=previous.time_index,
                target_time_index=target.time_index,
                observed_food=_food_report_label(target.food),
                recommended_food=_food_report_label(recommendation.chosen_food),
                recommended_explanation=_report_explanation_label(
                    recommendation.explanation,
                    target.food,
                    recommendation.chosen_food,
                ),
                selection_source=recommendation.selection_source,
                llm_selection_rationale=recommendation.llm_rationale,
                llm_recommendation=llm_text,
                llm_judge_evaluation=judge_text,
                previous_gi=previous.symptoms.gi,
                previous_mh=previous.symptoms.mh,
                context=previous.context.values,
                ground_truth_gi=target.symptoms.gi,
                ground_truth_mh=target.symptoms.mh,
                predicted_gi=chosen_score.risk.gi,
                predicted_mh=chosen_score.risk.mh,
            )
            report.append(asdict(record))

    path = output_dir / "test_recommendations.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def run_full_analysis(
    output_dir: str | Path,
    *,
    nhanes_root: str | Path = DEFAULT_NHANES_ROOT,
    ai4fooddb_root: str | Path = DEFAULT_AI4FOODDB_ROOT,
    flaredown_root: str | Path = DEFAULT_FLAREDOWN_ROOT,
    foodnextdb_root: str | Path = DEFAULT_FOODNEXTDB_ROOT,
    foodb_root: str | Path = DEFAULT_FOODB_ROOT,
    foodatlas_root: str | Path = DEFAULT_FOODATLAS_ROOT,
    ibs_root: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    max_patients: int | None = None,
    max_ai4fooddb_patients: int | None = None,
    max_flaredown_patients: int | None = None,
    max_ibs_patients: int | None = None,
    split_seed: int = 0,
    include_ai4fooddb: bool = False,
    temporal_ai4fooddb: bool = False,
    ai4fooddb_only: bool = False,
    flaredown_only: bool = False,
    dataset: str | None = None,
    epochs: int = 40,
    foodb_compound_limit: int = 5000,
    candidate_food_limit: int = 3000,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    judge_client: FrozenHuggingFaceRecommendationClient | None = None,
    skip_off_policy: bool = False,
    skip_report: bool = False,
    skip_plots: bool = False,
    use_cohort_offsets: bool = False,
    use_compound_features: bool = True,
    use_family_features: bool = True,
    disable_cohort_offsets: bool = False,
    coupling: str = "off",
    cross_domain_direction: str = "gi_to_mh",
    disable_cross_domain_coupling: bool = False,
    use_patient_effects: bool = False,
    patient_effect_prior_scale: float = 0.5,
    fixed_coupling_coefficient: float | None = None,
    coupling_target_mode: str = "one_step_delta",
    coupling_horizon: int = DEFAULT_COUPLING_HORIZON,
    coupling_deadzone: float = DEFAULT_COUPLING_DEADZONE,
    coupling_direction_scale: float = DEFAULT_COUPLING_DIRECTION_SCALE,
    coupling_aux_reg_weight: float = 0.0,
    adaptive_coupling_loss_weight: float = DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT,
    coupling_baseline_mode: str = "current",
    use_meta_coupling_policy: bool = False,
    final_test: bool = False,
    outcome_stratification: bool = False,
) -> AnalysisArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    flag_count = sum(bool(value) for value in (ai4fooddb_only, flaredown_only, include_ai4fooddb))
    if dataset is not None and flag_count:
        raise ValueError("Use either --dataset or the legacy dataset flags, not both.")
    if ai4fooddb_only and flaredown_only:
        raise ValueError("Choose either AI4FoodDB-only or Flaredown-only analysis, not both.")

    if dataset == "flaredown" or flaredown_only:
        print("loading Flaredown longitudinal trajectories with observed GI/MH labels...")
        trajectories = load_flaredown_population_dataset(
            flaredown_root,
            max_patients=max_flaredown_patients,
        )
    elif dataset == "ibs_multi_omics":
        print("loading IBS multi-omics trajectories with proxy labels...")
        trajectories = load_ibs_multi_omics_population_dataset(ibs_root)
        if max_ibs_patients is not None:
            trajectories = trajectories[:max_ibs_patients]
    elif dataset in {"ai4fooddb", "ai4fooddb_temporal"} or ai4fooddb_only:
        use_temporal = temporal_ai4fooddb or dataset == "ai4fooddb_temporal"
        if use_temporal:
            print("loading AI4FoodDB temporal trajectories with FoodNExtDB meal labels...")
            trajectories = load_ai4fooddb_temporal_population_dataset(
                ai4fooddb_root,
                foodnextdb_root,
                max_patients=max_ai4fooddb_patients,
            )
        else:
            print("loading AI4FoodDB proxy-diet trajectories (non-temporal)...")
            trajectories = load_ai4fooddb_population_dataset(
                ai4fooddb_root,
                max_patients=max_ai4fooddb_patients,
            )
    elif include_ai4fooddb:
        print("loading augmented NHANES + AI4FoodDB trajectories...")
        trajectories = load_augmented_population_dataset(
            nhanes_root_dir=nhanes_root,
            ai4fooddb_root_dir=ai4fooddb_root,
            foodnextdb_root_dir=foodnextdb_root,
            foodb_root_dir=foodb_root,
            max_nhanes_patients=max_patients,
            max_ai4fooddb_patients=max_ai4fooddb_patients,
            temporal_ai4fooddb=temporal_ai4fooddb,
        )
    else:
        print("loading NHANES trajectories...")
        trajectories = load_nhanes_population_dataset(nhanes_root, max_patients=max_patients, foodb_root=foodb_root)
    split = split_by_patient(
        trajectories,
        train_ratio=0.7,
        validation_ratio=0.2,
        seed=split_seed,
        stratify_outcomes=outcome_stratification,
    )
    print("building knowledge graph...")
    knowledge_graph = MechanisticKnowledgeGraph.from_foodb_compounds(
        foodb_root,
        compound_limit=foodb_compound_limit,
        foodatlas_root=foodatlas_root,
    )
    print("loading candidate food library...")
    food_library = load_foodb_food_items(foodb_root, limit_foods=candidate_food_limit)

    print("training model...")
    coupling_enabled = coupling == "on" and not disable_cross_domain_coupling and cross_domain_direction != "none"
    component_config = ModelComponentConfig(
        use_compound_features=use_compound_features,
        use_family_features=use_family_features,
        use_cohort_offsets=use_cohort_offsets and not disable_cohort_offsets,
        use_cross_domain_coupling=coupling_enabled,
        cross_domain_direction=cross_domain_direction if coupling_enabled else "none",
        use_patient_effects=use_patient_effects,
        patient_effect_prior_scale=patient_effect_prior_scale,
        fixed_coupling_coefficient=fixed_coupling_coefficient if coupling_enabled else None,
        adaptive_coupling_loss_weight=adaptive_coupling_loss_weight,
    )
    model, curve = train_with_curves(
        split.train,
        split.validation,
        split.test if final_test else [],
        knowledge_graph,
        food_library=food_library,
        epochs=epochs,
        component_config=component_config,
        coupling_target_mode=coupling_target_mode,
        coupling_horizon=coupling_horizon,
        coupling_deadzone=coupling_deadzone,
        coupling_direction_scale=coupling_direction_scale,
        coupling_aux_reg_weight=coupling_aux_reg_weight,
        coupling_baseline_mode=coupling_baseline_mode,
        use_meta_coupling_policy=use_meta_coupling_policy,
    )

    print("evaluating train/validation splits..." if not final_test else "evaluating train/validation/test splits...")
    evaluation_kwargs = {
        "coupling_target_mode": coupling_target_mode,
        "coupling_horizon": coupling_horizon,
        "coupling_deadzone": coupling_deadzone,
        "coupling_baseline_mode": coupling_baseline_mode,
    }
    evaluation_splits = {
        "train": split.train,
        "validation": split.validation,
    }
    if final_test:
        evaluation_splits["test"] = split.test
    evaluation = {
        name: evaluate_model(items, model, method_name=name, **evaluation_kwargs)
        for name, items in evaluation_splits.items()
    }
    coupling_contribution = {
        split_name: coupling_prediction_contribution(trajectories_for_split, model)
        for split_name, trajectories_for_split in evaluation_splits.items()
        if split_name != "train"
    }
    residual_direction = {
        split_name: residual_coupling_diagnostic(trajectories_for_split, model)
        for split_name, trajectories_for_split in evaluation_splits.items()
    }
    cohort_evaluation: dict[str, dict[str, EvaluationSummary]] = {}
    for split_name, trajectories_for_split in evaluation_splits.items():
        cohort_evaluation[split_name] = {}
        for cohort in ("nhanes", "ai4fooddb", "ai4fooddb_temporal", "ibs_multi_omics", "flaredown"):
            subset = _cohort_subset(trajectories_for_split, cohort)
            if subset:
                cohort_evaluation[split_name][cohort] = evaluate_model(
                    subset,
                    model,
                    method_name=f"{split_name}_{cohort}",
                    **evaluation_kwargs,
                )
    prediction_diagnostics = {
        name: _prediction_diagnostics(items, model)
        for name, items in evaluation_splits.items()
    }
    if skip_off_policy or not final_test:
        print("skipping offline policy evaluation")
        off_policy_evaluation = OffPolicyEvaluationSummary(
            direct_method_cost=0.0,
            ips_cost=0.0,
            self_normalized_ips_cost=0.0,
            doubly_robust_cost=0.0,
            effective_sample_size=0.0,
            num_trajectories=0,
        )
    else:
        print("running offline policy evaluation...")
        off_policy_evaluation = evaluate_recommendation_policy_offline(
            split.test,
            model,
            behavior_trajectories=split.train,
            food_library=food_library,
        )
    if final_test:
        print("evaluating followed-vs-ignored recommendation outcomes...")
        recommendation_outcome_evaluation, sensitivity_analysis = evaluate_recommendation_outcomes(
            split.test,
            model,
            food_library=food_library,
        )
    else:
        recommendation_outcome_evaluation = RecommendationOutcomeSummary(
            joint_symptom_reduction_rate=0.0,
            gi_symptom_reduction_rate=0.0,
            mh_symptom_reduction_rate=0.0,
            followed_mean_joint_burden=0.0,
            ignored_mean_joint_burden=0.0,
            followed_mean_gi_burden=0.0,
            ignored_mean_gi_burden=0.0,
            followed_mean_mh_burden=0.0,
            ignored_mean_mh_burden=0.0,
            ipw_joint_symptom_reduction_rate=0.0,
            ipw_gi_symptom_reduction_rate=0.0,
            ipw_mh_symptom_reduction_rate=0.0,
            mean_follow_propensity=0.0,
            followed_count=0,
            ignored_count=0,
        )
        sensitivity_analysis = []

    if skip_plots:
        print("skipping plot generation")
        plot_paths = []
    else:
        print("generating plots...")
        plot_paths = [_plot_losses(curve, output), _plot_split_summary(evaluation, output)]
        if final_test:
            plot_paths.extend([
                _plot_test_prediction_distributions(model, split.test, output),
                _plot_test_burden_scatter(model, split.test, output),
                _plot_test_ground_truth_prevalence(split.test, output),
            ])
    epoch_loss_log = _write_epoch_loss_log(curve, output)
    lr_attempt_log = _write_lr_attempt_log(curve, output)
    if skip_report or not final_test:
        print("skipping recommendation report")
        recommendation_report = output / "test_recommendations.skipped.json"
        recommendation_report.write_text("[]\n", encoding="utf-8")
    else:
        print("building recommendation report...")
        recommendation_report = _build_test_recommendation_report(
            model,
            split.test,
            output,
            food_library,
            llm_client=llm_client,
            judge_client=judge_client,
        )
    print("saving model and summary...")
    best_model_path = model.save(output / "best_model.json")

    summary_payload = {
        "split_sizes": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "split_transition_counts": {
            "train": _transition_count(split.train),
            "validation": _transition_count(split.validation),
            "test": _transition_count(split.test),
        },
        "best_epoch": curve.best_epoch,
        "stopped_early": curve.stopped_early,
        "stop_reason": curve.stop_reason,
        "methodology": {
            "component_config": model.component_config.to_dict(),
            "leakage_policy": {
                "label_blind_patient_split": not outcome_stratification,
                "final_test_evaluated": final_test,
                "selection_mode": not final_test,
                "test_labels_used_after_assignment": final_test,
                "test_patient_count_disclosed": len(split.test),
            },
            "coupling_knob": {
                "value": "on" if model.component_config.use_cross_domain_coupling else "off",
                "direction": model.component_config.cross_domain_direction,
            },
            "population_patient_policy": {
                "patient_effects_enabled": model.component_config.use_patient_effects,
                "patient_effect_prior_scale": model.component_config.patient_effect_prior_scale,
                "learned_patient_scales": {
                    "gi": model.parameters.patient_scale_gi,
                    "mh": model.parameters.patient_scale_mh,
                    "gi_burden": model.parameters.patient_scale_gi_burden,
                    "mh_burden": model.parameters.patient_scale_mh_burden,
                },
                "evaluation_mode": "cold_start_population",
            },
            "coupling_definition": (
                "Coupling is the learned cross-domain effect of prior GI burden on future MH risk "
                "and/or prior MH burden on future GI risk, implemented through explicit lagged "
                "cross-domain features and auxiliary coupling losses."
            ),
            "coupling_training": {
                "target_mode": coupling_target_mode,
                "horizon": coupling_horizon,
                "deadzone": coupling_deadzone,
                "direction_scale": coupling_direction_scale,
                "aux_reg_weight": coupling_aux_reg_weight,
                "baseline_mode": coupling_baseline_mode,
                "meta_coupling_policy_enabled": use_meta_coupling_policy,
            },
            "result_bucket_note": (
                "Interpret AI4FoodDB and IBS multi-omics metrics as proxy-task recovery, "
                "Flaredown/NHANES metrics as observed-label evaluation, and diagnostics/ablations as mechanistic interpretability analysis."
            ),
        },
        "best_model_path": str(best_model_path),
        "epoch_loss_log": str(epoch_loss_log),
        "lr_attempt_log": str(lr_attempt_log),
        "evaluation": {name: asdict(summary) for name, summary in evaluation.items()},
        "coupling_prediction_contribution": coupling_contribution,
        "residual_coupling_diagnostic": residual_direction,
        "cohort_evaluation": {
            split_name: {cohort: asdict(summary) for cohort, summary in summaries.items()}
            for split_name, summaries in cohort_evaluation.items()
        },
        "prediction_diagnostics": prediction_diagnostics,
        "result_buckets": _result_bucket_payload(
            evaluation,
            cohort_evaluation,
            prediction_diagnostics,
            [asdict(item) for item in sensitivity_analysis],
            component_config=model.component_config.to_dict(),
        ),
        "recommendation_outcome_evaluation": asdict(recommendation_outcome_evaluation),
        "sensitivity_analysis": [asdict(item) for item in sensitivity_analysis],
        "off_policy_evaluation": asdict(off_policy_evaluation),
        "policy_fragility": {
            "effective_sample_size_fraction": (
                off_policy_evaluation.effective_sample_size / max(off_policy_evaluation.num_trajectories, 1)
            ),
            "low_effective_sample_warning": (
                off_policy_evaluation.num_trajectories > 0
                and off_policy_evaluation.effective_sample_size < max(10.0, 0.5 * off_policy_evaluation.num_trajectories)
            ),
        },
        "plots": [str(path) for path in plot_paths],
        "recommendation_report": str(recommendation_report),
    }
    (output / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return AnalysisArtifacts(
        output_dir=output,
        split=split,
        curve=curve,
        evaluation=evaluation,
        cohort_evaluation=cohort_evaluation,
        prediction_diagnostics=prediction_diagnostics,
        recommendation_outcome_evaluation=recommendation_outcome_evaluation,
        sensitivity_analysis=[asdict(item) for item in sensitivity_analysis],
        off_policy_evaluation=off_policy_evaluation,
        best_model_path=best_model_path,
        recommendation_report=recommendation_report,
        epoch_loss_log=epoch_loss_log,
        plot_paths=plot_paths,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DIGEST training analysis and generate plots.")
    parser.add_argument("--output-dir", default="artifacts/analysis", help="Directory for plots and reports.")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional cap on number of NHANES patients.")
    parser.add_argument("--include-ai4fooddb", action="store_true", help="Pool AI4FoodDB trajectories with NHANES. Pair with --temporal-ai4fooddb to use FoodNExtDB meal labels instead of proxy diet exposures.")
    parser.add_argument("--temporal-ai4fooddb", action="store_true", help="Use day-level AI4FoodDB trajectories with FoodNExtDB meal labels, inferred GI proxy targets, and observed daily stress labels from the wearable/stress streams.")
    parser.add_argument("--ai4fooddb-only", action="store_true", help="Train/evaluate on AI4FoodDB only instead of NHANES or pooled cohorts. Without --temporal-ai4fooddb this uses the coarse proxy-diet two-visit loader.")
    parser.add_argument("--flaredown-only", action="store_true", help="Train/evaluate on Flaredown only using observed self-tracked GI and MH symptoms with coarse trigger exposures.")
    parser.add_argument("--dataset", choices=("nhanes", "ai4fooddb", "ai4fooddb_temporal", "ibs_multi_omics", "flaredown"), default=None, help="Train/validate/test on exactly one selected dataset. Replaces legacy --*-only flags.")
    parser.add_argument("--nhanes-root", default=str(DEFAULT_NHANES_ROOT), help="Root directory for NHANES files.")
    parser.add_argument("--ai4fooddb-root", default=str(DEFAULT_AI4FOODDB_ROOT), help="Root directory for AI4FoodDB files.")
    parser.add_argument("--foodnextdb-root", default=str(DEFAULT_FOODNEXTDB_ROOT), help="Root directory for FoodNExtDB participant folders.")
    parser.add_argument("--foodb-root", default=str(DEFAULT_FOODB_ROOT), help="Root directory for FooDB JSON files.")
    parser.add_argument("--foodatlas-root", default=str(DEFAULT_FOODATLAS_ROOT), help="Root directory for FoodAtlas files.")
    parser.add_argument("--flaredown-root", default=str(DEFAULT_FLAREDOWN_ROOT), help="Path to the Flaredown CSV export.")
    parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT), help="Root directory for IBS multi-omics workbooks.")
    parser.add_argument("--max-ai4fooddb-patients", type=int, default=None, help="Optional cap on number of AI4FoodDB patients when pooled.")
    parser.add_argument("--max-flaredown-patients", type=int, default=None, help="Optional cap on number of Flaredown patients when using --flaredown-only.")
    parser.add_argument("--max-ibs-patients", type=int, default=None, help="Optional cap on number of IBS multi-omics patients when using --dataset ibs_multi_omics.")
    parser.add_argument("--split-seed", type=int, default=0, help="Patient-level train/validation/test split seed.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--foodb-compound-limit", type=int, default=5000, help="Compound rows to scan from FooDB.")
    parser.add_argument("--candidate-food-limit", type=int, default=3000, help="Candidate food library size for policy evaluation and reporting.")
    parser.add_argument("--use-llm", action="store_true", help="Let a local OpenAI-compatible LLM endpoint choose among top model-ranked candidates for the report and generate recommendation text.")
    parser.add_argument("--use-llm-judge", action="store_true", help="Run an optional post-hoc local LLM judge over each exported recommendation report row.")
    parser.add_argument("--llm-judge-model", default=None, help="Optional model name for the LLM judge. Defaults to the same local model used for --use-llm.")
    parser.add_argument("--skip-off-policy", action="store_true", help="Skip offline policy evaluation.")
    parser.add_argument("--skip-report", action="store_true", help="Skip test recommendation report generation.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip plot generation.")
    parser.add_argument("--final-test", action="store_true", help="Explicitly unlock the held-out test split. Without this flag, only train/validation outputs are computed.")
    parser.add_argument("--outcome-stratification", action="store_true", help="Opt into outcome-aware patient stratification. Off by default for strict leakage control.")
    parser.add_argument("--disable-compound-features", action="store_true", help="Ablation: disable direct compound/trigger features.")
    parser.add_argument("--disable-family-features", action="store_true", help="Ablation: disable compound-family features.")
    parser.add_argument("--use-cohort-offsets", action="store_true", help="Opt into cohort-specific offsets. Off by default for the strict population model.")
    parser.add_argument("--disable-cohort-offsets", action="store_true", help="Deprecated alias that keeps cohort-specific offsets off.")
    parser.add_argument("--coupling", choices=("off", "on"), default="off", help="Primary coupling knob. off is the default population baseline; on enables the selected fixed direction.")
    parser.add_argument("--disable-cross-domain-coupling", action="store_true", help="Deprecated alias that forces --coupling off.")
    parser.add_argument("--cross-domain-direction", choices=("none", "gi_to_mh", "mh_to_gi", "both", "adaptive"), default="gi_to_mh", help="Direction used only when --coupling on.")
    parser.add_argument("--use-patient-effects", action="store_true", help="Enable Gaussian-partial-pooled patient intercept deviations. Off by default for strict population evaluation.")
    parser.add_argument("--patient-effect-prior-scale", type=float, default=0.5, help="Gaussian prior scale for patient intercept deviations; smaller values impose stronger pooling.")
    parser.add_argument("--fixed-coupling-coefficient", type=float, default=None, help="Use a pre-estimated, non-learnable direct coupling coefficient. Requires --coupling on.")
    parser.add_argument("--coupling-target-mode", choices=("one_step_delta", "lagged_direction"), default="one_step_delta", help="Coupling auxiliary target. lagged_direction predicts whether future MH burden rises after a GI signal.")
    parser.add_argument("--coupling-horizon", type=int, default=DEFAULT_COUPLING_HORIZON, help="Future horizon used for lagged directional coupling.")
    parser.add_argument("--coupling-deadzone", type=float, default=DEFAULT_COUPLING_DEADZONE, help="Future burden delta below this threshold is ignored by lagged directional coupling.")
    parser.add_argument("--coupling-dir-scale", type=float, default=DEFAULT_COUPLING_DIRECTION_SCALE, help="Scale applied before the directional coupling sigmoid.")
    parser.add_argument("--coupling-aux-reg-weight", type=float, default=0.0, help="Optional regression weight on future MH burden delta for lagged coupling.")
    parser.add_argument("--adaptive-coupling-loss-weight", type=float, default=DEFAULT_ADAPTIVE_COUPLING_LOSS_WEIGHT, help="Auxiliary logistic loss weight for --cross-domain-direction adaptive. Ignored by fixed coupling directions.")
    parser.add_argument("--coupling-baseline-mode", choices=("current", "past_window_mean"), default="current", help="Baseline burden for lagged coupling target construction.")
    parser.add_argument("--use-meta-coupling-policy", action="store_true", help="Learn a validation-set meta-policy that selects both, gi_to_mh, mh_to_gi, or none per transition.")
    args = parser.parse_args(argv)

    llm_client = FrozenHuggingFaceRecommendationClient() if args.use_llm else None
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
    artifacts = run_full_analysis(
        args.output_dir,
        max_patients=args.max_patients,
        nhanes_root=args.nhanes_root,
        ai4fooddb_root=args.ai4fooddb_root,
        flaredown_root=args.flaredown_root,
        ibs_root=args.ibs_root,
        foodnextdb_root=args.foodnextdb_root,
        foodb_root=args.foodb_root,
        foodatlas_root=args.foodatlas_root,
        max_ai4fooddb_patients=args.max_ai4fooddb_patients,
        max_flaredown_patients=args.max_flaredown_patients,
        max_ibs_patients=args.max_ibs_patients,
        split_seed=args.split_seed,
        include_ai4fooddb=args.include_ai4fooddb,
        temporal_ai4fooddb=args.temporal_ai4fooddb,
        ai4fooddb_only=args.ai4fooddb_only,
        flaredown_only=args.flaredown_only,
        dataset=args.dataset,
        epochs=args.epochs,
        foodb_compound_limit=args.foodb_compound_limit,
        candidate_food_limit=args.candidate_food_limit,
        llm_client=llm_client,
        judge_client=judge_client,
        skip_off_policy=args.skip_off_policy,
        skip_report=args.skip_report,
        skip_plots=args.skip_plots,
        final_test=args.final_test,
        outcome_stratification=args.outcome_stratification,
        use_compound_features=not args.disable_compound_features,
        use_family_features=not args.disable_family_features,
        use_cohort_offsets=args.use_cohort_offsets,
        disable_cohort_offsets=args.disable_cohort_offsets,
        coupling=args.coupling,
        disable_cross_domain_coupling=args.disable_cross_domain_coupling,
        cross_domain_direction=args.cross_domain_direction,
        use_patient_effects=args.use_patient_effects,
        patient_effect_prior_scale=args.patient_effect_prior_scale,
        fixed_coupling_coefficient=args.fixed_coupling_coefficient,
        coupling_target_mode=args.coupling_target_mode,
        coupling_horizon=args.coupling_horizon,
        coupling_deadzone=args.coupling_deadzone,
        coupling_direction_scale=args.coupling_dir_scale,
        coupling_aux_reg_weight=args.coupling_aux_reg_weight,
        adaptive_coupling_loss_weight=args.adaptive_coupling_loss_weight,
        coupling_baseline_mode=args.coupling_baseline_mode,
        use_meta_coupling_policy=args.use_meta_coupling_policy,
    )
    print(f"analysis complete: {artifacts.output_dir}")
    for path in artifacts.plot_paths:
        print(path)
    print(artifacts.epoch_loss_log)
    print(artifacts.best_model_path)
    print(artifacts.output_dir / "summary.json")
    print(artifacts.recommendation_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
