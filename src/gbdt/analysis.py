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
    DEFAULT_FOODB_ROOT,
    DEFAULT_FOODATLAS_ROOT,
    DEFAULT_NHANES_ROOT,
    load_foodb_food_items,
    load_nhanes_population_dataset,
)
from .evaluation import (
    OffPolicyEvaluationSummary,
    RecommendationOutcomeSummary,
    evaluate_model,
    evaluate_recommendation_outcomes,
    evaluate_recommendation_policy_offline,
)
from .knowledge_graph import MechanisticKnowledgeGraph
from .llm_client import FrozenHuggingFaceRecommendationClient
from .model import JointSymptomRiskModel, PatientParameters, _prepare_population_transitions
from .recommender import GBDTRecommender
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


@dataclass(slots=True, frozen=True)
class TestRecommendationRecord:
    patient_id: str
    observed_food: str
    recommended_food: str
    recommended_explanation: str
    llm_recommendation: str | None
    previous_gi: dict[str, float]
    previous_mh: dict[str, float]
    context: dict[str, float]
    ground_truth_gi: dict[str, float]
    ground_truth_mh: dict[str, float]
    predicted_gi: dict[str, float]
    predicted_mh: dict[str, float]


@dataclass(slots=True, frozen=True)
class AnalysisArtifacts:
    output_dir: Path
    split: DatasetSplit
    curve: TrainingCurve
    evaluation: dict[str, EvaluationSummary]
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
) -> DatasetSplit:
    total = len(trajectories)
    train_end = int(total * train_ratio)
    validation_end = train_end + int(total * validation_ratio)
    return DatasetSplit(
        train=trajectories[:train_end],
        validation=trajectories[train_end:validation_end],
        test=trajectories[validation_end:],
    )


def _candidate_foods_for_patient(
    anchor_food: FoodItem,
    knowledge_graph: MechanisticKnowledgeGraph,
    food_library: list[FoodItem],
    limit: int = 12,
) -> list[FoodItem]:
    target_families = knowledge_graph.family_exposures(anchor_food)
    if not target_families:
        return food_library[:limit] or [anchor_food]
    ranked_candidates: list[tuple[float, FoodItem]] = []
    target_norm = sum(value * value for value in target_families.values()) ** 0.5
    for food in food_library:
        candidate_families = knowledge_graph.family_exposures(food)
        if not candidate_families:
            continue
        overlap = set(target_families).intersection(candidate_families)
        if not overlap:
            continue
        dot = sum(target_families[key] * candidate_families[key] for key in overlap)
        candidate_norm = sum(value * value for value in candidate_families.values()) ** 0.5
        cosine = dot / max(target_norm * candidate_norm, 1e-9)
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
    learning_rate: float = 0.005,
    prior_strength: float = 0.02,
    l1_cross_domain: float = 0.002,
) -> tuple[JointSymptomRiskModel, TrainingCurve]:
    parameters = PatientParameters.from_population(train, knowledge_graph)
    parameters.ensure_support(train, knowledge_graph)
    priors = parameters.clone()
    priors.ensure_support(train, knowledge_graph)
    model = JointSymptomRiskModel(knowledge_graph=knowledge_graph, parameters=parameters)
    train_transitions = _prepare_population_transitions(train)

    epochs_axis: list[int] = []
    train_loss: list[float] = []
    validation_loss: list[float] = []
    best_epoch = 1
    best_validation = float("inf")
    best_parameters = parameters.clone()
    last_validation_loss: float | None = None
    stopped_early = False

    def _record_epoch(epoch: int, current_train_loss: float, current_validation_loss: float) -> None:
        nonlocal best_epoch, best_validation, best_parameters, last_validation_loss
        epochs_axis.append(epoch)
        train_loss.append(current_train_loss)
        validation_loss.append(current_validation_loss)
        last_validation_loss = current_validation_loss
        if current_validation_loss < best_validation:
            best_validation = current_validation_loss
            best_epoch = epoch
            best_parameters = model.parameters.clone()

    for epoch in tqdm(range(1, epochs + 1), desc="training", unit="epoch"):
        candidate_lr = learning_rate
        accepted = False
        snapshot = model.parameters.clone()
        while candidate_lr >= learning_rate / 512.0:
            model.parameters = snapshot.clone()
            model.parameters.train_epoch(
                train_transitions,
                knowledge_graph,
                priors,
                learning_rate=candidate_lr,
                prior_strength=prior_strength,
                l1_cross_domain=l1_cross_domain,
            )
            current_train_loss = model.training_loss(train)
            current_validation_loss = model.training_loss(validation) if validation else current_train_loss

            validation_ok = last_validation_loss is None or current_validation_loss <= last_validation_loss + 1e-6
            if validation_ok:
                _record_epoch(epoch, current_train_loss, current_validation_loss)
                accepted = True
                break
            candidate_lr *= 0.5

        if not accepted:
            model.parameters = snapshot
            stopped_early = True
            break

    best_model = JointSymptomRiskModel(knowledge_graph=knowledge_graph, parameters=best_parameters).fit_treatment_assignment(
        train,
        candidate_foods=food_library,
    )
    return (
        best_model,
        TrainingCurve(
            epochs=epochs_axis,
            train_loss=train_loss,
            validation_loss=validation_loss,
            best_epoch=best_epoch,
            stopped_early=stopped_early,
        ),
    )


def _plot_losses(curve: TrainingCurve, output_dir: Path) -> Path:
    path = output_dir / "loss_curves.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(curve.epochs, curve.train_loss, label="train")
    ax.plot(curve.epochs, curve.validation_loss, label="validation")
    ax.axvline(curve.best_epoch, color="black", linestyle="--", linewidth=1, label="best validation epoch")
    ax.set_title("GBDT Loss Curves")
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
        risk = adapted.predict_next_risk(target.food, previous.symptoms, previous.context)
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
        risk = adapted.predict_next_risk(target.food, previous.symptoms, previous.context)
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
    max_patients: int = 50,
) -> Path:
    report: list[dict[str, object]] = []
    limited_test = test[:max_patients]
    for trajectory in tqdm(limited_test, desc="building test recommendation report", unit="patient", leave=False):
        if len(trajectory.observations) < 2:
            continue
        previous = trajectory.observations[0]
        target = trajectory.observations[1]
        adapted = model.adapt_to_patient(PatientTrajectory(patient_id=trajectory.patient_id, observations=[previous]))
        recommender = GBDTRecommender(model=adapted)
        candidates = _candidate_foods_for_patient(
            previous.food,
            model.knowledge_graph,
            food_library or [target.food],
        )
        recommendation = recommender.recommend(candidates, previous.symptoms, previous.context)
        best_score = recommendation.ranked_candidates[0]
        llm_text: str | None = None
        if llm_client is not None and llm_client.available():
            prompt = recommender.build_llm_prompt(recommendation, previous.symptoms, previous.context)
            try:
                llm_text = llm_client.generate(prompt)
            except Exception as exc:
                llm_text = f"LLM generation failed: {type(exc).__name__}: {exc}"
        record = TestRecommendationRecord(
            patient_id=trajectory.patient_id,
            observed_food=target.food.name,
            recommended_food=recommendation.chosen_food.name,
            recommended_explanation=recommendation.explanation,
            llm_recommendation=llm_text,
            previous_gi=previous.symptoms.gi,
            previous_mh=previous.symptoms.mh,
            context=previous.context.values,
            ground_truth_gi=target.symptoms.gi,
            ground_truth_mh=target.symptoms.mh,
            predicted_gi=best_score.risk.gi,
            predicted_mh=best_score.risk.mh,
        )
        report.append(asdict(record))

    path = output_dir / "test_recommendations.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def run_full_analysis(
    output_dir: str | Path,
    *,
    nhanes_root: str | Path = DEFAULT_NHANES_ROOT,
    foodb_root: str | Path = DEFAULT_FOODB_ROOT,
    foodatlas_root: str | Path = DEFAULT_FOODATLAS_ROOT,
    max_patients: int | None = None,
    epochs: int = 40,
    foodb_compound_limit: int = 5000,
    candidate_food_limit: int = 3000,
    llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    skip_off_policy: bool = False,
    skip_report: bool = False,
    skip_plots: bool = False,
) -> AnalysisArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    print("loading NHANES trajectories...")
    trajectories = load_nhanes_population_dataset(nhanes_root, max_patients=max_patients)
    split = split_by_patient(trajectories, train_ratio=0.7, validation_ratio=0.2)
    print("building knowledge graph...")
    knowledge_graph = MechanisticKnowledgeGraph.from_foodb_compounds(
        foodb_root,
        compound_limit=foodb_compound_limit,
        foodatlas_root=foodatlas_root,
    )
    print("loading candidate food library...")
    food_library = load_foodb_food_items(foodb_root, limit_foods=candidate_food_limit)

    print("training model...")
    model, curve = train_with_curves(
        split.train,
        split.validation,
        split.test,
        knowledge_graph,
        food_library=food_library,
        epochs=epochs,
    )

    print("evaluating train/validation/test splits...")
    evaluation = {
        "train": evaluate_model(split.train, model, method_name="train"),
        "validation": evaluate_model(split.validation, model, method_name="validation"),
        "test": evaluate_model(split.test, model, method_name="test"),
    }
    if skip_off_policy:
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
    print("evaluating followed-vs-ignored recommendation outcomes...")
    recommendation_outcome_evaluation, sensitivity_analysis = evaluate_recommendation_outcomes(
        split.test,
        model,
        food_library=food_library,
    )

    if skip_plots:
        print("skipping plot generation")
        plot_paths = []
    else:
        print("generating plots...")
        plot_paths = [
            _plot_losses(curve, output),
            _plot_split_summary(evaluation, output),
            _plot_test_prediction_distributions(model, split.test, output),
            _plot_test_burden_scatter(model, split.test, output),
            _plot_test_ground_truth_prevalence(split.test, output),
        ]
    epoch_loss_log = _write_epoch_loss_log(curve, output)
    if skip_report:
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
        )
    print("saving model and summary...")
    best_model_path = model.save(output / "best_model.json")

    summary_payload = {
        "split_sizes": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "best_epoch": curve.best_epoch,
        "best_model_path": str(best_model_path),
        "epoch_loss_log": str(epoch_loss_log),
        "evaluation": {name: asdict(summary) for name, summary in evaluation.items()},
        "recommendation_outcome_evaluation": asdict(recommendation_outcome_evaluation),
        "sensitivity_analysis": [asdict(item) for item in sensitivity_analysis],
        "off_policy_evaluation": asdict(off_policy_evaluation),
        "plots": [str(path) for path in plot_paths],
        "recommendation_report": str(recommendation_report),
    }
    (output / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return AnalysisArtifacts(
        output_dir=output,
        split=split,
        curve=curve,
        evaluation=evaluation,
        recommendation_outcome_evaluation=recommendation_outcome_evaluation,
        sensitivity_analysis=[asdict(item) for item in sensitivity_analysis],
        off_policy_evaluation=off_policy_evaluation,
        best_model_path=best_model_path,
        recommendation_report=recommendation_report,
        epoch_loss_log=epoch_loss_log,
        plot_paths=plot_paths,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GBDT training analysis and generate plots.")
    parser.add_argument("--output-dir", default="artifacts/analysis", help="Directory for plots and reports.")
    parser.add_argument("--max-patients", type=int, default=None, help="Optional cap on number of NHANES patients.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--foodb-compound-limit", type=int, default=5000, help="Compound rows to scan from FooDB.")
    parser.add_argument("--candidate-food-limit", type=int, default=3000, help="Candidate food library size for policy evaluation and reporting.")
    parser.add_argument("--use-llm", action="store_true", help="Generate LLM recommendation text when HF_TOKEN is set.")
    parser.add_argument("--skip-off-policy", action="store_true", help="Skip offline policy evaluation.")
    parser.add_argument("--skip-report", action="store_true", help="Skip test recommendation report generation.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip plot generation.")
    args = parser.parse_args(argv)

    llm_client = FrozenHuggingFaceRecommendationClient() if args.use_llm else None
    artifacts = run_full_analysis(
        args.output_dir,
        max_patients=args.max_patients,
        epochs=args.epochs,
        foodb_compound_limit=args.foodb_compound_limit,
        candidate_food_limit=args.candidate_food_limit,
        llm_client=llm_client,
        skip_off_policy=args.skip_off_policy,
        skip_report=args.skip_report,
        skip_plots=args.skip_plots,
    )
    print(f"analysis complete: {artifacts.output_dir}")
    for path in artifacts.plot_paths:
        print(path)
    print(artifacts.epoch_loss_log)
    print(artifacts.best_model_path)
    print(artifacts.recommendation_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
