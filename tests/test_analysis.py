import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.analysis import (
    _build_test_recommendation_report,
    _plot_losses,
    _write_epoch_loss_log,
    run_full_analysis,
    split_by_patient,
    train_with_curves,
)
from digest.knowledge_graph import MechanisticKnowledgeGraph
from digest.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState


def _trajectories() -> list[PatientTrajectory]:
    items: list[PatientTrajectory] = []
    for index in range(10):
        high_risk = index % 2 == 0
        items.append(
            PatientTrajectory(
                patient_id=f"u{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {"lactose": 2.0 if high_risk else 0.2, "epa": 0.2 if high_risk else 1.0}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if high_risk else 0.0},
                            mh={"anxiety": 1.0 if high_risk else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if high_risk else 0.1}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {"lactose": 1.8 if high_risk else 0.1, "epa": 0.1 if high_risk else 1.2}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if high_risk else 0.0},
                            mh={"anxiety": 1.0 if high_risk else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if high_risk else 0.1}),
                    ),
                ],
            )
        )
    return items


def _knowledge_graph() -> MechanisticKnowledgeGraph:
    return MechanisticKnowledgeGraph(
        compound_to_family={"lactose": {"fodmap": 1.0}, "epa": {"omega3": 1.0}},
        family_to_pathway={"fodmap": {"osmotic_load": 1.0}, "omega3": {"anti_inflammatory": 1.0}},
    )


class AnalysisTest(unittest.TestCase):
    def test_split_by_patient_uses_70_20_10(self) -> None:
        split = split_by_patient(_trajectories())
        self.assertEqual(len(split.train), 7)
        self.assertEqual(len(split.validation), 2)
        self.assertEqual(len(split.test), 1)

    def test_split_by_patient_preserves_small_cohort_holdouts(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id=f"ai4fooddb::{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            )
            for index in range(3)
        ]

        split = split_by_patient(trajectories)

        self.assertEqual(len(split.train), 1)
        self.assertEqual(len(split.validation), 1)
        self.assertEqual(len(split.test), 1)

    def test_split_by_patient_seed_controls_assignment(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id=f"flaredown::u{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                ],
            )
            for index in range(12)
        ]
        split_a = split_by_patient(trajectories, validation_ratio=0.15, seed=0)
        split_b = split_by_patient(trajectories, validation_ratio=0.15, seed=1)

        ids_a = {trajectory.patient_id for trajectory in split_a.train}
        ids_b = {trajectory.patient_id for trajectory in split_b.train}
        self.assertNotEqual(ids_a, ids_b)
        self.assertTrue(ids_a.isdisjoint({trajectory.patient_id for trajectory in split_a.validation}))
        self.assertTrue(ids_a.isdisjoint({trajectory.patient_id for trajectory in split_a.test}))

    def test_split_by_patient_stratifies_temporal_label_variety(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id=f"ai4fooddb-temporal::{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if index < 10 else 0.0},
                            mh={"stress_level": 1.0 if index < 10 else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if index < 10 else 0.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if index < 10 else 0.0},
                            mh={"stress_level": 1.0 if index < 10 else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if index < 10 else 0.0}),
                    ),
                ],
            )
            for index in range(20)
        ]

        split = split_by_patient(trajectories, seed=0, stratify_outcomes=True)

        for partition in (split.train, split.validation, split.test):
            labels = [trajectory.observations[1].symptoms.mh["stress_level"] for trajectory in partition]
            self.assertIn(1.0, labels)
            self.assertIn(0.0, labels)

    def test_train_with_curves_and_artifacts(self) -> None:
        trajectories = _trajectories()
        split = split_by_patient(trajectories)
        model, curve = train_with_curves(split.train, split.validation, split.test, _knowledge_graph(), epochs=4)

        self.assertGreaterEqual(len(curve.epochs), 1)
        self.assertLessEqual(len(curve.epochs), 4)
        self.assertEqual(len(curve.train_loss), len(curve.epochs))
        self.assertGreaterEqual(curve.best_epoch, 1)
        self.assertIsNotNone(curve.lr_attempt_log)
        self.assertTrue(curve.lr_attempt_log)
        if curve.stopped_early:
            self.assertLess(len(curve.epochs), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            loss_plot = _plot_losses(curve, Path(tmpdir))
            loss_log = _write_epoch_loss_log(curve, Path(tmpdir))
            from digest.analysis import _write_lr_attempt_log
            lr_attempt_log = _write_lr_attempt_log(curve, Path(tmpdir))
            report = _build_test_recommendation_report(model, split.test, Path(tmpdir), llm_client=None, max_patients=1)

            self.assertTrue(loss_plot.exists())
            self.assertTrue(loss_log.exists())
            self.assertIn("epoch\ttrain_loss\tvalidation_loss\tis_best_epoch", loss_log.read_text())
            self.assertTrue(lr_attempt_log.exists())
            self.assertTrue(report.exists())

    def test_recommendation_report_prefers_top_labels_for_food_names(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id="ai4fooddb-temporal::u0",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(
                            "f0a",
                            "AI4FoodDB proxy diet 2022-06-01",
                            {"fiber": 1.0},
                            metadata={"top_labels": "Fruits | Whole Grains | Yogurt"},
                        ),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.1}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(
                            "f0b",
                            "AI4FoodDB proxy diet 2022-06-02",
                            {"fiber": 0.8},
                            metadata={"top_labels": "Leafy Greens | Legumes | Fish"},
                        ),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.1}),
                    ),
                ],
            )
        ]
        training_trajectories = _trajectories()
        training_split = split_by_patient(training_trajectories)
        model, _curve = train_with_curves(
            training_split.train,
            training_split.validation,
            training_split.test,
            _knowledge_graph(),
            epochs=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            report = _build_test_recommendation_report(model, trajectories, Path(tmpdir), llm_client=None, max_patients=1)
            payload = report.read_text(encoding="utf-8")

        self.assertIn("Leafy Greens, Legumes, Fish", payload)
        self.assertNotIn("AI4FoodDB proxy diet 2022-06-02", payload)

    def test_recommendation_report_uses_flaredown_food_metadata_labels(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id="flaredown::u0",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(
                            "f0a",
                            "Flaredown check-in 2022-06-01",
                            {"capsaicin": 1.0},
                            metadata={"foods": "Coffee|Toast"},
                        ),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.1, "cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(
                            "f0b",
                            "Flaredown check-in 2022-06-02",
                            {"capsaicin": 0.8},
                            metadata={"foods": "Soup|Rice"},
                        ),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.1, "cohort_flaredown": 1.0}),
                    ),
                ],
            )
        ]
        training_trajectories = _trajectories()
        training_split = split_by_patient(training_trajectories)
        model, _curve = train_with_curves(
            training_split.train,
            training_split.validation,
            training_split.test,
            _knowledge_graph(),
            epochs=1,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            report = _build_test_recommendation_report(model, trajectories, Path(tmpdir), llm_client=None, max_patients=1)
            payload = report.read_text(encoding="utf-8")

        self.assertIn("Soup, Rice", payload)
        self.assertNotIn("Flaredown check-in 2022-06-02", payload)

    def test_run_full_analysis_can_skip_slow_post_training_steps(self) -> None:
        trajectories = _trajectories()[:8]
        split = split_by_patient(trajectories)
        model, curve = train_with_curves(split.train, split.validation, split.test, _knowledge_graph(), epochs=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("digest.analysis.load_nhanes_population_dataset", return_value=trajectories),
                patch("digest.analysis.MechanisticKnowledgeGraph.from_foodb_compounds", return_value=_knowledge_graph()),
                patch(
                    "digest.analysis.load_foodb_food_items",
                    return_value=[
                        FoodItem("c1", "candidate1", {"lactose": 1.0}),
                        FoodItem("c2", "candidate2", {"epa": 1.0}),
                    ],
                ),
                patch("digest.analysis.train_with_curves", return_value=(model, curve)),
            ):
                artifacts = run_full_analysis(
                    Path(tmpdir) / "analysis",
                    max_patients=8,
                    epochs=2,
                    foodb_compound_limit=100,
                    candidate_food_limit=20,
                    skip_off_policy=True,
                    skip_report=True,
                    skip_plots=True,
                    final_test=True,
                )

            self.assertTrue(artifacts.best_model_path.exists())
            self.assertTrue(artifacts.epoch_loss_log.exists())
            self.assertEqual(artifacts.plot_paths, [])
            self.assertTrue(artifacts.recommendation_report.exists())
            self.assertEqual(artifacts.recommendation_report.read_text(), "[]\n")
            self.assertGreaterEqual(artifacts.recommendation_outcome_evaluation.followed_count, 0)
            self.assertTrue(isinstance(artifacts.sensitivity_analysis, list))
            self.assertIn("train", artifacts.cohort_evaluation)
            self.assertIn("test", artifacts.prediction_diagnostics)

    def test_run_full_analysis_supports_flaredown_only(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id="flaredown::u0",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("fd0", "day1", {"caffeine": 1.0}),
                        symptoms=SymptomState(gi={"diarrhea": 0.5}, mh={"anxiety": 0.25}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("fd1", "day2", {"fiber": 1.0}),
                        symptoms=SymptomState(gi={"constipation": 0.25}, mh={"depressed_mood": 0.5}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="flaredown::u1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("fd2", "day1", {"sugar": 1.0}),
                        symptoms=SymptomState(gi={"nausea": 0.5}, mh={"fatigue": 0.5}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("fd3", "day2", {"water": 1.0}),
                        symptoms=SymptomState(gi={"bloating": 0.25}, mh={"sleep_disturbance": 0.25}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                ],
            ),
        ]
        split = split_by_patient(trajectories)
        model, curve = train_with_curves(split.train, split.validation, split.test, _knowledge_graph(), epochs=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("digest.analysis.load_flaredown_population_dataset", return_value=trajectories) as load_flaredown,
                patch("digest.analysis.MechanisticKnowledgeGraph.from_foodb_compounds", return_value=_knowledge_graph()),
                patch("digest.analysis.load_foodb_food_items", return_value=[]),
                patch("digest.analysis.train_with_curves", return_value=(model, curve)),
            ):
                artifacts = run_full_analysis(
                    Path(tmpdir) / "analysis_flaredown",
                    flaredown_only=True,
                    max_flaredown_patients=2,
                    epochs=2,
                    foodb_compound_limit=100,
                    candidate_food_limit=20,
                    skip_off_policy=True,
                    skip_report=True,
                    skip_plots=True,
                    final_test=True,
                )

            self.assertTrue(load_flaredown.called)
            self.assertIn("flaredown", artifacts.cohort_evaluation["train"] | artifacts.cohort_evaluation["validation"] | artifacts.cohort_evaluation["test"])

    def test_run_full_analysis_dataset_selector_loads_ibs_only(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id="ibs_multi_omics::p1",
                observations=[
                    PatientObservation(1, FoodItem("a", "a", {"x": 1.0}), SymptomState(gi={"bloating": 0.0}, mh={"stress": 0.0}), ContextFeatures(values={"cohort_ibs_multi_omics": 1.0})),
                    PatientObservation(2, FoodItem("b", "b", {"x": 2.0}), SymptomState(gi={"bloating": 1.0}, mh={"stress": 1.0}), ContextFeatures(values={"cohort_ibs_multi_omics": 1.0})),
                ],
            ),
            PatientTrajectory(
                patient_id="ibs_multi_omics::p2",
                observations=[
                    PatientObservation(1, FoodItem("c", "c", {"x": 0.5}), SymptomState(gi={"bloating": 0.0}, mh={"stress": 0.0}), ContextFeatures(values={"cohort_ibs_multi_omics": 1.0})),
                    PatientObservation(2, FoodItem("d", "d", {"x": 0.1}), SymptomState(gi={"bloating": 0.0}, mh={"stress": 0.0}), ContextFeatures(values={"cohort_ibs_multi_omics": 1.0})),
                ],
            ),
        ]
        split = split_by_patient(trajectories)
        model, curve = train_with_curves(split.train, split.validation, split.test, _knowledge_graph(), epochs=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                patch("digest.analysis.load_ibs_multi_omics_population_dataset", return_value=trajectories) as load_ibs,
                patch("digest.analysis.load_flaredown_population_dataset") as load_flaredown,
                patch("digest.analysis.load_ai4fooddb_temporal_population_dataset") as load_ai4fooddb_temporal,
                patch("digest.analysis.MechanisticKnowledgeGraph.from_foodb_compounds", return_value=_knowledge_graph()),
                patch("digest.analysis.load_foodb_food_items", return_value=[]),
                patch("digest.analysis.train_with_curves", return_value=(model, curve)),
            ):
                artifacts = run_full_analysis(
                    Path(tmpdir) / "analysis_ibs",
                    dataset="ibs_multi_omics",
                    epochs=1,
                    skip_off_policy=True,
                    skip_report=True,
                    skip_plots=True,
                    final_test=True,
                )

        self.assertTrue(load_ibs.called)
        self.assertFalse(load_flaredown.called)
        self.assertFalse(load_ai4fooddb_temporal.called)
        merged = artifacts.cohort_evaluation["train"] | artifacts.cohort_evaluation["validation"] | artifacts.cohort_evaluation["test"]
        self.assertIn("ibs_multi_omics", merged)


if __name__ == "__main__":
    unittest.main()
