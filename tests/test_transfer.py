import sys
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.knowledge_graph import MechanisticKnowledgeGraph
from digest.evaluation import EvaluationSummary
from digest.model import JointSymptomRiskModel, ModelComponentConfig, PatientParameters
from digest.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState
from digest.transfer import (
    TransferArtifacts,
    TransferCurve,
    _coupling_scale_for_epoch,
    _cross_domain_coupling_diagnostics,
    _is_better_coupling_checkpoint,
    _within_coupling_guardrails,
    fine_tune_flaredown_suite,
    load_flaredown_transfer_split,
    main,
    train_flaredown_model_from_scratch,
)


def _flaredown_trajectories() -> list[PatientTrajectory]:
    items: list[PatientTrajectory] = []
    for index in range(12):
        items.append(
            PatientTrajectory(
                patient_id=f"flaredown::u{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {"caffeine": 1.0}),
                        symptoms=SymptomState(gi={"diarrhea": 0.25}, mh={"anxiety": 0.25}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {"fiber": 1.0}),
                        symptoms=SymptomState(gi={"constipation": 0.25}, mh={"fatigue": 0.25}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                ],
            )
        )
    return items


def _summary(method: str) -> EvaluationSummary:
    return EvaluationSummary(
        method=method,
        gi_auc=0.8,
        mh_auc=0.7,
        gi_pr=0.8,
        mh_pr=0.7,
        gi_brier=0.1,
        mh_brier=0.2,
        gi_ece=0.05,
        mh_ece=0.06,
        mh_short_horizon_burden_mae=0.2,
        mh_short_horizon_burden_rmse=0.2,
        mh_short_horizon_delta_mae=0.2,
        mh_short_horizon_delta_rmse=0.2,
        coupling_slope=1.5,
        coupling_spearman=0.4,
        coupling_transition_count=12,
        coupling_usable_transition_count=12,
        reverse_coupling_slope=0.3,
        reverse_coupling_spearman=0.2,
        reverse_coupling_transition_count=10,
        reverse_coupling_usable_transition_count=9,
        symptom_reduction_rate=0.1,
    )


def _artifacts(root: Path, label: str) -> TransferArtifacts:
    output_dir = root / label
    output_dir.mkdir(parents=True, exist_ok=True)
    recommendation_report = output_dir / "test_recommendations.json"
    recommendation_report.write_text("[]\n", encoding="utf-8")
    loss_plot = output_dir / "loss_curves.png"
    loss_plot.write_bytes(b"png")
    summary_path = output_dir / "summary.json"
    summary_path.write_text("{}\n", encoding="utf-8")
    best_model_path = output_dir / "best_model.json"
    best_model_path.write_text("{}\n", encoding="utf-8")
    epoch_loss_log = output_dir / "epoch_losses.tsv"
    epoch_loss_log.write_text("epoch\ttrain_loss\tvalidation_loss\tis_best_epoch\n", encoding="utf-8")
    lr_attempt_log = output_dir / "lr_attempts.tsv"
    lr_attempt_log.write_text("epoch\tlearning_rate\ttrain_loss\tvalidation_loss\taccepted\tbest_validation_before_attempt\n", encoding="utf-8")
    curve = TransferCurve(
        epochs=[1],
        train_loss=[0.5],
        validation_loss=[0.4],
        best_epoch=1,
        stopped_early=False,
        lr_attempt_log=[],
        stop_reason=None,
    )
    return TransferArtifacts(
        output_dir=output_dir,
        best_model_path=best_model_path,
        summary_path=summary_path,
        recommendation_report=recommendation_report,
        loss_plot=loss_plot,
        epoch_loss_log=epoch_loss_log,
        lr_attempt_log=lr_attempt_log,
        curve=curve,
        evaluation={"test": _summary(f"{label}_test")},
    )


class TransferTest(unittest.TestCase):
    def test_cross_domain_coupling_diagnostics_separate_raw_and_effective_weights(self) -> None:
        model = JointSymptomRiskModel(
            knowledge_graph=MechanisticKnowledgeGraph(),
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                rho={"anxiety": {"gi_burden": 0.25}},
                rho_mh_burden={"gi_burden": 0.5},
                psi={"bloating": {"mh_burden": 0.75}},
            ),
            component_config=ModelComponentConfig(use_cross_domain_coupling=False, cross_domain_direction="none"),
        )

        diagnostics = _cross_domain_coupling_diagnostics(model)

        self.assertFalse(diagnostics["enabled"]["gi_to_mh"])
        self.assertFalse(diagnostics["enabled"]["mh_to_gi"])
        self.assertEqual(diagnostics["raw_parameter_blocks"]["rho_gi_to_mh"]["active_count"], 1)
        self.assertEqual(diagnostics["raw_parameter_blocks"]["psi_mh_to_gi"]["active_count"], 1)
        self.assertEqual(diagnostics["effective_parameter_blocks"]["rho_gi_to_mh"]["active_count"], 0)
        self.assertEqual(diagnostics["effective_parameter_blocks"]["psi_mh_to_gi"]["active_count"], 0)

    def test_ensure_support_adds_new_flaredown_symptoms_to_pretrained_parameters(self) -> None:
        knowledge_graph = MechanisticKnowledgeGraph(compound_to_family={"caffeine": {"stimulant": 1.0}})
        pretrained_like = PatientParameters(
            gi_symptoms=["diarrhea"],
            mh_symptoms=["anxiety"],
        )
        trajectories = [
            PatientTrajectory(
                patient_id="flaredown::u0",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("f0", "day1", {"caffeine": 1.0}),
                        symptoms=SymptomState(gi={"abdominal_pain": 0.5}, mh={"sleep_disturbance": 0.5}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("f1", "day2", {"caffeine": 1.0}),
                        symptoms=SymptomState(gi={"abdominal_pain": 0.25}, mh={"sleep_disturbance": 0.25}),
                        context=ContextFeatures(values={"cohort_flaredown": 1.0}),
                    ),
                ],
            )
        ]

        pretrained_like.ensure_support(trajectories, knowledge_graph)

        self.assertIn("abdominal_pain", pretrained_like.gi_symptoms)
        self.assertIn("sleep_disturbance", pretrained_like.mh_symptoms)
        self.assertIn("abdominal_pain", pretrained_like.gamma["abdominal_pain"])
        self.assertIn("sleep_disturbance", pretrained_like.lambda_mh["sleep_disturbance"])

    def test_load_flaredown_transfer_split_is_patient_level_and_seeded(self) -> None:
        trajectories = _flaredown_trajectories()
        with patch("digest.transfer.load_flaredown_population_dataset", return_value=trajectories):
            train, validation, test, manifest, _all = load_flaredown_transfer_split(
                flaredown_root="/tmp/FlareDown.csv",
                split_seed=7,
            )

        train_ids = {trajectory.patient_id for trajectory in train}
        validation_ids = {trajectory.patient_id for trajectory in validation}
        test_ids = {trajectory.patient_id for trajectory in test}
        self.assertTrue(train_ids.isdisjoint(validation_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(validation_ids.isdisjoint(test_ids))
        self.assertEqual(manifest["split_seed"], 7)
        self.assertEqual(
            set(manifest["train_patients"]) | set(manifest["validation_patients"]) | set(manifest["test_patients"]),
            {trajectory.patient_id.split("::", 1)[-1] for trajectory in trajectories},
        )

    def test_load_flaredown_transfer_split_uses_csv_metadata_cache(self) -> None:
        trajectories = _flaredown_trajectories()
        with tempfile.TemporaryDirectory() as tmpdir:
            flaredown_root = Path(tmpdir) / "FlareDown.csv"
            flaredown_root.write_text("user_id,checkin_date,trackable_type,trackable_name,trackable_value\n", encoding="utf-8")
            with patch("digest.transfer.load_flaredown_population_dataset", return_value=trajectories) as load_flaredown:
                first = load_flaredown_transfer_split(
                    flaredown_root=flaredown_root,
                    split_seed=7,
                )
                second = load_flaredown_transfer_split(
                    flaredown_root=flaredown_root,
                    split_seed=7,
                )

        self.assertEqual(load_flaredown.call_count, 1)
        self.assertEqual(first[3], second[3])
        self.assertEqual([trajectory.patient_id for trajectory in first[4]], [trajectory.patient_id for trajectory in second[4]])

    def test_fine_tune_flaredown_suite_writes_multi_seed_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch(
                "digest.transfer.fine_tune_flaredown_model",
                side_effect=lambda **kwargs: _artifacts(root, f"model_seed_{kwargs['model_seed']}"),
            ) as fine_tune:
                summary_path = fine_tune_flaredown_suite(
                    pretrained_model_path=root / "pretrained.json",
                    output_dir=root / "suite",
                    model_seeds=[0, 2],
                    flaredown_root=root / "FlareDown.csv",
                )

            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["model_seeds"], [0, 2])
            self.assertEqual(payload["aggregate"]["n_runs"], 2)
            self.assertEqual([run["model_seed"] for run in payload["runs"]], [0, 2])
            self.assertEqual(fine_tune.call_count, 2)
            self.assertEqual(fine_tune.call_args.kwargs["coupling_weight_scale"], 2.0)
            self.assertEqual(fine_tune.call_args.kwargs["coupling_warmup_epochs"], 8)
            self.assertTrue(fine_tune.call_args.kwargs["select_best_by_coupling"])

    def test_fine_tune_flaredown_suite_can_run_scratch_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch(
                "digest.transfer.train_flaredown_model_from_scratch",
                side_effect=lambda **kwargs: _artifacts(root, f"model_seed_{kwargs['model_seed']}"),
            ) as scratch:
                summary_path = fine_tune_flaredown_suite(
                    pretrained_model_path=root / "schema.json",
                    output_dir=root / "suite",
                    model_seeds=[0, 2],
                    flaredown_root=root / "FlareDown.csv",
                    scratch_init=True,
                )

            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["training_mode"], "scratch")
            self.assertEqual(scratch.call_count, 2)
            self.assertEqual(scratch.call_args.kwargs["schema_model_path"], root / "schema.json")

    def test_train_flaredown_model_from_scratch_initializes_from_flaredown_train(self) -> None:
        trajectories = _flaredown_trajectories()
        schema = JointSymptomRiskModel(
            knowledge_graph=MechanisticKnowledgeGraph(compound_to_family={"caffeine": {"stimulant": 1.0}}),
            parameters=PatientParameters(gi_symptoms=["legacy_gi"], mh_symptoms=["legacy_mh"]),
            component_config=ModelComponentConfig(),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with (
                patch("digest.transfer.JointSymptomRiskModel.load", return_value=schema),
                patch("digest.transfer.load_flaredown_population_dataset", return_value=trajectories),
                patch("digest.transfer._train_transfer_model", side_effect=lambda **kwargs: _artifacts(root, "scratch")) as train,
            ):
                train_flaredown_model_from_scratch(
                    schema_model_path=root / "schema.json",
                    output_dir=root / "scratch",
                    flaredown_root=root / "FlareDown.csv",
                    split_seed=7,
                )

            initial_model = train.call_args.kwargs["initial_model"]
            self.assertIsNone(initial_model.treatment_model)
            self.assertIn("diarrhea", initial_model.parameters.gi_symptoms)
            self.assertNotIn("legacy_gi", initial_model.parameters.gi_symptoms)
            self.assertEqual(train.call_args.kwargs["summary_payload"]["training_mode"], "scratch")
            self.assertEqual(train.call_args.kwargs["summary_payload"]["split_seed"], 7)

    def test_coupling_scale_ramps_to_requested_target(self) -> None:
        self.assertEqual(_coupling_scale_for_epoch(1, final_scale=2.0, warmup_epochs=4), 1.0)
        self.assertAlmostEqual(_coupling_scale_for_epoch(2, final_scale=2.0, warmup_epochs=4), 4.0 / 3.0)
        self.assertEqual(_coupling_scale_for_epoch(4, final_scale=2.0, warmup_epochs=4), 2.0)

    def test_coupling_guardrails_require_main_metrics_to_hold(self) -> None:
        anchor = {"gi_auc": 0.8, "mh_auc": 0.7, "gi_brier": 0.1, "mh_brier": 0.2}
        self.assertTrue(
            _within_coupling_guardrails(
                _summary("candidate"),
                anchor,
                gi_auc_drop_tolerance=0.01,
                mh_auc_drop_tolerance=0.01,
                gi_brier_increase_tolerance=0.01,
                mh_brier_increase_tolerance=0.01,
        )
        )
        worse = _summary("worse")
        worse = replace(worse, gi_auc=0.78)
        self.assertFalse(
            _within_coupling_guardrails(
                worse,
                anchor,
                gi_auc_drop_tolerance=0.005,
                mh_auc_drop_tolerance=0.01,
                gi_brier_increase_tolerance=0.01,
                mh_brier_increase_tolerance=0.01,
            )
        )

    def test_coupling_checkpoint_prefers_higher_spearman(self) -> None:
        incumbent = _summary("incumbent")
        candidate = replace(incumbent, coupling_spearman=0.42)
        self.assertTrue(
            _is_better_coupling_checkpoint(
                candidate,
                incumbent,
                min_coupling_improvement=1e-3,
            )
        )

    def test_main_accepts_model_seeds_for_flaredown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_summary = root / "multi_seed_summary.json"
            suite_summary.write_text("{}\n", encoding="utf-8")

            with (
                patch("digest.transfer.fine_tune_flaredown_suite", return_value=suite_summary) as suite,
                patch("digest.transfer.FrozenHuggingFaceRecommendationClient", return_value="stub-llm"),
            ):
                exit_code = main(
                    [
                        "--pretrained-model",
                        str(root / "pretrained.json"),
                        "--target-cohort",
                        "flaredown",
                        "--output-dir",
                        str(root / "suite"),
                        "--model-seeds",
                        "1,3",
                        "--use-llm",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(suite.call_args.kwargs["model_seeds"], [1, 3])
            self.assertFalse(suite.call_args.kwargs["scratch_init"])
            self.assertEqual(suite.call_args.kwargs["llm_client"], "stub-llm")
            self.assertEqual(suite.call_args.kwargs["coupling_weight_scale"], 2.0)
            self.assertEqual(suite.call_args.kwargs["coupling_warmup_epochs"], 8)
            self.assertFalse(suite.call_args.kwargs["select_best_by_coupling"])
            self.assertFalse(suite.call_args.kwargs["adapt_patients"])
            self.assertFalse(suite.call_args.kwargs["component_config"].use_cross_domain_coupling)

    def test_main_accepts_scratch_init_for_flaredown_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_summary = root / "multi_seed_summary.json"
            suite_summary.write_text("{}\n", encoding="utf-8")

            with patch("digest.transfer.fine_tune_flaredown_suite", return_value=suite_summary) as suite:
                exit_code = main(
                    [
                        "--pretrained-model",
                        str(root / "schema.json"),
                        "--target-cohort",
                        "flaredown",
                        "--output-dir",
                        str(root / "suite"),
                        "--model-seeds",
                        "1,3",
                        "--scratch-init",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertTrue(suite.call_args.kwargs["scratch_init"])

    def test_main_allows_no_coupling_component_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            summary = root / "summary.json"
            summary.write_text("{}\n", encoding="utf-8")
            with patch("digest.transfer.fine_tune_flaredown_model", return_value=_artifacts(root, "single")) as fine_tune:
                exit_code = main(
                    [
                        "--pretrained-model",
                        str(root / "pretrained.json"),
                        "--target-cohort",
                        "flaredown",
                        "--output-dir",
                        str(root / "single"),
                        "--disable-cross-domain-coupling",
                        "--disable-patient-warmup",
                    ]
                )

            self.assertEqual(exit_code, 0)
            config = fine_tune.call_args.kwargs["component_config"]
            self.assertFalse(config.use_cross_domain_coupling)
            self.assertEqual(config.cross_domain_direction, "none")
            self.assertFalse(config.use_patient_warmup)


if __name__ == "__main__":
    unittest.main()
