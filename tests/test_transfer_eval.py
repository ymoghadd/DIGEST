import json
import io
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.evaluation import EvaluationSummary, PairedTestResult
from digest.transfer import TransferArtifacts, TransferCurve, _evaluation_method_prefix
from digest.transfer_eval import (
    _coupling_delta_report,
    aggregate_compare_runs,
    compare_flaredown_model,
    compare_flaredown_trained_models,
    compare_flaredown_suite,
    main,
    run_transfer_suite,
    write_main_results_report,
)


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


class TransferEvalTest(unittest.TestCase):
    def test_evaluation_method_prefix_uses_target_cohort(self) -> None:
        self.assertEqual(_evaluation_method_prefix({"target_cohort": "flaredown"}), "flaredown")
        self.assertEqual(_evaluation_method_prefix({"target_cohort": "ibs_multi_omics"}), "ibs_multi_omics")
        self.assertEqual(_evaluation_method_prefix({}), "ibs_multi_omics")

    def test_aggregate_compare_runs_summarizes_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            compare_a = root / "compare_a.json"
            compare_b = root / "compare_b.json"
            compare_a.write_text(
                json.dumps(
                    {
                        "model_path": "a",
                        "split_manifest_path": "split.json",
                        "proposed_test": {"mh_auc": 0.8, "gi_auc": 0.7, "coupling_spearman": 0.4, "coupling_slope": 1.2},
                        "comparisons": {"scratch": {"mh_auc": 0.6, "coupling_spearman": 0.1}},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            compare_b.write_text(
                json.dumps(
                    {
                        "model_path": "b",
                        "split_manifest_path": "split.json",
                        "proposed_test": {"mh_auc": 0.6, "gi_auc": 0.5, "coupling_spearman": 0.2, "coupling_slope": 1.0},
                        "comparisons": {"scratch": {"mh_auc": 0.5, "coupling_spearman": 0.05}},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            output = aggregate_compare_runs(compare_paths=[compare_a, compare_b], output_path=root / "aggregate.json")
            payload = json.loads(output.read_text(encoding="utf-8"))

            self.assertEqual(payload["aggregate"]["n_runs"], 2)
            self.assertAlmostEqual(payload["aggregate"]["proposed_test_mh_auc"]["mean"], 0.7)
            self.assertAlmostEqual(payload["aggregate"]["delta_vs_scratch_mh_auc"]["mean"], 0.15)

    def test_run_transfer_suite_exports_report_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            llm_client = object()

            def manifest(path: Path, **_kwargs) -> Path:
                path.write_text("{}\n", encoding="utf-8")
                return path

            with (
                patch("digest.transfer_eval.write_ibs_multi_omics_split_manifest", side_effect=manifest),
                patch("digest.transfer_eval.fine_tune_transfer_model", side_effect=lambda **kwargs: _artifacts(root, f"finetuned_{Path(kwargs['output_dir']).parent.name}")) as fine_tuned,
                patch("digest.transfer_eval.train_transfer_model_from_scratch", side_effect=lambda **kwargs: _artifacts(root, f"scratch_{Path(kwargs['output_dir']).parent.name}")) as scratch,
            ):
                summary_path = run_transfer_suite(
                    pretrained_model_path=root / "pretrained.json",
                    output_dir=root / "suite",
                    seeds=[3],
                    llm_client=llm_client,  # type: ignore[arg-type]
                    max_report_patients=7,
                )

            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            run = payload["runs"][0]
            self.assertTrue(run["finetuned_recommendation_report"].endswith("test_recommendations.json"))
            self.assertTrue(run["scratch_recommendation_report"].endswith("test_recommendations.json"))
            self.assertIs(fine_tuned.call_args.kwargs["llm_client"], llm_client)
            self.assertEqual(fine_tuned.call_args.kwargs["max_report_patients"], 7)
            self.assertIs(scratch.call_args.kwargs["llm_client"], llm_client)
            self.assertEqual(scratch.call_args.kwargs["max_report_patients"], 7)

    def test_main_suite_accepts_use_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_summary = root / "suite_summary.json"
            suite_summary.write_text("{}\n", encoding="utf-8")

            with (
                patch("digest.transfer_eval.FrozenHuggingFaceRecommendationClient", return_value="stub-llm"),
                patch("digest.transfer_eval.run_transfer_suite", return_value=suite_summary) as run_suite,
            ):
                exit_code = main(
                    [
                        "suite",
                        "--pretrained-model",
                        str(root / "pretrained.json"),
                        "--output-dir",
                        str(root / "suite"),
                        "--seeds",
                        "0,2",
                        "--use-llm",
                        "--max-report-patients",
                        "9",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(run_suite.call_args.kwargs["seeds"], [0, 2])
            self.assertEqual(run_suite.call_args.kwargs["llm_client"], "stub-llm")
            self.assertEqual(run_suite.call_args.kwargs["max_report_patients"], 9)

    def test_main_aggregate_compare_accepts_multiple_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            compare_a = root / "a.json"
            compare_b = root / "b.json"
            compare_a.write_text('{"proposed_test":{"mh_auc":0.7,"gi_auc":0.6,"coupling_spearman":0.3,"coupling_slope":1.0},"comparisons":{}}\n', encoding="utf-8")
            compare_b.write_text('{"proposed_test":{"mh_auc":0.8,"gi_auc":0.7,"coupling_spearman":0.4,"coupling_slope":1.1},"comparisons":{}}\n', encoding="utf-8")
            output = root / "aggregate.json"

            exit_code = main(
                [
                    "aggregate-compare",
                    "--compare",
                    str(compare_a),
                    "--compare",
                    str(compare_b),
                    "--output",
                    str(output),
                ]
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue(output.exists())

    def test_write_main_results_report_summarizes_flaredown_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_root = root / "flaredown_suite"
            baseline = asdict(_summary("baseline"))
            variants = ("none", "gi_to_mh", "mh_to_gi", "both")
            for index, variant in enumerate(variants):
                variant_dir = suite_root / variant
                variant_dir.mkdir(parents=True, exist_ok=True)
                proposed = asdict(_summary(variant))
                proposed["gi_auc"] = 0.70 + 0.01 * index
                proposed["mh_auc"] = 0.60 + 0.01 * index
                proposed["gi_brier"] = 0.20 - 0.01 * index
                proposed["mh_brier"] = 0.30 - 0.01 * index
                proposed["combined_explicit_gi_to_mh_coupling_spearman"] = 0.10 * index
                proposed["direct_gi_to_mh_coupling_spearman"] = 0.05 * index
                proposed["mediated_gi_to_mh_coupling_spearman"] = 0.03 * index
                proposed["cross_domain_dependence_spearman"] = 0.20 + 0.01 * index
                proposed["reverse_explicit_coupling_spearman"] = -0.10 * index
                proposed["reverse_cross_domain_dependence_spearman"] = -0.05 * index
                payload = {
                    "aggregate": {"n_runs": 2},
                    "runs": [
                        {
                            "model_seed": 0,
                            "proposed_test": proposed,
                            "no_warmup_or_engineered_coupling": baseline,
                        },
                        {
                            "model_seed": 1,
                            "proposed_test": proposed,
                            "no_warmup_or_engineered_coupling": baseline,
                        },
                    ],
                }
                (variant_dir / "compare_no_coupling_suite_summary.json").write_text(
                    json.dumps(payload) + "\n",
                    encoding="utf-8",
                )

            output_json = root / "report.json"
            output_md = root / "report.md"
            output_csv = root / "report.csv"
            path = write_main_results_report(
                dataset="flaredown",
                suite_root=suite_root,
                output_json=output_json,
                output_markdown=output_md,
                output_csv=output_csv,
            )

            self.assertEqual(path, output_json)
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset"], "flaredown")
            self.assertEqual([row["model"] for row in payload["tables"]["baseline"]], list(variants))
            both_row = next(row for row in payload["tables"]["coupling"] if row["model"] == "both")
            self.assertAlmostEqual(both_row["combined_explicit_gi_to_mh_coupling_spearman"]["mean"], 0.3)
            self.assertTrue(output_md.exists())
            self.assertIn("| Model | GI AUC | MH AUC | GI Brier | MH Brier | Coupling metric |", output_md.read_text(encoding="utf-8"))
            self.assertTrue(output_csv.exists())

    def test_main_results_report_cli_accepts_ibs_suite_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_root = root / "ibs_suite"
            variants = ("none", "gi_to_mh", "mh_to_gi", "both")
            for index, variant in enumerate(variants):
                variant_dir = suite_root / variant
                variant_dir.mkdir(parents=True, exist_ok=True)
                proposed = asdict(_summary(variant))
                proposed["gi_auc"] = 0.65 + 0.01 * index
                proposed["mh_auc"] = 0.55 + 0.01 * index
                proposed["combined_explicit_gi_to_mh_coupling_spearman"] = 0.02 * index
                payload = {
                    "aggregate": {"n_runs": 2},
                    "runs": [
                        {"run_index": 0, "proposed_test": proposed},
                        {"run_index": 1, "proposed_test": proposed},
                    ],
                }
                (variant_dir / "aggregate_compare.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

            output = root / "ibs_report.json"
            exit_code = main(
                [
                    "main-results-report",
                    "--dataset",
                    "ibs",
                    "--suite-root",
                    str(suite_root),
                    "--output-json",
                    str(output),
                ]
            )

            self.assertEqual(exit_code, 0)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset"], "ibs")

    def test_coupling_delta_report_flags_overall_pass(self) -> None:
        report = _coupling_delta_report(
            {"coupling_spearman": 0.3, "coupling_slope": 1.1, "gi_auc": 0.8, "mh_auc": 0.7, "gi_brier": 0.1, "mh_brier": 0.2},
            {"coupling_spearman": 0.2, "coupling_slope": 1.0, "gi_auc": 0.75, "mh_auc": 0.69, "gi_brier": 0.11, "mh_brier": 0.21},
        )
        self.assertTrue(report["verdict"]["coupling_improved"])
        self.assertTrue(report["verdict"]["overall_pass"])

    def test_compare_flaredown_suite_aggregates_no_coupling_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            suite_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "runs": [
                    {
                        "model_seed": 0,
                        "best_model_path": str(suite_dir / "model_seed_0" / "best_model.json"),
                        "summary_path": str(suite_dir / "model_seed_0" / "summary.json"),
                    },
                    {
                        "model_seed": 1,
                        "best_model_path": str(suite_dir / "model_seed_1" / "best_model.json"),
                        "summary_path": str(suite_dir / "model_seed_1" / "summary.json"),
                    },
                ]
            }
            (suite_dir / "multi_seed_summary.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

            def fake_compare_flaredown_model(**kwargs):
                out = Path(kwargs["output_path"])
                out.parent.mkdir(parents=True, exist_ok=True)
                proposed = asdict(_summary("proposed"))
                baseline = asdict(_summary("baseline"))
                baseline["coupling_spearman"] = 0.2
                baseline["gi_auc"] = 0.79
                baseline["mh_auc"] = 0.69
                baseline["gi_brier"] = 0.11
                baseline["mh_brier"] = 0.21
                out.write_text(
                    json.dumps(
                        {
                            "proposed_test": proposed,
                            "comparisons": {
                                "no_warmup_or_engineered_coupling": baseline,
                                "no_cohort_offsets": baseline,
                            },
                            **_coupling_delta_report(proposed, baseline),
                            "delta_vs_no_cohort_offsets": _coupling_delta_report(proposed, baseline)["delta_vs_no_coupling"],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return out

            with patch("digest.transfer_eval.compare_flaredown_model", side_effect=fake_compare_flaredown_model):
                output = compare_flaredown_suite(suite_dir=suite_dir, adapt_patients=False)

            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["aggregate"]["n_runs"], 2)
            self.assertGreater(result["aggregate"]["mean_delta_coupling_spearman"], 0.0)
            self.assertGreater(result["aggregate"]["mean_delta_vs_no_cohort_offsets_coupling_spearman"], 0.0)
            self.assertEqual(result["aggregate"]["n_overall_pass"], 2)

    def test_compare_flaredown_suite_forwards_adapt_patients(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            suite_dir = root / "suite"
            suite_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "runs": [
                    {
                        "model_seed": 0,
                        "best_model_path": str(suite_dir / "model_seed_0" / "best_model.json"),
                        "summary_path": str(suite_dir / "model_seed_0" / "summary.json"),
                    }
                ]
            }
            (suite_dir / "multi_seed_summary.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")

            def fake_compare_flaredown_model(**kwargs):
                out = Path(kwargs["output_path"])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(
                    json.dumps(
                        {
                            "proposed_test": asdict(_summary("proposed")),
                            "comparisons": {
                                "no_warmup_or_engineered_coupling": asdict(_summary("baseline")),
                                "no_cohort_offsets": asdict(_summary("baseline")),
                            },
                            **_coupling_delta_report(asdict(_summary("proposed")), asdict(_summary("baseline"))),
                            "delta_vs_no_cohort_offsets": _coupling_delta_report(
                                asdict(_summary("proposed")),
                                asdict(_summary("baseline")),
                            )["delta_vs_no_coupling"],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                self.assertFalse(kwargs["adapt_patients"])
                return out

            with patch("digest.transfer_eval.compare_flaredown_model", side_effect=fake_compare_flaredown_model):
                compare_flaredown_suite(suite_dir=suite_dir, adapt_patients=False)

    def test_compare_flaredown_model_reports_stage_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare.json"
            summary = root / "summary.json"
            summary.write_text(
                json.dumps(
                    {
                        "split_manifest": {
                            "train_patients": ["train"],
                            "validation_patients": ["validation"],
                            "test_patients": ["test"],
                        }
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            fake_trajectory = object()
            fake_model = object()
            stdout = io.StringIO()

            with (
                patch("digest.transfer_eval.load_flaredown_population_dataset", return_value=[fake_trajectory]),
                patch(
                    "digest.transfer_eval._split_trajectories_by_patient_lists",
                    return_value=([fake_trajectory], [fake_trajectory], [fake_trajectory]),
                ),
                patch("digest.transfer_eval.JointSymptomRiskModel.load", return_value=fake_model),
                patch("digest.transfer_eval._transition_applicability_diagnostics", return_value={"transition_count": 1}),
                patch(
                    "digest.transfer_eval.compare_models",
                    side_effect=lambda trajectories, models, adapt_patients=True, **kwargs: {
                        name: _summary(name) for name in models
                    },
                ),
                patch("digest.transfer_eval.ablate_joint_model", side_effect=lambda model, **kwargs: f"ablated-{next(iter(kwargs))}"),
                patch(
                    "digest.transfer_eval.benchmark_significance",
                    return_value=PairedTestResult(statistic=0.0, p_value=1.0, n_pairs=1),
                ),
                patch("sys.stdout", new=stdout),
            ):
                compare_flaredown_model(
                    model_path=root / "best_model.json",
                    output_path=output,
                    flaredown_root=root / "FlareDown.csv",
                    summary_path=summary,
                    adapt_patients=False,
                )

            logs = stdout.getvalue()
            self.assertIn("evaluating proposed model", logs)
            self.assertIn("evaluating 10 ablations", logs)
            self.assertIn("significance no_warmup_or_engineered_coupling", logs)

    def test_main_compare_flaredown_accepts_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare.json"

            with patch("digest.transfer_eval.compare_flaredown_model", return_value=output) as compare:
                exit_code = main(
                    [
                        "compare-flaredown",
                        "--model",
                        str(root / "best_model.json"),
                        "--summary",
                        str(root / "summary.json"),
                        "--output",
                        str(output),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(compare.call_args.kwargs["summary_path"], str(root / "summary.json"))

    def test_main_compare_flaredown_accepts_no_adapt_patients(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare.json"

            with patch("digest.transfer_eval.compare_flaredown_model", return_value=output) as compare:
                exit_code = main(
                    [
                        "compare-flaredown",
                        "--model",
                        str(root / "best_model.json"),
                        "--summary",
                        str(root / "summary.json"),
                        "--output",
                        str(output),
                        "--no-adapt-patients",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertFalse(compare.call_args.kwargs["adapt_patients"])

    def test_main_compare_flaredown_suite_accepts_no_adapt_patients(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare_suite_summary.json"
            with patch("digest.transfer_eval.compare_flaredown_suite", return_value=output) as compare:
                exit_code = main(
                    [
                        "compare-flaredown-suite",
                        "--suite-dir",
                        str(root / "suite"),
                        "--no-adapt-patients",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertFalse(compare.call_args.kwargs["adapt_patients"])

    def test_compare_flaredown_trained_models_rejects_mismatched_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            coupled_summary = root / "coupled_summary.json"
            no_coupling_summary = root / "no_coupling_summary.json"
            coupled_summary.write_text(json.dumps({"split_manifest": {"train_patients": ["a"], "validation_patients": ["b"], "test_patients": ["c"]}}) + "\n", encoding="utf-8")
            no_coupling_summary.write_text(json.dumps({"split_manifest": {"train_patients": ["a"], "validation_patients": ["b"], "test_patients": ["d"]}}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                compare_flaredown_trained_models(
                    coupled_model_path=root / "coupled.json",
                    no_coupling_model_path=root / "baseline.json",
                    coupled_summary_path=coupled_summary,
                    no_coupling_summary_path=no_coupling_summary,
                    output_path=root / "compare.json",
                )

    def test_main_compare_flaredown_trained_accepts_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare_trained.json"
            with patch("digest.transfer_eval.compare_flaredown_trained_models", return_value=output) as compare:
                exit_code = main(
                    [
                        "compare-flaredown-trained",
                        "--coupled-model",
                        str(root / "coupled_best_model.json"),
                        "--no-coupling-model",
                        str(root / "baseline_best_model.json"),
                        "--coupled-summary",
                        str(root / "coupled_summary.json"),
                        "--no-coupling-summary",
                        str(root / "baseline_summary.json"),
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(compare.call_args.kwargs["coupled_summary_path"], str(root / "coupled_summary.json"))


if __name__ == "__main__":
    unittest.main()
