import json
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

from gbdt.evaluation import EvaluationSummary
from gbdt.transfer import TransferArtifacts, TransferCurve, _evaluation_method_prefix
from gbdt.transfer_eval import (
    _coupling_delta_report,
    aggregate_compare_runs,
    compare_flaredown_trained_models,
    compare_flaredown_suite,
    main,
    run_transfer_suite,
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
                patch("gbdt.transfer_eval.write_ibs_multi_omics_split_manifest", side_effect=manifest),
                patch("gbdt.transfer_eval.fine_tune_transfer_model", side_effect=lambda **kwargs: _artifacts(root, f"finetuned_{Path(kwargs['output_dir']).parent.name}")) as fine_tuned,
                patch("gbdt.transfer_eval.train_transfer_model_from_scratch", side_effect=lambda **kwargs: _artifacts(root, f"scratch_{Path(kwargs['output_dir']).parent.name}")) as scratch,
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
                patch("gbdt.transfer_eval.FrozenHuggingFaceRecommendationClient", return_value="stub-llm"),
                patch("gbdt.transfer_eval.run_transfer_suite", return_value=suite_summary) as run_suite,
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

            with patch("gbdt.transfer_eval.compare_flaredown_model", side_effect=fake_compare_flaredown_model):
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

            with patch("gbdt.transfer_eval.compare_flaredown_model", side_effect=fake_compare_flaredown_model):
                compare_flaredown_suite(suite_dir=suite_dir, adapt_patients=False)

    def test_main_compare_flaredown_accepts_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "compare.json"

            with patch("gbdt.transfer_eval.compare_flaredown_model", return_value=output) as compare:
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

            with patch("gbdt.transfer_eval.compare_flaredown_model", return_value=output) as compare:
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
            with patch("gbdt.transfer_eval.compare_flaredown_suite", return_value=output) as compare:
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
            with patch("gbdt.transfer_eval.compare_flaredown_trained_models", return_value=output) as compare:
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
