from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from .data_sources import (
    DEFAULT_IBS_MULTI_OMICS_ROOT,
    extract_ibs_multi_omics_patient_ids,
    write_ibs_multi_omics_split_manifest,
)
from .evaluation import bootstrap_evaluate_model
from .model import JointSymptomRiskModel
from .transfer import (
    fine_tune_transfer_model,
    load_ibs_transfer_split,
    train_transfer_model_from_scratch,
)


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
        )
        finetuned_test = fine_tuned.evaluation["test"]
        scratch_test = scratch.evaluation["test"]
        runs.append(
            {
                "seed": seed,
                "manifest_path": str(manifest_path),
                "finetuned_summary_path": str(fine_tuned.summary_path),
                "scratch_summary_path": str(scratch.summary_path),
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

    bootstrap_parser = subparsers.add_parser("bootstrap", help="Bootstrap IBS test-set confidence intervals for a trained model.")
    bootstrap_parser.add_argument("--model", required=True)
    bootstrap_parser.add_argument("--split-manifest", required=True)
    bootstrap_parser.add_argument("--output", required=True)
    bootstrap_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    bootstrap_parser.add_argument("--resamples", type=int, default=200)
    bootstrap_parser.add_argument("--seed", type=int, default=0)

    suite_parser = subparsers.add_parser("suite", help="Run multi-seed fine-tuned vs scratch IBS transfer evaluation.")
    suite_parser.add_argument("--pretrained-model", required=True)
    suite_parser.add_argument("--output-dir", required=True)
    suite_parser.add_argument("--ibs-root", default=str(DEFAULT_IBS_MULTI_OMICS_ROOT))
    suite_parser.add_argument("--seeds", default="0,1,2", help="Comma-separated split seeds.")
    suite_parser.add_argument("--epochs", type=int, default=20)
    suite_parser.add_argument("--learning-rate", type=float, default=0.001)
    suite_parser.add_argument("--prior-strength", type=float, default=0.02)
    suite_parser.add_argument("--l1-cross-domain", type=float, default=0.0005)

    args = parser.parse_args(argv)
    if args.command == "audit":
        path = audit_split(split_manifest_path=args.split_manifest, output_path=args.output, ibs_root=args.ibs_root)
    elif args.command == "scratch":
        artifacts = train_transfer_model_from_scratch(
            pretrained_model_path=args.pretrained_model,
            split_manifest_path=args.split_manifest,
            output_dir=args.output_dir,
            ibs_root=args.ibs_root,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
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
    else:
        seeds = [int(value) for value in str(args.seeds).split(",") if value.strip()]
        path = run_transfer_suite(
            pretrained_model_path=args.pretrained_model,
            output_dir=args.output_dir,
            ibs_root=args.ibs_root,
            seeds=seeds,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            prior_strength=args.prior_strength,
            l1_cross_domain=args.l1_cross_domain,
        )
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
