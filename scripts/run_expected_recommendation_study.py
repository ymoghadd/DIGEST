"""Fixed validation-only comparison of prior configurations under v2 labels.

Prepare once, run each seed (independent workers permitted), then summarize.
Models are evaluated after reloading their complete checkpoint bundles.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

from run_component_ablation import variants
from digest.model import JointSymptomRiskModel, PatientParameters, _prepare_population_transitions
from digest.synthetic import SimulatorConfig, SCENARIOS, generate_dataset
from digest.synthetic.evaluation import evaluate_existing_recommender
from digest.synthetic.foods import food_graph
from digest.synthetic.hierarchical_residual import fit_prior
from digest.synthetic.oracle import RECOMMENDATION_LABEL_VERSION
from digest.synthetic.residual_calibration import GlobalResidualGate, fit_global_gate, train_examples

CONFIGURATIONS = [
    dict(name="full_reference", variant="reference", ranking_weight=0.0, gate=False),
    dict(name="no_history", variant="no_history_bundle", ranking_weight=0.0, gate=False),
    dict(name="no_history_no_recurrence", variant="no_history_no_recurrence", ranking_weight=0.0, gate=False),
    dict(name="no_lags_no_state", variant="no_lags_no_state", ranking_weight=0.0, gate=False),
    dict(name="no_history_no_recurrence_ranking", variant="no_history_no_recurrence", ranking_weight=0.25, gate=False),
    dict(name="no_history_no_recurrence_gate", variant="no_history_no_recurrence", ranking_weight=0.0, gate=True),
    dict(name="no_history_no_recurrence_ranking_gate", variant="no_history_no_recurrence", ranking_weight=0.25, gate=True),
]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def dataset_and_split(manifest, seed):
    cfg = dict(manifest["simulator_config"])
    from digest.synthetic.config import Coupling
    cfg["coupling"] = Coupling(**cfg["coupling"])
    ds = generate_dataset(SimulatorConfig(**cfg))
    by_id = {t.patient_id: t for t in ds.observed}
    split = manifest["splits"][str(seed)]
    train = [by_id[p] for p in split["train"]]
    validation = [by_id[p] for p in split["validation"]]
    assert not set(split["train"]) & set(split["validation"])
    assert not (set(split["train"]) | set(split["validation"])) & set(manifest["test_reserved_never_evaluated"])
    return ds, train, validation


def load_bundle(directory):
    """Reload population model, train-only adaptation prior and optional gate."""
    directory = Path(directory)
    model = JointSymptomRiskModel.load(directory / "model.json")
    prior = json.loads((directory / "recommendation_prior.json").read_text())
    metadata = json.loads((directory / "bundle.json").read_text())
    if metadata["oracle_label_version"] != RECOMMENDATION_LABEL_VERSION:
        raise ValueError("Oracle label version mismatch")
    gate = None
    if (directory / "gate.json").exists():
        gate = GlobalResidualGate(**json.loads((directory / "gate.json").read_text()))
    return model, prior, gate


def evaluate_bundle(ds, validation, directory):
    model, prior, gate = load_bundle(directory)
    return evaluate_existing_recommender(ds, validation, model, alpha=0.5, oracle_alpha=0.5,
                                        adapt_patients=True, patient_adaptation="hierarchical_residual",
                                        coefficient_prior=prior, residual_gate=gate)


def prepare(root):
    if (root / "manifest.json").exists():
        raise ValueError("Study already prepared; use --seed or --summarize")
    old = json.loads(Path("artifacts/ranking-hard-top1/manifest.json").read_text())
    manifest = dict(oracle_label_version=RECOMMENDATION_LABEL_VERSION,
                    simulator_config=asdict(SimulatorConfig(seed=2026, patients=100, observations=50,
                                                           coupling=SCENARIOS["combined"])),
                    splits=old["splits"], test_reserved_never_evaluated=old["test_reserved_never_evaluated"],
                    source_split_manifest="artifacts/ranking-hard-top1/manifest.json",
                    configurations=CONFIGURATIONS, epochs=40, learning_rate=0.001,
                    ranking_mode="residual_margin", gate_regularization=0.001,
                    selection="Highest pooled validation top1; ties resolved by lower expected regret then name. One configuration across all seeds.",
                    scope="Exploratory model selection on reused validation splits; not a held-out performance claim.",
                    rationale="Historical v2 rescoring favors no_history_no_recurrence (81.67%), no_history (81.67%) and no_lags_no_state (80.51%). Test their combination with residual-margin ranking (weight .25) and the previously promising gate (lambda .001). Keep the full reference control.",
                    components={name: [asdict(value[0]), value[1]] for name, value in variants().items()},
                    source_sha256={})
    sources = [Path(__file__), Path("scripts/run_component_ablation.py"), *Path("src/digest").rglob("*.py")]
    for p in sources:
        relative = p.resolve().relative_to(Path.cwd())
        manifest["source_sha256"][str(relative)] = hashlib.sha256(p.read_bytes()).hexdigest()
        dest = root / "source_snapshot" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    write_json(root / "manifest.json", manifest)
    (root / "README.md").write_text("# Expected-outcome recommendation experiments\n\n"
        "Fixed seven-configuration comparison, three original validation splits, 40 epochs. "
        "Labels: expected_joint_burden_v2. Test patients are reserved.\n\n"
        "Each runs/<configuration>/seed_<n>/ contains model.json, recommendation_prior.json, "
        "optional gate.json, bundle.json and validation_results.json. "
        "Patient effects are computed online from observed prefixes; no validation-derived "
        "posterior is used as the population checkpoint.\n\n"
        "Reproduce from the repository root:\n\n```bash\n"
        "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "
        "python scripts/run_expected_recommendation_study.py --output <new-folder> --prepare\n"
        "# Run --seed 0, --seed 1, --seed 2 in place of --prepare.\n"
        "# Then run --summarize and --verify-best.\n```\n\n"
        "Import load_bundle(directory) from the study script to restore all fitted components. "
        "source_snapshot/ and manifest.json preserve the exact implementation and configuration.\n")
    print("Prepared", root, flush=True)


def run_seed(root, seed):
    manifest = json.loads((root / "manifest.json").read_text())
    for path, digest in manifest["source_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    ds, train, validation = dataset_and_split(manifest, seed)
    random.seed(seed); np.random.seed(seed)
    graph = food_graph()
    transitions = _prepare_population_transitions(train)
    for conf in manifest["configurations"]:
        started = time.monotonic()
        name, variant = conf["name"], conf["variant"]
        directory = root / "runs" / name / f"seed_{seed}"
        if (directory / "validation_results.json").exists():
            print("Already complete", seed, name, flush=True); continue
        if shutil.disk_usage(root).free < 3 * 1024**3:
            raise RuntimeError("Preserve at least 3 GiB free storage")
        print("START", seed, name, flush=True)
        cache = root / "checkpoints" / f"seed_{seed}" / variant
        cache.mkdir(parents=True, exist_ok=True)
        if not (cache / "model.json").exists():
            config, overrides = variants()[variant]
            parameters = PatientParameters.from_population(train, graph)
            priors = parameters.clone()
            for epoch in range(manifest["epochs"]):
                parameters.train_epoch(transitions, graph, priors,
                                       learning_rate=manifest["learning_rate"], prior_strength=.02,
                                       l1_cross_domain=.001, component_config=config, **overrides)
                if (epoch + 1) % 10 == 0:
                    print("EPOCH", seed, variant, epoch + 1, flush=True)
            model = JointSymptomRiskModel(graph, parameters, component_config=config)
            model.save(cache / "model.json")
            loaded = JointSymptomRiskModel.load(cache / "model.json")
            t = train[0]; before = t.observations[0]
            assert model.rollout_do_risk([t.observations[1].food], before.symptoms, before.context, history=[before]) == loaded.rollout_do_risk([t.observations[1].food], before.symptoms, before.context, history=[before])
        model = JointSymptomRiskModel.load(cache / "model.json")
        prior_path = cache / f"prior_ranking_{conf['ranking_weight']}.json"
        if not prior_path.exists():
            print("FIT PRIOR", seed, name, flush=True)
            prior = fit_prior(model, train, dataset=ds, ranking_weight=conf["ranking_weight"],
                              ranking_mode=manifest["ranking_mode"], state_compound_interactions=False)
            write_json(prior_path, prior)
        prior = json.loads(prior_path.read_text())
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cache / "model.json", directory / "model.json")
        shutil.copy2(prior_path, directory / "recommendation_prior.json")
        if conf["gate"]:
            print("FIT GATE", seed, name, flush=True)
            gate = fit_global_gate(train_examples(ds, train, model, prior), regularization=manifest["gate_regularization"])
            write_json(directory / "gate.json", gate.to_dict())
        write_json(directory / "bundle.json", dict(seed=seed, configuration=conf,
                   oracle_label_version=RECOMMENDATION_LABEL_VERSION,
                   training_patient_ids=manifest["splits"][str(seed)]["train"],
                   validation_patient_ids=manifest["splits"][str(seed)]["validation"],
                   alpha=0.5, patient_adaptation="hierarchical_residual",
                   base_checkpoint_sha256=hashlib.sha256((directory / "model.json").read_bytes()).hexdigest()))
        print("EVALUATE RELOADED BUNDLE", seed, name, flush=True)
        result = evaluate_bundle(ds, validation, directory)
        result["seconds"] = time.monotonic() - started
        result["seed"] = seed; result["configuration"] = conf
        write_json(directory / "validation_results.json", result)
        print("DONE", json.dumps(dict(seed=seed, configuration=name, accuracy=result["top1_accuracy"],
                                       regret=result["mean_regret"], seconds=result["seconds"])), flush=True)


def summarize(root):
    manifest = json.loads((root / "manifest.json").read_text())
    ranking = []
    all_results = {}
    for conf in manifest["configurations"]:
        results = [json.loads((root / "runs" / conf["name"] / f"seed_{s}" / "validation_results.json").read_text()) for s in (0, 1, 2)]
        all_results[conf["name"]] = results
        rows = [row for r in results for row in r["rows"]]
        ranking.append(dict(configuration=conf["name"], accuracy=sum(r["hit"] for r in rows)/len(rows),
                            expected_regret=float(np.mean([r["regret"] for r in rows])),
                            realized_accuracy=float(np.mean([r["realized_hit"] for r in rows])),
                            split_accuracies=[r["top1_accuracy"] for r in results], count=len(rows)))
    ranking.sort(key=lambda r: (-r["accuracy"], r["expected_regret"], r["configuration"]))
    winner = ranking[0]["configuration"]
    winner_rows = [row for r in all_results[winner] for row in r["rows"]]
    by_patient = defaultdict(list)
    for row in winner_rows: by_patient[row["patient_id"]].append(float(row["hit"]))
    # Cluster repeated validation patients together; intervals are descriptive,
    # not corrected for model selection or overlapping training sets.
    values = np.asarray([[sum(v), len(v)] for v in by_patient.values()])
    rng = np.random.default_rng(947)
    samples = values[rng.integers(len(values), size=(5000, len(values)))].sum(axis=1)
    ci = np.quantile(samples[:, 0] / samples[:, 1], [.025, .975]).tolist()
    food_diagnostics = []
    for food in [f"synthetic_food_{i}" for i in range(6)]:
        group = [r for r in winner_rows if r["oracle_optimal_food_id"] == food]
        food_diagnostics.append(dict(food=food, count=len(group), fraction=len(group)/len(winner_rows),
                                     recall=sum(r["hit"] for r in group)/len(group) if group else None,
                                     predicted_count=sum(r["model_food_id"] == food for r in winner_rows)))
    summary = dict(oracle_label_version=RECOMMENDATION_LABEL_VERSION, selection=manifest["selection"],
                   winner=winner, ranking=ranking, winner_patient_cluster_ci95=ci,
                   ci_caveat="Descriptive, unadjusted for model selection and overlapping training sets.",
                   unique_validation_patients=len(by_patient), test_evaluated=False,
                   winner_food_diagnostics=food_diagnostics)
    write_json(root / "summary.json", summary)
    for seed in (0, 1, 2):
        shutil.copytree(root / "runs" / winner / f"seed_{seed}", root / "best_models" / f"seed_{seed}", dirs_exist_ok=True)
    write_json(root / "best_models" / "selection.json", summary)
    import csv
    with (root / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["configuration", "seed0_accuracy", "seed1_accuracy", "seed2_accuracy", "pooled_accuracy", "expected_regret", "realized_accuracy"])
        for r in ranking: writer.writerow([r["configuration"], *r["split_accuracies"], r["accuracy"], r["expected_regret"], r["realized_accuracy"]])
    lines = ["# Expected-outcome recommendation study", "", f"Winner: **{winner}**. Validation only; same original splits; 40 epochs; expected_joint_burden_v2.", "",
             "| Configuration | Seed 0 | Seed 1 | Seed 2 | Pooled | Expected regret | Old noisy-label accuracy |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in ranking:
        lines.append("| " + " | ".join([r["configuration"], *[f"{100*x:.2f}%" for x in r["split_accuracies"]], f"{100*r['accuracy']:.2f}%", f"{r['expected_regret']:.6f}", f"{100*r['realized_accuracy']:.2f}%"]) + " |")
    lines += ["", "Selection uses one configuration across seeds, not the best configuration separately per seed.",
              "2,940 validation decisions include repeated patients across splits. The 20 reserved test patients were not evaluated.",
              f"Descriptive patient-cluster 95% interval for the selected configuration: {100*ci[0]:.2f}%–{100*ci[1]:.2f}%. It is not adjusted for model selection.",
              "", "Complete winner bundles are in best_models/seed_0, seed_1 and seed_2. All candidates and per-decision predictions are in runs/.",
              "Model predictions were evaluated after loading model.json, recommendation_prior.json and any gate.json from disk."]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def verify_best(root):
    manifest = json.loads((root / "manifest.json").read_text())
    checks = []
    for seed in (0, 1, 2):
        ds, _, validation = dataset_and_split(manifest, seed)
        directory = root / "best_models" / f"seed_{seed}"
        saved = json.loads((directory / "validation_results.json").read_text())
        loaded = evaluate_bundle(ds, validation, directory)
        assert loaded["rows"] == saved["rows"]
        assert loaded["top1_accuracy"] == saved["top1_accuracy"]
        checks.append(dict(seed=seed, all_prediction_rows_identical=True, count=loaded["count"]))
        print("VERIFIED", seed, flush=True)
    write_json(root / "best_models" / "reload_verification.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--seed", type=int, choices=(0, 1, 2))
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--verify-best", action="store_true")
    args = parser.parse_args()
    if args.prepare: prepare(args.output)
    elif args.seed is not None: run_seed(args.output, args.seed)
    elif args.summarize: summarize(args.output)
    else: verify_best(args.output)
