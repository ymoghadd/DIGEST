"""Fit train-only recommendation adaptation and evaluate a saved population checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from digest.model import JointSymptomRiskModel
from digest.synthetic import SimulatorConfig, generate_dataset
from digest.synthetic.config import Coupling
from digest.synthetic.simulator import load_observed
from digest.synthetic.adaptation import fit_prior
from digest.synthetic.hierarchical import fit_prior as fit_hierarchical_prior
from digest.synthetic.temporal_hierarchical import fit_prior as fit_temporal_prior
from digest.synthetic.evaluation import evaluate_existing_recommender
from digest.synthetic.llm import FrozenLocalHFRecommendationClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=["validation"])
    parser.add_argument("--llm-model", help="Optional local checkpoint; when supplied, LLM failures stop evaluation.")
    parser.add_argument("--patient-adaptation", choices=("hierarchical", "hierarchical_temporal", "coefficients"), default="hierarchical")
    args = parser.parse_args()
    client = FrozenLocalHFRecommendationClient(args.llm_model) if args.llm_model else None
    if client is not None and not client.available():
        raise RuntimeError(client.error)
    config = json.loads((args.input / "simulator_config.json").read_text())
    config["coupling"] = Coupling(**config["coupling"])
    dataset = generate_dataset(SimulatorConfig(**config))
    if dataset.observed != load_observed(args.input / "observed.json"):
        raise ValueError("Regenerated data differ from saved observations; cannot reuse this checkpoint")
    train, validation, test = dataset.splits()
    manifest = json.loads((args.input / "split_manifest.json").read_text())
    groups = {"train": train, "validation": validation, "test": test}
    if any([t.patient_id for t in group] != manifest[name] for name, group in groups.items()):
        raise ValueError("Saved patient splits differ from regenerated splits")
    model = JointSymptomRiskModel.load(args.input / "model.json")
    fitters = {"hierarchical": fit_hierarchical_prior, "hierarchical_temporal": fit_temporal_prior, "coefficients": fit_prior}
    print(f"Fitting {args.patient_adaptation} on training patients", flush=True)
    prior = fitters[args.patient_adaptation](model, train)
    source_root = Path(__file__).resolve().parents[1]
    result = {"coefficient_prior": prior, "source": str(args.input),
              "checkpoint_sha256": hashlib.sha256((args.input / "model.json").read_bytes()).hexdigest(),
              "patient_adaptation": args.patient_adaptation,
              "source_sha256": {str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [Path(__file__).resolve(), source_root / "src/digest/recommender.py",
                                             *sorted((source_root / "src/digest/synthetic").glob("*.py"))]},
              "evaluation": {}}
    for name in args.splits:
        entries = result["evaluation"][name] = {}
        methods = [("population", False, None), ("adapted", True, None)]
        if client is not None:
            methods.append(("llm", True, client))
        for label, adapt, llm in methods:
            print(f"Evaluating {name}: {label}", flush=True)
            entries[label] = evaluate_existing_recommender(
                dataset, groups[name], model, adapt_patients=adapt, patient_adaptation=args.patient_adaptation,
                coefficient_prior=prior, llm_client=llm)
            print(json.dumps({key: value for key, value in entries[label].items() if key != "rows"}), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
