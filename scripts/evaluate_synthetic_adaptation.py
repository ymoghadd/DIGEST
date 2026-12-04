"""Compare saved population predictions with train-calibrated prefix adaptation."""
import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path

from digest.model import JointSymptomRiskModel
from digest.synthetic.simulator import load_observed
from digest.synthetic.evaluation import (
    ADAPTATION_WINDOW, _estimate_population_food_response_prior,
    _food_response_candidates, _food_response_loss_trace, _select_food_response_scale,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    model = JointSymptomRiskModel.load(args.input / "model.json")
    observed = {t.patient_id: t for t in load_observed(args.input / "observed.json")}
    manifest = json.loads((args.input / "split_manifest.json").read_text())
    config = json.loads((args.input / "model_config.json").read_text())
    mode = config.get("food_response_mode", "signed")
    train = [observed[pid] for pid in manifest["train"]]
    print("Calibrating adaptation on training patients", flush=True)
    prior = _estimate_population_food_response_prior(model, train, mode)
    previous_prior = config["food_response_prior"]
    candidates = _food_response_candidates(mode)
    methods = {name: {"squared_error": 0.0, "scale_counts": Counter()}
               for name in ("population", "saved_adaptation", "calibrated_adaptation")}
    n_values = 0
    n_transitions = 0
    print(f"Evaluating {args.split} next-step predictions", flush=True)
    for pid in manifest[args.split]:
        trajectory = observed[pid]
        trace = _food_response_loss_trace(model, trajectory, candidates)
        for index, row in enumerate(trace):
            prefix = trace[max(0, index - ADAPTATION_WINDOW):index]
            scales = {"population": 1.0}
            for name, parameters, default_strength in (
                ("saved_adaptation", previous_prior, 0.05),
                ("calibrated_adaptation", prior, 0.0),
            ):
                scales[name] = _select_food_response_scale(
                    prefix, candidates, parameters["mean"], parameters["variance"],
                    parameters.get("prior_strength", default_strength))
            for name, scale in scales.items():
                methods[name]["squared_error"] += row[candidates.index(scale)]
                methods[name]["scale_counts"][str(scale)] += 1
            target = trajectory.observations[index + 1].symptoms
            n_values += len(target.gi) + len(target.mh)
            n_transitions += 1
    for metrics in methods.values():
        metrics["rmse"] = sqrt(metrics.pop("squared_error") / n_values)
    result = {"source": str(args.input), "split": args.split,
              "patient_count": len(manifest[args.split]), "transition_count": n_transitions,
              "note": "Observed next-step symptom RMSE; no oracle labels or LLM calls. Population predictor is unchanged.",
              "calibrated_prior": prior, "methods": methods}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
