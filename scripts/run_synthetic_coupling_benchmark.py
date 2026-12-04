"""Run fixed-configuration synthetic coupling scenarios on patient-held-out data."""
import argparse
import json
from pathlib import Path
from digest.synthetic import SCENARIOS, SimulatorConfig, generate_dataset
from digest.synthetic.evaluation import ADAPTATION_VERSION, FitConfig, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--patients", type=int, default=100)
    parser.add_argument("--observations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", action="store_true", help="Skip scenarios with an existing completed results.json.")
    parser.add_argument("--llm-model", action="append", default=[],
                        help="Local Qwen/Mistral checkpoint directory; repeat to compare frozen models.")
    parser.add_argument("--food-response-mode", choices=("signed", "positive"), default="signed",
                        help="Patient response scale grid; signed permits reversed effects (default).")
    parser.add_argument("--llm-adapt-patients", action=argparse.BooleanOptionalAction, default=True,
                        help="Give the LLM prefix-adapted patient predictions (default: enabled).")
    parser.add_argument("--patient-adaptation", choices=("hierarchical", "hierarchical_temporal", "coefficients", "scale"), default="hierarchical",
                        help="Hierarchical observed dynamics (default), hierarchical_temporal with original history/state features, residual coefficients, or scale.")
    args = parser.parse_args()
    summary = {}
    for name in args.scenarios:
        scenario_root = Path(args.output) / name
        if args.resume and (scenario_root / "results.json").exists():
            saved_config = json.loads((scenario_root / "model_config.json").read_text())
            expected = {"adaptation_version": ADAPTATION_VERSION,
                        "patient_adaptation": args.patient_adaptation,
                        "food_response_mode": args.food_response_mode,
                        "llm_adapt_patients": args.llm_adapt_patients,
                        "llm_models": args.llm_model}
            if any(saved_config.get(key) != value for key, value in expected.items()):
                parser.error(f"Cannot resume {name}: saved recommendation settings differ; use a new output directory or omit --resume.")
            print(f"Scenario {name}: reusing existing results", flush=True)
            result = json.loads((scenario_root / "results.json").read_text())
            summary[name] = {"ground_truth": result["ground_truth"], "test": result["evaluation"]["test"], "diagnostics": result["diagnostics"]["test"]}
            continue
        print(f"Scenario {name}", flush=True)
        dataset = generate_dataset(SimulatorConfig(seed=args.seed, patients=args.patients,
                                   observations=args.observations, coupling=SCENARIOS[name]))
        result = run_benchmark(dataset, scenario_root, FitConfig(epochs=args.epochs),
                               progress=lambda message: print(message, flush=True), llm_models=args.llm_model,
                               food_response_mode=args.food_response_mode,
                               llm_adapt_patients=args.llm_adapt_patients, patient_adaptation=args.patient_adaptation)
        summary[name] = {"ground_truth": result["ground_truth"],
                         "test": result["evaluation"]["test"], "diagnostics": result["diagnostics"]["test"]}
        print(json.dumps({"scenario": name, "test": result["evaluation"]["test"]["existing_ablation_metrics"]}), flush=True)
    (Path(args.output) / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
