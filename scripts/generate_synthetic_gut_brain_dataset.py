"""Generate observed trajectories and separate reproducible oracle metadata."""
import argparse
import json
from pathlib import Path
from digest.synthetic import SCENARIOS, SimulatorConfig, generate_dataset
from digest.synthetic.evaluation import transition_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="combined")
    parser.add_argument("--patients", type=int, default=100)
    parser.add_argument("--observations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    dataset = generate_dataset(SimulatorConfig(seed=args.seed, patients=args.patients,
                               observations=args.observations, coupling=SCENARIOS[args.scenario]))
    dataset.save(args.output)
    diagnostics = transition_diagnostics(dataset.observed)
    (Path(args.output) / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    print(f"Saved {len(dataset.observed)} patient trajectories to {args.output}")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
