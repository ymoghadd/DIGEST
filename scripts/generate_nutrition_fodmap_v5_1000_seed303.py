#!/usr/bin/env python3
"""Generate the 1,000-patient v5 cohorts used by the seed-303 comparison."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_1000_patients"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed-start", type=int, default=303101)
    parser.add_argument("--seed-end", type=int, default=303115)
    parser.add_argument("--patients", type=int, default=1000)
    args = parser.parse_args()
    if args.seed_end < args.seed_start:
        raise ValueError("--seed-end must be greater than or equal to --seed-start")
    if args.patients < 100:
        raise ValueError("--patients must be at least 100")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output must be empty: {args.output}")

    train = int(args.patients * .70)
    validation = int(args.patients * .15)
    split_counts = {"train": train, "validation": validation,
                    "test": args.patients - train - validation}
    source = ROOT / "scripts/generate_nutrition_fodmap_v5.py"
    spec = importlib.util.spec_from_file_location("generate_nutrition_fodmap_v5", source)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    generator.N_PATIENTS = args.patients
    generator.SPLIT_COUNTS = split_counts

    args.output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(generator.CATALOG_PATH.read_text())
    shutil.copy2(generator.CATALOG_PATH, args.output / "food_catalog.json")
    seeds = range(args.seed_start, args.seed_end + 1)
    cohorts = []
    for scenario in generator.SCENARIO_SLOPES:
        for index, seed in enumerate(seeds):
            folder = generator.generate(
                seed, generator.SOURCE_SEEDS[index % len(generator.SOURCE_SEEDS)],
                scenario, catalog, args.output,
            )
            cohorts.append(folder.name)
            print(f"GENERATED {folder}", flush=True)

    manifest = {
        "dataset_variant": "nutrition_fodmap_v5_1000_patients_seed303",
        "patients_per_cohort": args.patients,
        "cohort_count": len(cohorts),
        "total_patients": len(cohorts) * args.patients,
        "seeds": list(seeds),
        "scenarios": list(generator.SCENARIO_SLOPES),
        "split_counts": split_counts,
        "cohorts": cohorts,
    }
    (args.output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
