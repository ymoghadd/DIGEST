#!/usr/bin/env python3
"""Generate the nutrition/FODMAP-augmented synthetic benchmark (v5)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic.serving_scaled_nutrition_fodmap_v5_simulator import (
    OBSERVATION_NOISE_SD, ORACLE_QUADRATURE_ORDER, Simulator, logit,
)

ASSETS = ROOT / "scripts/data/nutrition_fodmap_v5"
TEMPLATES = ROOT / "scripts/data/selected2d_confirmatory_v4/templates"
CATALOG_PATH = ASSETS / "food_catalog.json"
DEFAULT_OUT = ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5"
SCENARIO_SLOPES = {"no_predictive": 0.0, "weak": 0.35, "moderate": 0.9}
SEEDS = tuple(range(303101, 303116))
SOURCE_SEEDS = (101, 202, 303)
N_PATIENTS, N_OBSERVATIONS = 200, 30
SPLIT_COUNTS = {"train": 140, "validation": 30, "test": 30}
BASELINE_NAMES = (
    "gi_abdominal_pain", "gi_bloating", "gi_constipation", "gi_diarrhea",
    "gi_nausea", "mh_anxiety", "mh_concentration_difficulty",
    "mh_depressed_mood", "mh_sleep_disturbance", "mh_stress_level",
    "context_activity_level", "context_day_of_week_cos",
    "context_day_of_week_sin", "context_ibs_medication_use",
    "context_policy_observational", "context_policy_randomized",
    "context_poor_sleep", "context_recent_illness", "context_sleep_hours",
    "context_stress",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(seed: int, source_seed: int, scenario: str, catalog: dict, out: Path):
    template_path = TEMPLATES / f"{scenario}_{source_seed}.npz"
    with np.load(template_path, allow_pickle=False) as template:
        train_indices = template["train_indices"].astype(int)
        phenotype = template["phenotype"]
        baseline_gi = template["baseline_gi"]
        baseline_mh = template["baseline_mh"]
        names = template["feature_names"].tolist()
    if tuple(names) != BASELINE_NAMES or len(train_indices) != 70:
        raise ValueError(f"Unexpected train-only source template: {template_path}")

    simulator = Simulator(seed, catalog, alignment=0.0)
    rng = np.random.default_rng(seed + 90000)
    sampled_source_indices = rng.choice(train_indices, N_PATIENTS, replace=True)
    row_for_index = {int(i): row for row, i in enumerate(train_indices)}
    rows = np.asarray([row_for_index[int(i)] for i in sampled_source_indices])
    phenotype = phenotype[rows]
    baseline_gi = baseline_gi[rows]
    baseline_mh = baseline_mh[rows]
    split_perm = rng.permutation(N_PATIENTS)
    n_train = SPLIT_COUNTS["train"]
    n_val = SPLIT_COUNTS["validation"]
    splits = {
        "train": split_perm[:n_train].tolist(),
        "validation": split_perm[n_train:n_train + n_val].tolist(),
        "test": split_perm[n_train + n_val:].tolist(),
    }

    raw = np.zeros((N_PATIENTS, N_OBSERVATIONS, simulator.feature_count + 2), dtype=np.float32)
    contexts = np.zeros((N_PATIENTS, N_OBSERVATIONS, 1 + len(BASELINE_NAMES)), dtype=np.float32)
    actions = np.zeros((N_PATIENTS, N_OBSERVATIONS), dtype=np.int16)
    memories = np.zeros((N_PATIENTS, N_OBSERVATIONS, 2), dtype=np.float32)
    oracle = np.zeros((N_PATIENTS, N_OBSERVATIONS - 1, simulator.food_count, 2), dtype=np.float32)
    for p in range(N_PATIENTS):
        baseline_state = np.asarray([baseline_gi[p], baseline_mh[p]], dtype=float)
        patient = simulator.new_patient(
            baseline_state, phenotype[p], BASELINE_NAMES,
            SCENARIO_SLOPES[scenario], rng,
        )
        y = baseline_state.copy()
        memory = np.zeros(2, dtype=float)
        for t in range(N_OBSERVATIONS):
            context = float(rng.normal(0, 0.6))
            previous_food = 0 if t == 0 else int(actions[p, t])
            raw[p, t] = np.r_[simulator.features[previous_food], y]
            contexts[p, t] = np.r_[context, phenotype[p]]
            memories[p, t] = memory
            if t == N_OBSERVATIONS - 1:
                break
            oracle[p, t] = simulator.mean_all(y, context, memory, patient)
            food = int(rng.integers(simulator.food_count))
            actions[p, t + 1] = food
            next_y = simulator.observed(food, y, context, memory, patient, rng)
            memory = simulator.update_memory(memory, y, food)
            y = next_y

    folder = out / f"{scenario}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        folder / "observed.npz", raw=raw, contexts=contexts, actions=actions,
        baseline_feature_names=np.asarray(BASELINE_NAMES),
    )
    np.savez_compressed(folder / "oracle.npz", means=oracle, memories=memories)
    manifest = {
        "dataset_version": "nutrition_fodmap_v5",
        "scenario": scenario,
        "scenario_sensitivity_slope": SCENARIO_SLOPES[scenario],
        "seed": seed,
        "source_seed": source_seed,
        "source_template": str(template_path.relative_to(ROOT)),
        "source_template_sha256": sha256(template_path),
        "baseline_templates": "sampled with replacement from source training patients only",
        "patient_ids": [f"fresh:nutrition_fodmap_v5:{scenario}:{seed}:{p}" for p in range(N_PATIENTS)],
        "splits": splits,
        "split_counts": SPLIT_COUNTS,
        "simulator_seed": seed,
        "catalog_sha256": sha256(out / "food_catalog.json"),
        "observed_sha256": sha256(folder / "observed.npz"),
        "oracle_sha256": sha256(folder / "oracle.npz"),
        "simulation": {
            "foods": simulator.food_count,
            "observations_per_patient": N_OBSERVATIONS,
            "transitions_per_patient": N_OBSERVATIONS - 1,
            "factual_food_assignment": "uniform random over all catalog items at each transition",
            "context": "Normal(0, 0.6)",
            "logit_noise_sd": OBSERVATION_NOISE_SD,
            "oracle_quadrature_order": ORACLE_QUADRATURE_ORDER,
            "feature_inputs": catalog["feature_names"],
            "hidden_patient_parameters_saved": False,
        },
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                    help="Cohort seeds; defaults to the published v5 development batch.")
    args = ap.parse_args()
    catalog = json.loads(CATALOG_PATH.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    catalog_out = args.output / "food_catalog.json"
    if catalog_out.exists() and sha256(catalog_out) != sha256(CATALOG_PATH):
        raise ValueError(f"Existing catalog differs from source asset: {catalog_out}")
    if not catalog_out.exists():
        shutil.copy2(CATALOG_PATH, catalog_out)
    for scenario in SCENARIO_SLOPES:
        for i, seed in enumerate(args.seeds):
            source_seed = SOURCE_SEEDS[i % len(SOURCE_SEEDS)]
            print(generate(seed, source_seed, scenario, catalog, args.output), flush=True)


if __name__ == "__main__":
    main()
