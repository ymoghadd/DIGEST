#!/usr/bin/env python3
"""Recreate the Selected 2D confirmatory synthetic cohorts.

Only train-split baseline templates are distributed. All longitudinal food
exposures and outcomes (including oracle outcomes) are freshly simulated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digest.synthetic.serving_scaled_v4_simulator import Simulator

ASSETS = ROOT / "scripts" / "data" / "selected2d_confirmatory_v4"
TEMPLATES = ASSETS / "templates"
CATALOG = ASSETS / "food_catalog.json"
DEFAULT_OUT = ROOT / "comparisons" / "food_recommendation_augmented" / "dataset_serving_scaled_v4_selected2d_confirmatory"
SCENARIO_SLOPES = {"no_predictive": 0.0, "weak": 0.35, "moderate": 0.9}
SEEDS = tuple(range(202701, 202716))
SOURCE_SEEDS = (101, 202, 303)
N_PATIENTS, N_OBSERVATIONS = 100, 30
SPLIT_COUNTS = (70, 15, 15)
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
SOURCE_MANIFEST_SHA256 = {
    ("no_predictive", 101): "14c38fa8d4a6f942bfcbf8e33eaf3722f0a7442506422caf71e2542e6b4deb39",
    ("no_predictive", 202): "afe60cd5c6067d98c3351ca85977fe2976eac5c26e3caec28e7aa655591e6c7a",
    ("no_predictive", 303): "1c7f527ffb618aeccb3e7640608fc44d9ea08d35aec7876e8fa6c07c2d4a8dbb",
    ("weak", 101): "edc1e97d059295f4319dc3a09b87dd6e565d59608facebf32f56f4c5b9385271",
    ("weak", 202): "118e6ece045cdedd09eb72cb7c337ae4872845c85c5313f9078d199ab9d92923",
    ("weak", 303): "aee16d9c81fc0965ff16f506837e9741c00d4ea5d9943195f4418c6bc999ca67",
    ("moderate", 101): "b2ab3b763b097183cdf4f64bd73e691f4d884ea77a25c9dd05338eab5eb190fd",
    ("moderate", 202): "2238ac935c31e743d18abf9e17acbd1c7ac5bac79fa66bbe5406a2553e1d2870",
    ("moderate", 303): "4fb72a4654d70719f8d562802d0f8244c49450c705b1615a3ea08df3330fc953",
}


def logit(value: float) -> float:
    p = np.clip(value, 1e-6, 1 - 1e-6)
    return float(np.log(p) - np.log1p(-p))


def generate(seed: int, source_seed: int, scenario: str, catalog: dict, out: Path) -> Path:
    template_path = TEMPLATES / f"{scenario}_{source_seed}.npz"
    with np.load(template_path, allow_pickle=False) as template:
        train_indices = template["train_indices"].astype(int)
        phenotype = template["phenotype"]
        baseline_gi = template["baseline_gi"]
        baseline_mh = template["baseline_mh"]
        names = template["feature_names"].tolist()
    if tuple(names) != BASELINE_NAMES or len(train_indices) != 70:
        raise ValueError(f"Invalid train-only template: {template_path}")

    sim = Simulator(seed, catalog, alignment=0.0)
    rng = np.random.default_rng(seed + 90000)
    # Preserve the source cohort's original patient indices for exact sampling
    # behavior, while only distributing feature values for its training split.
    sampled_source_indices = rng.choice(train_indices, N_PATIENTS, replace=True)
    row_for_source_index = {int(source_ix): j for j, source_ix in enumerate(train_indices)}
    rows = np.asarray([row_for_source_index[int(i)] for i in sampled_source_indices])
    phenotype, baseline_gi, baseline_mh = phenotype[rows], baseline_gi[rows], baseline_mh[rows]
    split_perm = rng.permutation(N_PATIENTS)
    splits = {"train": split_perm[:70].tolist(),
              "validation": split_perm[70:85].tolist(),
              "test": split_perm[85:].tolist()}

    raw = np.zeros((N_PATIENTS, N_OBSERVATIONS, 6))
    context_width = 1 + len(catalog["evidence_features"][0]) + len(names)
    contexts = np.zeros((N_PATIENTS, N_OBSERVATIONS, context_width))
    actions = np.zeros((N_PATIENTS, N_OBSERVATIONS), dtype=int)
    memories = np.zeros((N_PATIENTS, N_OBSERVATIONS, 2))
    truth = np.zeros((N_PATIENTS, N_OBSERVATIONS - 1, len(sim.doses), 2))
    feature_index = {name: i for i, name in enumerate(names)}
    parameters = []
    for p in range(N_PATIENTS):
        gi_latent = sum(phenotype[p, feature_index[n]] - .5
                        for n in ("gi_abdominal_pain", "gi_bloating"))
        mh_latent = sum(phenotype[p, feature_index[n]] - .5
                        for n in ("mh_depressed_mood", "mh_stress_level"))
        slope = SCENARIO_SLOPES[scenario]
        fodmap_profile = np.ones(len(sim.family_names))
        fodmap_profile[-1] = 0
        patient = {
            "baseline": .25 * np.array([logit(baseline_gi[p]), logit(baseline_mh[p])])
                        + rng.normal(0, .15, 2),
            "sensitivity": rng.normal(0, .35, 2) + slope * np.array([gi_latent, mh_latent]),
            "coupling": float(rng.uniform(-.6, .6)),
            "fodmap_sensitivity": float(max(0, .5 + slope *
                (phenotype[p, feature_index["gi_abdominal_pain"]] - .5) + rng.normal(0, .45))),
            "fodmap_profile": fodmap_profile,
        }
        parameters.append({k: np.asarray(v).tolist() for k, v in patient.items()})
        y = np.array([baseline_gi[p], baseline_mh[p]])
        memory = np.zeros(2)
        for step in range(N_OBSERVATIONS):
            context = float(rng.normal(0, .6))
            food = 0 if step == 0 else actions[p, step]
            raw[p, step] = np.r_[sim.doses[food], y]
            contexts[p, step] = np.r_[context, catalog["evidence_features"][food], phenotype[p]]
            memories[p, step] = memory
            if step == N_OBSERVATIONS - 1:
                break
            for candidate_food in range(len(sim.doses)):
                truth[p, step, candidate_food] = sim.mean(candidate_food, y, context, memory, patient)
            food = int(rng.integers(len(sim.doses)))
            actions[p, step + 1] = food
            next_y = sim.observed(food, y, context, memory, patient, rng)
            memory = sim.update_memory(memory, y, food)
            y = next_y

    folder = out / f"{scenario}_{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "observed.npz", raw=raw, contexts=contexts, actions=actions,
                        baseline_feature_names=np.asarray(names))
    np.savez_compressed(folder / "oracle.npz", means=truth, memories=memories)
    manifest = {
        "scenario": scenario, "seed": seed, "source_seed": source_seed,
        "baseline_templates": "sampled with replacement from source training patients only",
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256[(scenario, source_seed)],
        "patient_ids": [f"fresh:{scenario}:{seed}:{p}" for p in range(N_PATIENTS)],
        "splits": splits, "simulator_seed": seed,
        "observed_sha256": hashlib.sha256((folder / "observed.npz").read_bytes()).hexdigest(),
        "oracle_sha256": hashlib.sha256((folder / "oracle.npz").read_bytes()).hexdigest(),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT,
                        help=f"output directory (default: {DEFAULT_OUT})")
    args = parser.parse_args()
    catalog = json.loads(CATALOG.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIO_SLOPES:
        for i, seed in enumerate(SEEDS):
            source_seed = SOURCE_SEEDS[i % len(SOURCE_SEEDS)]
            folder = generate(seed, source_seed, scenario, catalog, args.output)
            print(folder, flush=True)


if __name__ == "__main__":
    main()
