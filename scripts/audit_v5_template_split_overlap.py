#!/usr/bin/env python3
"""Audit v5 synthetic-patient splits for repeated source baseline profiles.

Reconstructs the seeded source-row resampling used by the v5 generator and
checks the recovered phenotype and starting state against the saved cohort.
It does not open oracle files.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCHES = {
    "development_303": ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5",
    "candidate_404": ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_seed404",
    "confirmation_605": ROOT / "comparisons/food_recommendation_augmented/dataset_nutrition_fodmap_v5_confirmatory_seed605",
}
OUT = ROOT / "comparisons/food_recommendation_augmented/results_nutrition_fodmap_v5/v5_leakage_audit.json"

def main():
    report = {"oracle_access": "This audit never opens oracle.npz.", "batches": {}}
    for name, directory in BATCHES.items():
        if not directory.exists():
            continue
        cohort_rows = []
        for folder in sorted(directory.iterdir()):
            mp = folder / "manifest.json"
            if not folder.is_dir() or not mp.exists():
                continue
            manifest = json.loads(mp.read_text())
            source_path = ROOT / manifest["source_template"]
            if not source_path.exists():
                source_path = ROOT / "scripts/data/selected2d_confirmatory_v4/templates" / Path(manifest["source_template"]).name
            with np.load(source_path, allow_pickle=False) as source:
                source_indices = source["train_indices"].astype(int)
                phenotype = source["phenotype"]
                baseline_gi = source["baseline_gi"]
                baseline_mh = source["baseline_mh"]
            with np.load(folder / "observed.npz", allow_pickle=False) as observed:
                raw = observed["raw"]
                contexts = observed["contexts"]
            n = int(raw.shape[0])
            rng = np.random.default_rng(int(manifest["seed"]) + 90000)
            sampled = rng.choice(source_indices, n, replace=True)
            permutation = rng.permutation(n)
            splits = {k: np.asarray(manifest["splits"][k], dtype=int)
                      for k in ("train", "validation", "test")}
            expected_split = {
                "train": permutation[:len(splits["train"])],
                "validation": permutation[len(splits["train"]):len(splits["train"])+len(splits["validation"])],
                "test": permutation[len(splits["train"])+len(splits["validation"]):],
            }
            split_reconstruction_matches = all(np.array_equal(splits[k], expected_split[k]) for k in splits)
            ids = [set(v.tolist()) for v in splits.values()]
            disjoint = all(ids[i].isdisjoint(ids[j]) for i,j in ((0,1),(0,2),(1,2)))
            covers = set.union(*ids) == set(range(n))
            row_map = {int(x): r for r,x in enumerate(source_indices)}
            source_rows = np.asarray([row_map[int(x)] for x in sampled])
            phen_match = np.array_equal(phenotype[source_rows].astype(np.float32),
                                        contexts[:,0,1:].astype(np.float32))
            start_match = np.array_equal(np.c_[baseline_gi[source_rows], baseline_mh[source_rows]].astype(np.float32),
                                         raw[:,0,-2:].astype(np.float32))
            profile_sets = {k: set(sampled[ix].tolist()) for k,ix in splits.items()}
            train_profiles = profile_sets["train"]
            test_profile_reuse = np.mean([sampled[p] in train_profiles for p in splits["test"]])
            cohort_rows.append({
                "cohort": folder.name,
                "n_patients": n,
                "split_counts": {k:int(len(v)) for k,v in splits.items()},
                "synthetic_patient_splits_disjoint_and_complete": bool(disjoint and covers),
                "reconstructed_seeded_split_matches_manifest": bool(split_reconstruction_matches),
                "reconstructed_source_profiles_match_saved_phenotype_and_start_state": bool(phen_match and start_match),
                "distinct_source_profiles": {k:int(len(profile_sets[k])) for k in splits},
                "distinct_source_profile_overlap": {
                    "train_validation": int(len(profile_sets["train"] & profile_sets["validation"])),
                    "train_test": int(len(profile_sets["train"] & profile_sets["test"])),
                    "validation_test": int(len(profile_sets["validation"] & profile_sets["test"])),
                },
                "fraction_test_patients_with_source_profile_seen_in_train": float(test_profile_reuse),
            })
        rates = [r["fraction_test_patients_with_source_profile_seen_in_train"] for r in cohort_rows]
        pair_names = ("train_validation", "train_test", "validation_test")
        overlaps = {p:[r["distinct_source_profile_overlap"][p] for r in cohort_rows] for p in pair_names}
        report["batches"][name] = {
            "cohort_count":len(cohort_rows),
            "all_synthetic_patient_splits_disjoint_and_complete":all(r["synthetic_patient_splits_disjoint_and_complete"] for r in cohort_rows),
            "all_seeded_split_reconstructions_match":all(r["reconstructed_seeded_split_matches_manifest"] for r in cohort_rows),
            "all_source_profile_reconstructions_match":all(r["reconstructed_source_profiles_match_saved_phenotype_and_start_state"] for r in cohort_rows),
            "test_patients_with_train_seen_source_profile_fraction_mean":float(np.mean(rates)),
            "test_patients_with_train_seen_source_profile_fraction_range":[float(np.min(rates)),float(np.max(rates))],
            "distinct_source_profile_overlap_mean_and_range":{p:{"mean":float(np.mean(v)),"range":[int(np.min(v)),int(np.max(v))]} for p,v in overlaps.items()},
            "cohorts":cohort_rows,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(OUT)
    for name,b in report["batches"].items():
        print(name,b["cohort_count"],round(100*b["test_patients_with_train_seen_source_profile_fraction_mean"],1),b["test_patients_with_train_seen_source_profile_fraction_range"])

if __name__ == "__main__":
    main()
