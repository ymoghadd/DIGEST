"""Read-only schema check for training the frozen original-task architectures."""
import hashlib
import argparse
import json
import csv
import io
import sqlite3
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEW = HERE.parent / "dataset"
ORIGINAL = ROOT / "comparisons/joint_nonlinear_calibrated/corrected_dataset_v2_food_compounds_weighted_graph/with_exposure_descriptors/dataset"
OUT = HERE / "unmodified_comparators_2026_10_06/compatibility_audit.json"
GRAPH = ROOT / "comparisons/food4healthkg/reconstruction-v2/graph.sqlite"
NUTRIENTS = Path("/tmp/food4healthkg-upstream/food_nutrient.csv.zip")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    global NEW, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=NEW)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    NEW, OUT = args.dataset_root.resolve(), args.output
    new_path = NEW / "seed_101/observed.npz"
    old_path = ORIGINAL / "seed_101/observed.npz"
    with np.load(new_path, allow_pickle=False) as arrays:
        new_schema = {key: list(arrays[key].shape) for key in arrays.files}
    with np.load(old_path, allow_pickle=False) as arrays:
        original_schema = {key: list(arrays[key].shape) for key in arrays.files}
    catalog_path = ORIGINAL / "food_catalog.json"
    catalog = json.loads(catalog_path.read_text())
    manifest_path = NEW / "seed_101/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    required = ("raw", "contexts", "actions", "candidate_doses")
    missing = [key for key in required if key not in new_schema]
    terms = ("fodmap", "ncc3001", "bifidobacterium longum", "usual care")
    graph_counts = {term: 0 for term in terms}
    graph_examples = {term: [] for term in terms}
    with sqlite3.connect(f"file:{GRAPH}?mode=ro", uri=True) as db:
        for row in db.execute("SELECT source, subject, predicate, object FROM triples"):
            searchable = " ".join(row).lower()
            for term in terms:
                if term in searchable:
                    graph_counts[term] += 1
                    if len(graph_examples[term]) < 3:
                        graph_examples[term].append(row)
        species = "<http://nlp_microbe.ccnu.edu.cn/entity/216816>"
        species_sources = [list(row) for row in db.execute(
            "SELECT source, predicate, subject, object FROM triples WHERE subject=? OR object=?",
            (species, species))]
    nutrient_counts = {term: set() for term in ("fodmap", "ncc3001", "bifidobacterium", "probiotic")}
    with zipfile.ZipFile(NUTRIENTS) as archive:
        with archive.open("food_nutrient.csv") as source:
            for row in csv.DictReader(io.TextIOWrapper(source)):
                name = row["food_name"].lower()
                for term in nutrient_counts:
                    if term in name:
                        nutrient_counts[term].add(row["fdc_id"])
    assert len(catalog["foods"]) == 42
    assert new_schema["outcomes"] == [100, 6, 2]
    assert original_schema["candidate_doses"] == [100, 12, 42, 30]
    assert len(manifest["arms"]) == 3
    report = {
        "requested_dataset": str(NEW.relative_to(ROOT)),
        "requested_dataset_seed_101_observed_schema": new_schema,
        "original_corrected_v2_seed_101_observed_schema": original_schema,
        "requested_strategy_ids": manifest["arms"],
        "original_food_count": len(catalog["foods"]),
        "missing_original_model_input_arrays": missing,
        "foodkg_released_graph_term_counts": graph_counts,
        "foodkg_released_graph_term_examples": graph_examples,
        "foodkg_b_longum_species_node": species,
        "foodkg_b_longum_species_edge_sources": sorted({row[0] for row in species_sources}),
        "foodkg_b_longum_species_depression_edge_count": sum(
            row[0] == "MENDA_Depression.jsonld" for row in species_sources),
        "foodkg_released_nutrient_food_name_counts": {
            term: len(ids) for term, ids in nutrient_counts.items()},
        "foodkg_input_limitation": "A B. longum species node exists, but no NCC3001 strain node, low-FODMAP diet-program node, or three-arm nutrient/food menu vectors are supplied. Generic probiotic foods cannot be identified with daily NCC3001.",
        "original_gbdt_and_doflow_can_train_without_an_input_target_adapter": False,
        "original_foodkg_can_score_probiotic_strategy_without_new_graph_node_and_edges": False,
        "unmodified_architecture_results_on_requested_dataset": None,
        "reason": "The requested data encode one three-arm six-week assignment and weekly GI/HADS-D proxies. The original training pipeline consumes 12 decisions among 42 foods with candidate compound-dose arrays and next-day GI/MH targets.",
        "source_sha256": {
            str(new_path.relative_to(ROOT)): digest(new_path),
            str(manifest_path.relative_to(ROOT)): digest(manifest_path),
            str(old_path.relative_to(ROOT)): digest(old_path),
            str(catalog_path.relative_to(ROOT)): digest(catalog_path),
            str(GRAPH.relative_to(ROOT)): digest(GRAPH),
            str(NUTRIENTS): digest(NUTRIENTS),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"missing": missing,
                      "six_week_shape": new_schema["outcomes"],
                      "original_candidate_shape": original_schema["candidate_doses"]}, indent=2))


if __name__ == "__main__":
    main()
