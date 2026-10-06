"""Save the actual nutrient matrices used by the Food4HealthKG sidecar run."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dataset/foodkg_extension"
SCORES = OUT / "food_scores.csv"
SOURCE = Path("/tmp/food4healthkg-upstream/food_nutrient.csv.zip")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with SCORES.open() as f:
        score_rows = list(csv.DictReader(f))
    selected = {r["fdc_id"]: r["food_name"] for r in score_rows}
    amounts, counts, names, units = {}, {}, {}, {}
    with zipfile.ZipFile(SOURCE) as z, z.open("food_nutrient.csv") as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw)):
            food, nutrient = row["fdc_id"], row["nutrient_id"]
            names[nutrient] = row["nutrient_name"]
            units[nutrient] = row["nutrient_unit"]
            if food not in selected:
                continue
            key = food, nutrient
            amounts[key] = amounts.get(key, 0.) + float(row["amount"])
            counts[key] = counts.get(key, 0) + 1
    nutrient_ids = sorted(names, key=int)
    raw_matrix = np.array([[amounts.get((food, nutrient), 0.) / counts.get((food, nutrient), 1)
                            for nutrient in nutrient_ids] for food in selected], dtype=float)
    lo = raw_matrix.min(axis=1, keepdims=True)
    span = np.ptp(raw_matrix, axis=1, keepdims=True)
    normalized = np.divide(raw_matrix - lo, span, out=np.zeros_like(raw_matrix), where=span > 0)
    ids = list(selected)
    for filename, matrix in (("food_nutrient_vectors_raw.csv", raw_matrix),
                             ("food_nutrient_vectors_minmax.csv", normalized)):
        with (OUT / filename).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["fdc_id", "food_name", *nutrient_ids])
            for i, food in enumerate(ids):
                writer.writerow([food, selected[food], *[f"{x:.12g}" for x in matrix[i]]])
    manifest = {
        "extension": "Food4HealthKG supported real-food candidate sidecar",
        "candidate_count": len(ids), "nutrient_dimension_count": len(nutrient_ids),
        "candidate_order": ids,
        "nutrients": [{"nutrient_id": n, "name": names[n], "unit": units[n]} for n in nutrient_ids],
        "raw_input": "Mean released nutrient amount by FoodData Central ID and nutrient ID; missing cell stored as zero (unreported, not asserted absent).",
        "normalized_input": "Per-food min-max across the 212 released nutrient dimensions; same operation used by FoodKG scorer.",
        "foodkg_output": "food_scores.csv; reconstructed evidence channels, not exact original published weights.",
        "not_linked_to_six_week_oracle": True,
        "strategy_crosswalk": "strategy_entity_crosswalk.csv; NCC3001 resolves only to species-level B. longum; low-FODMAP and usual-care arms remain unmapped to food candidates.",
        "source_urls": [
            "https://github.com/ccszbd/Food4healthKG/tree/eae4c2124d65c40fb92910c3bb1ecf524272baed",
            "https://github.com/ccszbd/Food4healthKG/blob/eae4c2124d65c40fb92910c3bb1ecf524272baed/food_nutrient.csv.zip",
        ],
        "sha256": {"nutrient_archive": sha(SOURCE),
                   "food_scores.csv": sha(SCORES),
                   "food_nutrient_vectors_raw.csv": sha(OUT / "food_nutrient_vectors_raw.csv"),
                   "food_nutrient_vectors_minmax.csv": sha(OUT / "food_nutrient_vectors_minmax.csv"),
                   "strategy_entity_crosswalk.csv": sha(OUT / "strategy_entity_crosswalk.csv")},
    }
    (OUT / "input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidate_count", "nutrient_dimension_count", "not_linked_to_six_week_oracle")}, indent=2))


if __name__ == "__main__":
    main()
