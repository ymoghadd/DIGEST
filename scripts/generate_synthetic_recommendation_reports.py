#!/usr/bin/env python3
"""Create per-scenario oracle/model recommendation reports and plots."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path("/home/ubuntu/GBDT/artifacts/synthetic-benchmark-mistral")
SCENARIOS = ("null", "direct", "mediated", "combined", "reverse", "bidirectional")


def main() -> None:
    for scenario in SCENARIOS:
        directory = ROOT / scenario
        results = json.loads((directory / "results.json").read_text())
        mapping = json.loads((directory / "food_mapping.json").read_text())
        names = {food["food_id"]: food["name"] for food in mapping["foods"]}
        rows = results["evaluation"]["test"]["existing_recommender"]["rows"]
        records = []
        for row in rows:
            record = dict(row)
            record["oracle_optimal_food_name"] = names.get(row["oracle_optimal_food_id"], row["oracle_optimal_food_id"])
            record["model_food_name"] = names.get(row["model_food_id"], row["model_food_id"])
            record["observed_food_name"] = names.get(row["observed_food_id"], row["observed_food_id"])
            records.append(record)

        report = {
            "scenario": scenario,
            "source_results": str(directory / "results.json"),
            "oracle_definition": "lowest weighted joint GI/MH counterfactual burden across the six synthetic candidate foods",
            "food_mapping": names,
            "summary": {
                key: results["evaluation"]["test"]["existing_recommender"].get(key)
                for key in ("count", "top1_accuracy", "mean_regret", "observed_action_optimal_fraction", "mean_model_rank")
            },
            "records": records,
        }
        (directory / "recommendation_comparison.json").write_text(json.dumps(report, indent=2) + "\n")

        fields = ["patient_id", "target_index", "oracle_optimal_food_id", "oracle_optimal_food_name",
                  "model_food_id", "model_food_name", "observed_food_id", "observed_food_name",
                  "hit", "model_rank", "regret", "selection_source"]
        with (directory / "recommendation_comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: record.get(field) for field in fields} for record in records)

        food_ids = list(names)
        oracle_counts = Counter(record["oracle_optimal_food_id"] for record in records)
        model_counts = Counter(record["model_food_id"] for record in records)
        labels = [names[food_id] for food_id in food_ids]
        positions = list(range(len(food_ids)))
        width = 0.38
        fig, axis = plt.subplots(figsize=(10, 5.5))
        axis.bar([p - width / 2 for p in positions], [oracle_counts[food_id] for food_id in food_ids], width, label="Oracle", color="#2563eb")
        axis.bar([p + width / 2 for p in positions], [model_counts[food_id] for food_id in food_ids], width, label="Model", color="#f97316")
        axis.set_title(f"{scenario}: oracle vs model recommendations (test set)")
        axis.set_ylabel("Recommendation count")
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(directory / "recommendation_comparison.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
