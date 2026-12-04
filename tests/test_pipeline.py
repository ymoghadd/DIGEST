import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.data_sources import (
    DEFAULT_FOODB_ROOT,
    DEFAULT_FOODATLAS_ROOT,
    DEFAULT_NHANES_ROOT,
    load_foodatlas_food_to_chemicals,
    load_foodatlas_tables,
    load_foodb_food_items,
    load_nhanes_population_dataset,
)
from digest.evaluation import build_population_model, evaluate_model, train_test_split_by_patient
from digest.knowledge_graph import MechanisticKnowledgeGraph


class PipelineTest(unittest.TestCase):
    def test_foodatlas_loader_reads_tables(self) -> None:
        tables = load_foodatlas_tables(DEFAULT_FOODATLAS_ROOT)
        self.assertIn("entities", tables)
        self.assertIn("triplets", tables)
        self.assertTrue(tables["entities"])

        food_to_chemicals = load_foodatlas_food_to_chemicals(DEFAULT_FOODATLAS_ROOT)
        self.assertTrue(food_to_chemicals)

    def test_foodb_loader_returns_food_items(self) -> None:
        foods = load_foodb_food_items(DEFAULT_FOODB_ROOT, limit_foods=5)
        self.assertEqual(len(foods), 5)
        self.assertTrue(all(food.compounds for food in foods))

    def test_nhanes_loader_returns_patient_trajectories(self) -> None:
        trajectories = load_nhanes_population_dataset(DEFAULT_NHANES_ROOT, max_patients=3)
        self.assertEqual(len(trajectories), 3)
        self.assertTrue(all(len(trajectory.observations) == 2 for trajectory in trajectories))
        self.assertTrue(
            all(
                all(value == 0.0 for value in trajectory.observations[0].symptoms.gi.values())
                and all(value == 0.0 for value in trajectory.observations[0].symptoms.mh.values())
                for trajectory in trajectories
            )
        )
        self.assertTrue(
            any(
                any(value > 0.0 for value in trajectory.observations[1].symptoms.gi.values())
                or any(value > 0.0 for value in trajectory.observations[1].symptoms.mh.values())
                for trajectory in trajectories
            )
        )
        self.assertTrue(any(trajectory.observations[0].food.metadata.get("source") == "NHANES-DRIFF" for trajectory in trajectories))
        self.assertTrue(any(any(not key.startswith("kcal") for key in trajectory.observations[0].food.compounds) for trajectory in trajectories))
        self.assertTrue(
            any(
                any(key in {"kcal", "fiber", "carbohydrate", "protein"} for key in trajectory.observations[0].food.compounds)
                for trajectory in trajectories
                if trajectory.observations[0].food.metadata.get("source") == "NHANES-DRIFF"
            )
        )
        self.assertTrue(
            all(
                all(not (key.startswith("e") and key[1:].isdigit()) for key in trajectory.observations[0].food.compounds)
                for trajectory in trajectories
                if trajectory.observations[0].food.metadata.get("source") == "NHANES-DRIFF"
            )
        )
        expected_context_keys = {
            "chronic_condition_count",
            "diabetes_flag",
            "alcohol_use_flag",
            "current_smoker_flag",
            "medication_count",
        }
        self.assertTrue(
            all(
                expected_context_keys.issubset(trajectory.observations[0].context.values)
                for trajectory in trajectories
            )
        )

    def test_population_model_and_evaluation_run(self) -> None:
        trajectories = load_nhanes_population_dataset(DEFAULT_NHANES_ROOT, max_patients=12)
        kg = MechanisticKnowledgeGraph.from_foodb_compounds(DEFAULT_FOODB_ROOT, compound_limit=2000, foodatlas_root="~/data/foodatlas")
        model = build_population_model(trajectories, kg)
        train, validation, test = train_test_split_by_patient(trajectories)

        self.assertTrue(train)
        self.assertIsNotNone(validation)
        self.assertIsNotNone(test)

        summary = evaluate_model(test or trajectories[-2:], model)
        self.assertGreaterEqual(summary.gi_auc, 0.0)
        self.assertLessEqual(summary.gi_auc, 1.0)
        self.assertGreaterEqual(summary.mh_auc, 0.0)
        self.assertLessEqual(summary.mh_auc, 1.0)


if __name__ == "__main__":
    unittest.main()
