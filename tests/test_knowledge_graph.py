import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.knowledge_graph import MechanisticKnowledgeGraph, infer_family_weights
from digest.schemas import FoodItem


class KnowledgeGraphTest(unittest.TestCase):
    def test_family_and_pathway_aggregation(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={
                "lactose": {"fodmap": 1.0},
                "epa": {"omega3": 1.0},
            },
            family_to_pathway={
                "fodmap": {"osmotic_load": 0.8},
                "omega3": {"anti_inflammatory": 1.2},
            },
        )
        food = FoodItem(
            food_id="meal-1",
            name="salmon yogurt bowl",
            compounds={"lactose": 2.0, "epa": 1.5},
        )

        self.assertEqual(kg.family_exposures(food), {"fodmap": 2.0, "omega3": 1.5})
        self.assertEqual(
            kg.pathway_activations(food),
            {"osmotic_load": 1.6, "anti_inflammatory": 1.7999999999999998},
        )

    def test_enrich_from_foodatlas_entities_adds_compound_family_mappings(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={"custom-pectin": {}},
            compound_aliases={"custom-pectin": ("pectin",)},
            family_to_pathway={"omega3": {"anti_inflammatory": 1.0}},
        )

        kg.enrich_from_foodatlas_entities("~/data/foodatlas")

        self.assertTrue(kg.compound_to_family["custom-pectin"])

    def test_infer_family_weights_keeps_precise_positive_matches(self) -> None:
        weights = infer_family_weights(aliases=("EPA", "eicosapentaenoic acid"))

        self.assertEqual(weights.get("omega3"), 1.0)

    def test_infer_family_weights_avoids_suffix_and_description_false_positives(self) -> None:
        acetate_weights = infer_family_weights(
            aliases=("Hydroxytyrosol acetate",),
            taxonomy=("tyrosols and derivatives",),
        )
        serotonin_description_weights = infer_family_weights(
            aliases=("Harmalol",),
            taxonomy=("harmala alkaloids",),
        )

        self.assertNotIn("scfa", acetate_weights)
        self.assertNotIn("tryptophan_related", serotonin_description_weights)


if __name__ == "__main__":
    unittest.main()
