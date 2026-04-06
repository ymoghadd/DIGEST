import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gbdt.knowledge_graph import MechanisticKnowledgeGraph
from gbdt.model import JointSymptomRiskModel, PatientParameters
from gbdt.recommender import GBDTRecommender
from gbdt.schemas import ContextFeatures, FoodItem, SymptomState


class RecommenderTest(unittest.TestCase):
    def test_recommender_prefers_lower_joint_risk_food(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={
                "lactose": {"fodmap": 1.0},
                "epa": {"omega3": 1.0},
            },
            family_to_pathway={
                "fodmap": {"osmotic_load": 1.0},
                "omega3": {"anti_inflammatory": 1.0},
            },
        )
        params = PatientParameters(
            gi_symptoms=["bloating"],
            mh_symptoms=["anxiety"],
            beta_gi={"bloating": {"fodmap": 1.5, "omega3": -0.2}},
            beta_mh={"anxiety": {"fodmap": 0.6, "omega3": -1.0}},
            gamma={"bloating": {"bloating": 0.8}},
            lambda_mh={"anxiety": {"anxiety": 0.5}},
            rho={"anxiety": {"bloating": 0.4}},
            psi={"bloating": {"anxiety": 0.3}},
            delta_gi={"bloating": {"stress": 0.2}},
            delta_mh={"anxiety": {"stress": 0.7}},
            intercept_gi={"bloating": -1.0},
            intercept_mh={"anxiety": -1.2},
        )
        model = JointSymptomRiskModel(knowledge_graph=kg, parameters=params)
        recommender = GBDTRecommender(model=model, alpha=0.5)

        foods = [
            FoodItem(food_id="f1", name="milkshake", compounds={"lactose": 2.0}),
            FoodItem(food_id="f2", name="salmon", compounds={"epa": 2.0}),
        ]
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 0.5})

        recommendation = recommender.recommend(foods, previous, context)

        self.assertEqual(recommendation.chosen_food.name, "salmon")
        self.assertLess(
            recommendation.ranked_candidates[0].objective,
            recommendation.ranked_candidates[1].objective,
        )
        self.assertIn("Dominant mapped families", recommendation.explanation)
        self.assertTrue(recommendation.substitutions)

    def test_recommender_builds_llm_prompt(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={
                "lactose": {"fodmap": 1.0},
                "epa": {"omega3": 1.0},
            },
            family_to_pathway={
                "fodmap": {"osmotic_load": 1.0},
                "omega3": {"anti_inflammatory": 1.0},
            },
        )
        params = PatientParameters(
            gi_symptoms=["bloating"],
            mh_symptoms=["anxiety"],
            beta_gi={"bloating": {"fodmap": 1.5, "omega3": -0.2}},
            beta_mh={"anxiety": {"fodmap": 0.6, "omega3": -1.0}},
            gamma={"bloating": {"bloating": 0.8}},
            lambda_mh={"anxiety": {"anxiety": 0.5}},
            rho={"anxiety": {"bloating": 0.4}},
            psi={"bloating": {"anxiety": 0.3}},
            delta_gi={"bloating": {"stress": 0.2}},
            delta_mh={"anxiety": {"stress": 0.7}},
            intercept_gi={"bloating": -1.0},
            intercept_mh={"anxiety": -1.2},
        )
        recommender = GBDTRecommender(
            model=JointSymptomRiskModel(knowledge_graph=kg, parameters=params),
            alpha=0.5,
        )
        foods = [
            FoodItem(food_id="f1", name="milkshake", compounds={"lactose": 2.0}),
            FoodItem(food_id="f2", name="salmon", compounds={"epa": 2.0}),
        ]
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 0.5})

        recommendation = recommender.recommend(foods, previous, context)
        prompt = recommender.build_llm_prompt(recommendation, previous, context)

        self.assertIn("Recommended food:", prompt)
        self.assertIn("Substitutions:", prompt)


if __name__ == "__main__":
    unittest.main()
