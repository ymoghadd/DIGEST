import unittest
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.knowledge_graph import MechanisticKnowledgeGraph
from digest.model import JointSymptomRiskModel, ModelComponentConfig, PatientParameters
from digest.recommender import DigestRecommender
from digest.schemas import CandidateFoodScore, ContextFeatures, FoodItem, PatientObservation, RiskVector, SymptomState


class StubLLMClient:
    def __init__(self, chosen_food_id: str | None, rationale: str = "picked by llm") -> None:
        self.chosen_food_id = chosen_food_id
        self.rationale = rationale

    def available(self) -> bool:
        return True

    def choose_food(self, user_prompt: str, candidate_ids: list[str]) -> tuple[str | None, str]:
        return self.chosen_food_id, self.rationale


class RecommenderTest(unittest.TestCase):
    @staticmethod
    def _family_model(kg: MechanisticKnowledgeGraph, params: PatientParameters) -> JointSymptomRiskModel:
        return JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=params,
            component_config=ModelComponentConfig(use_family_features=True),
        )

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
        model = self._family_model(kg, params)
        recommender = DigestRecommender(model=model, alpha=0.5)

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
        recommender = DigestRecommender(
            model=self._family_model(kg, params),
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

    def test_recommender_can_delegate_final_selection_to_llm(self) -> None:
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
        recommender = DigestRecommender(
            model=self._family_model(kg, params),
            alpha=0.5,
        )
        foods = [
            FoodItem(food_id="f1", name="milkshake", compounds={"lactose": 2.0}),
            FoodItem(food_id="f2", name="salmon", compounds={"epa": 2.0}),
        ]
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 0.5})

        recommendation = recommender.recommend(
            foods,
            previous,
            context,
            llm_client=StubLLMClient("f1"),
        )

        self.assertEqual(recommendation.chosen_food.food_id, "f1")
        self.assertEqual(recommendation.selection_source, "llm")
        self.assertEqual(recommendation.llm_rationale, "picked by llm")

    def test_recommender_falls_back_to_model_when_llm_choice_invalid(self) -> None:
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
        recommender = DigestRecommender(
            model=self._family_model(kg, params),
            alpha=0.5,
        )
        foods = [
            FoodItem(food_id="f1", name="milkshake", compounds={"lactose": 2.0}),
            FoodItem(food_id="f2", name="salmon", compounds={"epa": 2.0}),
        ]
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 0.5})

        recommendation = recommender.recommend(
            foods,
            previous,
            context,
            llm_client=StubLLMClient("not-a-candidate", "bad choice"),
        )

        self.assertEqual(recommendation.chosen_food.food_id, "f2")
        self.assertEqual(recommendation.selection_source, "model")
        self.assertEqual(recommendation.llm_rationale, "bad choice")

    def test_temporal_proxy_backstop_does_not_override_clear_model_separation(self) -> None:
        recommender = DigestRecommender(model=JointSymptomRiskModel(knowledge_graph=MechanisticKnowledgeGraph({}, {}), parameters=PatientParameters(gi_symptoms=[], mh_symptoms=[])))
        context = ContextFeatures(values={"cohort_ai4fooddb_temporal": 1.0})
        scores = [
            CandidateFoodScore(
                food=FoodItem("f1", "food1", {}),
                risk=RiskVector(gi={"g": 0.2}, mh={"m": 0.2}),
                objective=0.2,
                family_exposures={},
                pathway_activations={},
            ),
            CandidateFoodScore(
                food=FoodItem("f2", "food2", {}),
                risk=RiskVector(gi={"g": 0.8}, mh={"m": 0.8}),
                objective=0.8,
                family_exposures={},
                pathway_activations={},
            ),
        ]

        with patch.object(
            DigestRecommender,
            "_temporal_proxy_objective",
            side_effect=lambda food, previous, ctx: {"f1": 0.9, "f2": 0.1}[food.food_id],
        ):
            adjusted = recommender._apply_temporal_proxy_backstop(scores, SymptomState(), context)

        self.assertEqual([score.food.food_id for score in adjusted], ["f1", "f2"])
        self.assertEqual(adjusted[0].objective, 0.2)
        self.assertEqual(adjusted[1].objective, 0.8)

    def test_temporal_proxy_backstop_only_softly_adjusts_collapsed_scores(self) -> None:
        recommender = DigestRecommender(
            model=JointSymptomRiskModel(knowledge_graph=MechanisticKnowledgeGraph({}, {}), parameters=PatientParameters(gi_symptoms=[], mh_symptoms=[])),
            temporal_proxy_min_range=0.03,
            temporal_proxy_max_weight=0.35,
        )
        context = ContextFeatures(values={"cohort_ai4fooddb_temporal": 1.0})
        scores = [
            CandidateFoodScore(
                food=FoodItem("f1", "food1", {}),
                risk=RiskVector(gi={"g": 0.40}, mh={"m": 0.40}),
                objective=0.400,
                family_exposures={},
                pathway_activations={},
            ),
            CandidateFoodScore(
                food=FoodItem("f2", "food2", {}),
                risk=RiskVector(gi={"g": 0.405}, mh={"m": 0.405}),
                objective=0.405,
                family_exposures={},
                pathway_activations={},
            ),
        ]

        with patch.object(
            DigestRecommender,
            "_temporal_proxy_objective",
            side_effect=lambda food, previous, ctx: {"f1": 0.9, "f2": 0.1}[food.food_id],
        ):
            adjusted = sorted(
                recommender._apply_temporal_proxy_backstop(scores, SymptomState(), context),
                key=lambda score: score.objective,
            )

        self.assertEqual(adjusted[0].food.food_id, "f2")
        self.assertGreater(adjusted[1].objective - adjusted[0].objective, 0.0)

    def test_anchor_delta_objective_penalizes_retaining_anchor_risky_families(self) -> None:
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
        recommender = DigestRecommender(
            model=self._family_model(kg, params),
            alpha=0.5,
            anchor_family_retention_weight=0.5,
        )
        foods = [
            FoodItem(food_id="f_same", name="milkshake", compounds={"lactose": 2.0}),
            FoodItem(food_id="f_alt", name="salmon", compounds={"epa": 2.0}),
        ]
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.5})
        context = ContextFeatures(values={"stress": 0.7})
        history = [
            PatientObservation(
                time_index=1,
                food=FoodItem("anchor", "milk", {"lactose": 2.0}),
                symptoms=previous,
                context=context,
            )
        ]

        recommendation = recommender.recommend(foods, previous, context, history=history)

        self.assertEqual(recommendation.chosen_food.food_id, "f_alt")


if __name__ == "__main__":
    unittest.main()
