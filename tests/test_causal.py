import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gbdt.causal import (
    CausalEdge,
    SymbolicSCM,
    estimate_family_counterfactuals,
    estimate_interventional_risk,
    r_sensitivity_analysis,
)
from gbdt.knowledge_graph import MechanisticKnowledgeGraph
from gbdt.model import JointSymptomRiskModel, PatientParameters
from gbdt.schemas import ContextFeatures, FoodItem, SymptomState


class CausalUtilitiesTest(unittest.TestCase):
    def _build_model(self) -> JointSymptomRiskModel:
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
            beta_gi={"bloating": {"fodmap": 1.2, "omega3": -0.2}},
            beta_mh={"anxiety": {"fodmap": 0.7, "omega3": -0.5}},
            gamma={"bloating": {"bloating": 0.5}},
            lambda_mh={"anxiety": {"anxiety": 0.5}},
            rho={"anxiety": {"bloating": 0.4}},
            psi={"bloating": {"anxiety": 0.2}},
            delta_gi={"bloating": {"stress": 0.3}},
            delta_mh={"anxiety": {"stress": 0.5}},
            intercept_gi={"bloating": -0.8},
            intercept_mh={"anxiety": -0.7},
        )
        return JointSymptomRiskModel(knowledge_graph=kg, parameters=params)

    def test_interventional_estimate_and_counterfactuals(self) -> None:
        model = self._build_model()
        estimate = estimate_interventional_risk(
            model,
            FoodItem("meal", "milk", {"lactose": 2.0}),
            SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
            ContextFeatures(values={"stress": 1.0}),
        )
        contributions = estimate_family_counterfactuals(
            model,
            FoodItem("meal", "milk", {"lactose": 2.0}),
            SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
            ContextFeatures(values={"stress": 1.0}),
        )

        self.assertEqual(estimate.food_id, "meal")
        self.assertGreaterEqual(estimate.gi_total, 0.0)
        self.assertTrue(estimate.identified)
        self.assertIn("g-formula", estimate.estimand)
        self.assertIn("stress", estimate.adjustment_set)
        self.assertIn("fodmap", contributions)

    def test_rosenbaum_sensitivity_analysis_returns_gamma_grid(self) -> None:
        results = r_sensitivity_analysis([0.4, 0.2, -0.1, 0.3], gamma_values=[1.0, 2.0])

        self.assertEqual([item.gamma for item in results], [1.0, 2.0])
        self.assertGreaterEqual(results[0].upper_tail_p_value, 0.0)
        self.assertLessEqual(results[1].upper_tail_p_value, 1.0)

    def test_symbolic_backdoor_identification_finds_observed_adjustment(self) -> None:
        scm = SymbolicSCM(
            observed_nodes={"X_t", "F_t", "Y_t"},
            edges=[
                CausalEdge("X_t", "F_t"),
                CausalEdge("X_t", "Y_t"),
                CausalEdge("F_t", "Y_t"),
            ],
        )

        identified = scm.identify_backdoor("F_t", "Y_t")

        self.assertTrue(identified.identified)
        self.assertEqual(identified.adjustment_set, ("X_t",))
        self.assertIn("P(Y_t | F_t, X_t)", identified.estimand)

    def test_symbolic_backdoor_identification_detects_unobserved_confounding(self) -> None:
        scm = SymbolicSCM(
            observed_nodes={"F_t", "Y_t"},
            latent_nodes={"U_t"},
            edges=[
                CausalEdge("U_t", "F_t"),
                CausalEdge("U_t", "Y_t"),
                CausalEdge("F_t", "Y_t"),
            ],
        )

        identified = scm.identify_backdoor("F_t", "Y_t")

        self.assertFalse(identified.identified)

    def test_symbolic_scm_can_be_extracted_from_joint_model(self) -> None:
        scm = SymbolicSCM.from_joint_model(self._build_model())

        self.assertIn("F_t", scm.observed_nodes)
        self.assertIn("GI::bloating_t", scm.observed_nodes)
        self.assertIn("MH::anxiety_t", scm.observed_nodes)
        self.assertTrue(any(edge.parent == "GI::bloating_t-1" and edge.child == "MH::anxiety_t" for edge in scm.edges))


if __name__ == "__main__":
    unittest.main()
