import sys
import tempfile
import unittest
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gbdt.knowledge_graph import MechanisticKnowledgeGraph
from gbdt.model import JointSymptomRiskModel, PatientParameters, _history_feature_values, _prepare_population_transitions
from gbdt.recommender import GBDTRecommender
from gbdt.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState


class ModelExtensionTest(unittest.TestCase):
    def test_history_feature_values_include_rolling_windows(self) -> None:
        history = [
            PatientObservation(
                time_index=1,
                food=FoodItem("f1", "meal1", {}),
                symptoms=SymptomState(gi={"bloating": 0.1}, mh={"anxiety": 0.2}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=2,
                food=FoodItem("f2", "meal2", {}),
                symptoms=SymptomState(gi={"bloating": 0.4}, mh={"anxiety": 0.5}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=3,
                food=FoodItem("f3", "meal3", {}),
                symptoms=SymptomState(gi={"bloating": 0.7}, mh={"anxiety": 0.8}),
                context=ContextFeatures(),
            ),
        ]

        features = _history_feature_values(history)

        self.assertIn("hist_gi_mean_3", features)
        self.assertIn("hist_mh_mean_7", features)
        self.assertIn("hist_joint_window_delta_1_3", features)
        self.assertGreater(features["hist_gi_mean_1"], features["hist_gi_mean_3"])

    def _build_model(self) -> JointSymptomRiskModel:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={
                "lactose": {"fodmap": 1.0},
                "epa": {"omega3": 1.0},
                "tryptophan": {"tryptophan_related": 1.0},
            },
            family_to_pathway={
                "fodmap": {"osmotic_load": 1.0},
                "omega3": {"anti_inflammatory": 1.0},
                "tryptophan_related": {"serotonin_synthesis": 1.0},
            },
        )
        params = PatientParameters(
            gi_symptoms=["bloating"],
            mh_symptoms=["anxiety"],
            beta_gi={"bloating": {"fodmap": 1.2, "omega3": -0.2}},
            beta_mh={"anxiety": {"fodmap": 0.7, "omega3": -0.6, "tryptophan_related": -0.5}},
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

    def _build_training_trajectories(self) -> list[PatientTrajectory]:
        return [
            PatientTrajectory(
                patient_id="u1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("f1", "milk", {"lactose": 2.0}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(values={"stress": 1.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("f2", "milk", {"lactose": 2.0}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(values={"stress": 1.0}),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="u2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("f3", "salmon", {"epa": 2.0, "tryptophan": 1.0}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.0}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("f4", "salmon", {"epa": 2.0, "tryptophan": 1.0}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.0}),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="u3",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("f5", "mixed", {"lactose": 1.5, "epa": 0.2}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.8}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("f6", "mixed", {"lactose": 1.5, "epa": 0.2}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(values={"stress": 0.8}),
                    ),
                ],
            ),
        ]

    def test_counterfactual_family_ablation_changes_risk(self) -> None:
        model = self._build_model()
        food = FoodItem("meal", "milk and fish", {"lactose": 2.0, "epa": 1.0})
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 1.0})

        base = model.predict_next_risk(food, previous, context)
        ablated = model.predict_next_risk(food, previous, context, remove_families={"fodmap"})

        self.assertGreater(base.aggregate()[0], ablated.aggregate()[0])

    def test_adapt_to_patient_updates_intercepts(self) -> None:
        model = self._build_model()
        trajectory = PatientTrajectory(
            patient_id="u1",
            observations=[
                PatientObservation(
                    time_index=1,
                    food=FoodItem("f1", "meal1", {"lactose": 1.0}),
                    symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                    context=ContextFeatures(values={"stress": 1.0}),
                ),
                PatientObservation(
                    time_index=2,
                    food=FoodItem("f2", "meal2", {"epa": 1.0}),
                    symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                    context=ContextFeatures(values={"stress": 0.5}),
                ),
            ],
        )

        adapted = model.adapt_to_patient(trajectory)

        self.assertNotEqual(
            adapted.parameters.intercept_gi["bloating"],
            model.parameters.intercept_gi["bloating"],
        )

    def test_recommender_builds_llm_payload_and_memory(self) -> None:
        model = self._build_model()
        recommender = GBDTRecommender(model=model)
        food = FoodItem("meal", "milk and fish", {"lactose": 2.0, "epa": 1.0, "tryptophan": 0.5})
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0})

        score = recommender.score_candidate(food, previous, ContextFeatures(values={"stress": 1.0}))
        recommender.update_memory(score, previous, ContextFeatures(values={"stress": 1.0}))
        payload = recommender.build_llm_payload(score, previous, ContextFeatures(values={"stress": 1.0}))

        self.assertIn("family_contributions", payload)
        self.assertIn("recent_gi_history", payload)
        self.assertTrue(
            recommender.high_risk_families_gi
            or recommender.high_risk_families_mh
            or recommender.high_risk_families_cross_domain
        )

    def test_population_fit_reduces_training_loss(self) -> None:
        model = self._build_model()
        trajectories = self._build_training_trajectories()

        before = model.training_loss(trajectories)
        trained = model.fit(
            trajectories,
            epochs=80,
            learning_rate=0.05,
            prior_strength=0.01,
            l1_cross_domain=0.001,
        )
        after = trained.training_loss(trajectories)

        self.assertLess(after, before)

    def test_population_fit_updates_cross_domain_weights(self) -> None:
        model = self._build_model()
        trajectories = self._build_training_trajectories()

        trained = model.fit(
            trajectories,
            epochs=80,
            learning_rate=0.05,
            prior_strength=0.01,
            l1_cross_domain=0.001,
        )

        self.assertNotEqual(
            trained.parameters.rho["anxiety"]["bloating"],
            model.parameters.rho["anxiety"]["bloating"],
        )
        self.assertNotEqual(
            trained.parameters.psi["bloating"]["anxiety"],
            model.parameters.psi["bloating"]["anxiety"],
        )

    def test_population_initialization_uses_transition_targets_not_synthetic_baselines(self) -> None:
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
        trajectories = [
            PatientTrajectory(
                patient_id="p1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("b1", "baseline1", {"lactose": 0.1}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("t1", "target1", {"lactose": 2.0}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="p2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("b2", "baseline2", {"epa": 0.1}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("t2", "target2", {"epa": 2.0}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        params = PatientParameters.from_population(trajectories, kg)

        self.assertTrue(isclose(params.intercept_gi["bloating"], 0.0, abs_tol=1e-6))
        self.assertTrue(isclose(params.intercept_mh["anxiety"], 0.0, abs_tol=1e-6))
        self.assertEqual(params.gi_class_weight["bloating"], 1.0)
        self.assertEqual(params.mh_class_weight["anxiety"], 1.0)

    def test_temporal_history_can_change_prediction(self) -> None:
        model = self._build_model().fit(
            self._build_training_trajectories(),
            epochs=40,
            learning_rate=0.01,
            prior_strength=0.01,
            l1_cross_domain=0.001,
        )
        food = FoodItem("meal", "mixed", {"lactose": 1.2, "epa": 0.4})
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})
        context = ContextFeatures(values={"stress": 0.8})
        history = [
            PatientObservation(
                time_index=1,
                food=FoodItem("h1", "meal1", {"lactose": 1.0}),
                symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                context=ContextFeatures(values={"stress": 1.0}),
            ),
            PatientObservation(
                time_index=2,
                food=FoodItem("h2", "meal2", {"epa": 1.0}),
                symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                context=ContextFeatures(values={"stress": 0.2}),
            ),
        ]

        baseline = model.predict_next_risk(food, previous, context)
        temporal = model.predict_next_risk(food, previous, context, history=history)

        self.assertNotEqual(baseline.aggregate(), temporal.aggregate())

    def test_population_transitions_use_target_context_with_previous_deltas(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id="u1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("f1", "meal1", {"lactose": 1.0}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(values={"stress": 0.2}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("f2", "meal2", {"lactose": 2.0}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(values={"stress": 0.9}),
                    ),
                ],
            )
        ]

        transitions = _prepare_population_transitions(trajectories)

        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0][3]["stress"], 0.9)
        self.assertEqual(transitions[0][3]["prev_ctx::stress"], 0.2)
        self.assertEqual(transitions[0][3]["delta_ctx::stress"], 0.7)

    def test_model_save_and_load_round_trip(self) -> None:
        model = self._build_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.json"
            saved_path = model.save(path)
            loaded = JointSymptomRiskModel.load(saved_path)

        self.assertEqual(loaded.parameters.gi_symptoms, model.parameters.gi_symptoms)
        self.assertEqual(loaded.parameters.mh_symptoms, model.parameters.mh_symptoms)
        self.assertEqual(
            loaded.knowledge_graph.family_to_pathway,
            model.knowledge_graph.family_to_pathway,
        )


if __name__ == "__main__":
    unittest.main()
