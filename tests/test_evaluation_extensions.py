import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.baselines import PopulationLinearBaseline, make_proposal_baselines
from digest.evaluation import (
    _auc,
    _candidate_foods_for_context,
    _matched_action_id,
    _patient_level_scores,
    benchmark_significance,
    bootstrap_evaluate_model,
    build_population_model,
    compare_models,
    evaluate_model,
    evaluate_recommendation_outcomes,
    evaluate_recommendation_policy_offline,
    residual_coupling_diagnostic,
    paired_wilcoxon_signed_rank,
    run_ablation_suite,
    run_proxy_robustness_suite,
)
from digest.knowledge_graph import MechanisticKnowledgeGraph
from digest.model import JointSymptomRiskModel, ModelComponentConfig, PatientParameters
from digest.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, RiskVector, SymptomState


def _trajectories() -> list[PatientTrajectory]:
    return [
        PatientTrajectory(
            patient_id="u1",
            observations=[
                PatientObservation(
                    time_index=1,
                    food=FoodItem("f1", "milk", {"lactose": 2.0}),
                    symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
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
                    food=FoodItem("f3", "salmon", {"epa": 2.0}),
                    symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                    context=ContextFeatures(values={"stress": 0.0}),
                ),
                PatientObservation(
                    time_index=2,
                    food=FoodItem("f4", "salmon", {"epa": 2.0}),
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
                    food=FoodItem("f5", "mixed", {"lactose": 1.5, "epa": 0.5}),
                    symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                    context=ContextFeatures(values={"stress": 0.6}),
                ),
                PatientObservation(
                    time_index=2,
                    food=FoodItem("f6", "mixed", {"lactose": 1.0, "epa": 1.0}),
                    symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                    context=ContextFeatures(values={"stress": 0.3}),
                ),
            ],
        ),
    ]


def _three_step_trajectory() -> PatientTrajectory:
    return PatientTrajectory(
        patient_id="u_temporal",
        observations=[
            PatientObservation(
                time_index=1,
                food=FoodItem("p1", "prev1", {}),
                symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=2,
                food=FoodItem("p2", "mid", {}),
                symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=3,
                food=FoodItem("p3", "target", {}),
                symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0}),
                context=ContextFeatures(),
            ),
        ],
    )


def _knowledge_graph() -> MechanisticKnowledgeGraph:
    return MechanisticKnowledgeGraph(
        compound_to_family={
            "lactose": {"fodmap": 1.0},
            "epa": {"omega3": 1.0},
        },
        family_to_pathway={
            "fodmap": {"osmotic_load": 1.0},
            "omega3": {"anti_inflammatory": 1.0},
        },
    )


class EvaluationExtensionsTest(unittest.TestCase):
    def test_residual_coupling_diagnostic_is_residual_on_residual(self) -> None:
        trajectory = PatientTrajectory(
            patient_id="u",
            observations=[
                PatientObservation(i, FoodItem(f"f{i}", "meal", {}), SymptomState(
                    gi={"bloating": float(i % 2)},
                    mh={"anxiety": float((i + 1) % 2)},
                ), ContextFeatures())
                for i in range(1, 6)
            ],
        )
        model = JointSymptomRiskModel(
            knowledge_graph=MechanisticKnowledgeGraph(),
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": 0.0},
            ),
        )

        result = residual_coupling_diagnostic([trajectory], model)

        self.assertIn("r_mh[i,t+1]", result["equations"]["gi_to_mh"])
        self.assertEqual(result["gi_to_mh"]["transition_count"], 3)

    def test_candidate_foods_fall_back_to_raw_compound_similarity(self) -> None:
        kg = MechanisticKnowledgeGraph(compound_to_family={}, family_to_pathway={})
        anchor = FoodItem("a", "anchor", {"fiber": 2.0, "water": 1.0})
        close = FoodItem("b", "close", {"fiber": 2.1, "water": 1.0})
        far = FoodItem("c", "far", {"fat": 4.0})

        candidates = _candidate_foods_for_context(anchor, kg, [far, close], limit=2)

        self.assertEqual([food.food_id for food in candidates], ["b", "c"])

    def test_matched_action_id_falls_back_to_raw_compound_similarity(self) -> None:
        kg = MechanisticKnowledgeGraph(compound_to_family={}, family_to_pathway={})
        target = FoodItem("target", "target", {"fiber": 2.0, "water": 1.0})
        close = FoodItem("close", "close", {"fiber": 2.1, "water": 1.0})
        far = FoodItem("far", "far", {"fat": 4.0})

        matched = _matched_action_id(target, [far, close], kg)

        self.assertEqual(matched, "close")

    def test_burden_rmse_is_pooled_across_transitions(self) -> None:
        trajectory = PatientTrajectory(
            patient_id="u",
            observations=[
                PatientObservation(1, FoodItem("f1", "meal", {}), SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                PatientObservation(2, FoodItem("f2", "meal", {}), SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                PatientObservation(3, FoodItem("f3", "meal", {}), SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0})),
            ],
        )
        model = JointSymptomRiskModel(
            knowledge_graph=MechanisticKnowledgeGraph(),
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": -8.0},
                intercept_mh={"anxiety": -8.0},
                intercept_gi_burden=-8.0,
                intercept_mh_burden=-8.0,
            ),
        )

        summary = evaluate_model([trajectory], model, adapt_patients=False)

        self.assertNotAlmostEqual(summary.mh_short_horizon_burden_mae, summary.mh_short_horizon_burden_rmse)
        self.assertGreater(summary.mh_short_horizon_burden_rmse, summary.mh_short_horizon_burden_mae)

    def test_evaluate_model_splits_explicit_coupling_from_cross_domain_dependence(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={"trigger": {"family": 1.0}},
            family_to_pathway={"family": {"mh_pathway": 1.0}},
            pathway_to_domain={"mh_pathway": {"mh": 1.0}},
        )
        food = FoodItem("meal", "meal", {"trigger": 1.0})
        trajectories = [
            PatientTrajectory(
                patient_id="u1",
                observations=[
                    PatientObservation(1, food, SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})),
                    PatientObservation(2, food, SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0})),
                ],
            ),
            PatientTrajectory(
                patient_id="u2",
                observations=[
                    PatientObservation(1, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                    PatientObservation(2, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                ],
            ),
            PatientTrajectory(
                patient_id="u3",
                observations=[
                    PatientObservation(1, food, SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.0})),
                    PatientObservation(2, food, SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.5})),
                ],
            ),
        ]
        leaked_history_model = JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": -2.0},
                intercept_mh_burden=-2.0,
                delta_mh={"anxiety": {"hist_gi_last": 4.0}},
                delta_mh_burden={"hist_gi_last": 4.0},
                rho={"anxiety": {"gi_burden": 0.0}},
                rho_mh_burden={"gi_burden": 0.0},
            ),
            component_config=ModelComponentConfig(use_cross_domain_coupling=False, cross_domain_direction="none"),
        )

        leaked_summary = evaluate_model(trajectories, leaked_history_model, adapt_patients=False)

        self.assertEqual(leaked_summary.explicit_coupling_spearman, 0.0)
        self.assertEqual(leaked_summary.cross_domain_dependence_spearman, 0.0)

        burden_coupled_model = JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": -2.0},
                intercept_mh_burden=-2.0,
                rho={"anxiety": {"gi_burden": 4.0}},
                rho_mh_burden={"gi_burden": 4.0},
            ),
            component_config=ModelComponentConfig(use_cross_domain_coupling=True, cross_domain_direction="gi_to_mh"),
        )

        coupled_summary = evaluate_model(trajectories, burden_coupled_model, adapt_patients=False)

        self.assertGreater(coupled_summary.explicit_coupling_spearman, 0.0)
        self.assertEqual(coupled_summary.coupling_spearman, coupled_summary.explicit_coupling_spearman)
        self.assertGreater(coupled_summary.direct_gi_to_mh_coupling_spearman, 0.0)
        self.assertEqual(
            coupled_summary.combined_explicit_gi_to_mh_coupling_spearman,
            coupled_summary.explicit_coupling_spearman,
        )
        self.assertEqual(coupled_summary.mediated_gi_to_mh_coupling_spearman, 0.0)
        self.assertGreater(coupled_summary.cross_domain_dependence_spearman, 0.0)

        mediated_coupled_model = JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": -2.0},
                intercept_mh_burden=-2.0,
                omega_mh={"anxiety": {"gi_burden_x_pathway_support_mh": 4.0}},
                omega_mh_burden={"gi_burden_x_pathway_support_mh": 4.0},
            ),
            component_config=ModelComponentConfig(use_cross_domain_coupling=True, cross_domain_direction="gi_to_mh"),
        )

        mediated_summary = evaluate_model(trajectories, mediated_coupled_model, adapt_patients=False)

        self.assertGreater(mediated_summary.mediated_gi_to_mh_coupling_spearman, 0.0)
        self.assertEqual(mediated_summary.direct_gi_to_mh_coupling_spearman, 0.0)
        self.assertGreater(mediated_summary.combined_explicit_gi_to_mh_coupling_spearman, 0.0)

    def test_evaluate_model_lagged_direction_coupling_uses_future_window_target(self) -> None:
        kg = MechanisticKnowledgeGraph()
        food = FoodItem("meal", "meal", {})
        trajectories = [
            PatientTrajectory(
                patient_id="worsens",
                observations=[
                    PatientObservation(1, food, SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.2})),
                    PatientObservation(2, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                    PatientObservation(3, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0})),
                ],
            ),
            PatientTrajectory(
                patient_id="improves",
                observations=[
                    PatientObservation(1, food, SymptomState(gi={"bloating": 0.4}, mh={"anxiety": 0.8})),
                    PatientObservation(2, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.9})),
                    PatientObservation(3, food, SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})),
                ],
            ),
        ]
        model = JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": -2.0},
                intercept_mh_burden=-2.0,
                rho={"anxiety": {"gi_burden": 4.0}},
                rho_mh_burden={"gi_burden": 4.0},
            ),
            component_config=ModelComponentConfig(use_cross_domain_coupling=True, cross_domain_direction="gi_to_mh"),
        )

        one_step_summary = evaluate_model(trajectories, model, adapt_patients=False)
        lagged_summary = evaluate_model(
            trajectories,
            model,
            adapt_patients=False,
            coupling_target_mode="lagged_direction",
            coupling_horizon=2,
            coupling_deadzone=0.05,
        )

        self.assertNotEqual(lagged_summary.coupling_spearman, one_step_summary.explicit_coupling_spearman)
        self.assertEqual(lagged_summary.coupling_spearman, lagged_summary.lagged_direction_coupling_spearman)
        self.assertGreater(lagged_summary.lagged_direction_coupling_spearman, 0.0)
        self.assertAlmostEqual(lagged_summary.lagged_direction_coupling_auc, 1.0)
        self.assertEqual(lagged_summary.lagged_direction_coupling_usable_transition_count, 2)

    def test_evaluate_model_uses_all_transitions_in_longer_trajectories(self) -> None:
        class StubModel:
            def predict_next_risk(self, food, previous_symptoms, context):
                del previous_symptoms, context
                if food.food_id == "p2":
                    return RiskVector(gi={"bloating": 0.9}, mh={"anxiety": 0.1})
                return RiskVector(gi={"bloating": 0.1}, mh={"anxiety": 0.9})

        trajectory = _three_step_trajectory()
        summary = evaluate_model([trajectory], StubModel(), adapt_patients=False)
        patient_scores = _patient_level_scores(trajectory, StubModel(), adapt_patients=False)

        self.assertAlmostEqual(summary.gi_auc, 1.0)
        self.assertAlmostEqual(summary.mh_auc, 1.0)
        self.assertIsNotNone(patient_scores)
        self.assertAlmostEqual(patient_scores["gi_auc"], 0.5)
        self.assertAlmostEqual(patient_scores["mh_auc"], 0.5)

    def test_evaluate_model_uses_macro_auc_across_symptoms(self) -> None:
        class StubModel:
            def predict_next_risk(self, food, previous_symptoms, context):
                del previous_symptoms, context
                if food.food_id == "u1-target":
                    return RiskVector(gi={"s1": 0.9, "s2": 0.8}, mh={"m1": 0.9, "m2": 0.8})
                return RiskVector(gi={"s1": 0.6, "s2": 0.7}, mh={"m1": 0.6, "m2": 0.7})

        trajectories = [
            PatientTrajectory(
                patient_id="u1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("u1-prev", "prev", {}),
                        symptoms=SymptomState(gi={"s1": 0.0, "s2": 0.0}, mh={"m1": 0.0, "m2": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("u1-target", "target", {}),
                        symptoms=SymptomState(gi={"s1": 1.0, "s2": 0.0}, mh={"m1": 1.0, "m2": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="u2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("u2-prev", "prev", {}),
                        symptoms=SymptomState(gi={"s1": 0.0, "s2": 0.0}, mh={"m1": 0.0, "m2": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("u2-target", "target", {}),
                        symptoms=SymptomState(gi={"s1": 0.0, "s2": 1.0}, mh={"m1": 0.0, "m2": 1.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        summary = evaluate_model(trajectories, StubModel(), adapt_patients=False)
        patient_gi_auc = sum(
            _patient_level_scores(trajectory, StubModel(), adapt_patients=False)["gi_auc"] for trajectory in trajectories
        ) / len(trajectories)
        pooled_auc = _auc([0.9, 0.8, 0.6, 0.7], [1.0, 0.0, 0.0, 1.0])

        self.assertEqual(patient_gi_auc, 1.0)
        self.assertEqual(pooled_auc, 0.75)
        self.assertEqual(summary.gi_auc, pooled_auc)
        self.assertEqual(summary.mh_auc, pooled_auc)

    def test_evaluate_model_reports_nonzero_coupling_for_transition_level_mh_to_gi_effect(self) -> None:
        class CoupledStubModel:
            def predict_next_risk(self, food, previous_symptoms, context):
                del food, context
                coupling = previous_symptoms.mh.get("anxiety", 0.0)
                return RiskVector(
                    gi={"bloating": coupling},
                    mh={"anxiety": 0.0},
                    mh_burden=0.0,
                )

        trajectories = [
            PatientTrajectory(
                patient_id="c1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("c1-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("c1-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="c2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("c2-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.5}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("c2-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="c3",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("c3-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("c3-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        summary = evaluate_model(trajectories, CoupledStubModel(), adapt_patients=False)

        self.assertGreater(summary.reverse_coupling_slope, 0.0)
        self.assertGreater(summary.reverse_coupling_spearman, 0.0)
        self.assertEqual(summary.reverse_coupling_transition_count, 3)
        self.assertEqual(summary.reverse_coupling_usable_transition_count, 2)

    def test_evaluate_model_coupling_ignores_zero_previous_mh_transitions(self) -> None:
        class CoupledStubModel:
            def predict_next_risk(self, food, previous_symptoms, context):
                del food, context
                coupling = previous_symptoms.mh.get("anxiety", 0.0)
                return RiskVector(
                    gi={"bloating": coupling},
                    mh={"anxiety": 0.0},
                    mh_burden=0.0,
                )

        trajectories = [
            PatientTrajectory(
                patient_id="z1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("z1-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("z1-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="z2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("z2-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("z2-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="z3",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("z3-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.5}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("z3-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        summary = evaluate_model(trajectories, CoupledStubModel(), adapt_patients=False)

        self.assertGreater(summary.reverse_coupling_slope, 0.0)
        self.assertGreater(summary.reverse_coupling_spearman, 0.0)
        self.assertEqual(summary.reverse_coupling_transition_count, 3)
        self.assertEqual(summary.reverse_coupling_usable_transition_count, 2)

    def test_evaluate_model_ablation_scrubs_mh_signal_from_history(self) -> None:
        class HistoryCoupledStubModel:
            def predict_next_risk(self, food, previous_symptoms, context, history=None):
                del food, previous_symptoms, context
                coupling = history[-1].symptoms.mh.get("anxiety", 0.0) if history else 0.0
                return RiskVector(
                    gi={"bloating": coupling},
                    mh={"anxiety": 0.0},
                    mh_burden=0.0,
                )

        trajectories = [
            PatientTrajectory(
                patient_id="h1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("h1-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("h1-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="h2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("h2-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.5}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("h2-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="h3",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("h3-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("h3-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        summary = evaluate_model(trajectories, HistoryCoupledStubModel(), adapt_patients=False)

        self.assertGreater(summary.reverse_coupling_slope, 0.0)
        self.assertGreater(summary.reverse_coupling_spearman, 0.0)
        self.assertEqual(summary.reverse_coupling_transition_count, 3)
        self.assertEqual(summary.reverse_coupling_usable_transition_count, 2)

    def test_evaluate_model_coupling_slope_preserves_negative_signed_association(self) -> None:
        class CoupledStubModel:
            def predict_next_risk(self, food, previous_symptoms, context):
                del food, context
                coupling = previous_symptoms.mh.get("anxiety", 0.0)
                return RiskVector(
                    gi={"bloating": coupling},
                    mh={"anxiety": 0.0},
                    mh_burden=0.0,
                )

        trajectories = [
            PatientTrajectory(
                patient_id="w1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("w1-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("w1-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="w2",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("w2-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.8}, mh={"anxiety": 0.8}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("w2-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="w3",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("w3-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.2}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("w3-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.2}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
            PatientTrajectory(
                patient_id="w4",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem("w4-prev", "prev", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem("w4-target", "target", {}),
                        symptoms=SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                ],
            ),
        ]

        summary = evaluate_model(trajectories, CoupledStubModel(), adapt_patients=False)

        self.assertLess(summary.reverse_coupling_slope, 0.0)
        self.assertEqual(summary.reverse_coupling_transition_count, 4)
        self.assertEqual(summary.reverse_coupling_usable_transition_count, 3)

    def test_auc_binarizes_soft_labels_for_ranking(self) -> None:
        predictions = [0.9, 0.8, 0.2, 0.1]
        labels = [0.6, 0.4, 0.2, 0.1]

        self.assertAlmostEqual(_auc(predictions, labels), 1.0)

    def test_bootstrap_returns_confidence_intervals(self) -> None:
        trajectories = _trajectories()
        model = build_population_model(trajectories, _knowledge_graph(), epochs=40)

        intervals = bootstrap_evaluate_model(trajectories, model, resamples=40, seed=1)

        self.assertIn("gi_auc", intervals)
        self.assertLessEqual(intervals["gi_auc"].lower, intervals["gi_auc"].upper)

    def test_run_ablation_suite_returns_expected_variants(self) -> None:
        trajectories = _trajectories()
        model = build_population_model(trajectories, _knowledge_graph(), epochs=40)

        summaries = run_ablation_suite(trajectories, model)

        self.assertIn("proposed", summaries)
        self.assertIn("no_gba_coupling", summaries)
        self.assertIn("no_pathway_features", summaries)
        self.assertIn("no_symptom_history", summaries)
        self.assertIn("no_context_variables", summaries)
        self.assertIn("no_cohort_offsets", summaries)
        self.assertIn("no_temporal_proxy", summaries)
        self.assertIn("no_warmup_or_engineered_coupling", summaries)
        self.assertIn("gi_only", summaries)
        self.assertIn("mh_only", summaries)

    def test_build_population_model_accepts_component_config(self) -> None:
        trajectories = _trajectories()
        model = build_population_model(
            trajectories,
            _knowledge_graph(),
            epochs=20,
            component_config=ModelComponentConfig(
                use_pathway_features=False,
                use_symptom_history=False,
                use_context_variables=False,
                use_temporal_recurrence=False,
                use_cross_domain_coupling=False,
                use_cohort_offsets=False,
                use_temporal_proxy=False,
                use_patient_warmup=False,
            ),
        )

        self.assertFalse(model.component_config.use_pathway_features)
        self.assertFalse(model.component_config.use_symptom_history)
        self.assertFalse(model.component_config.use_context_variables)
        self.assertFalse(model.component_config.use_temporal_recurrence)
        self.assertFalse(model.component_config.use_cross_domain_coupling)
        self.assertFalse(model.component_config.use_cohort_offsets)
        self.assertFalse(model.component_config.use_temporal_proxy)
        self.assertFalse(model.component_config.use_patient_warmup)

    def test_run_proxy_robustness_suite_returns_runs_and_aggregate(self) -> None:
        trajectories = _trajectories() * 3
        runs, aggregates = run_proxy_robustness_suite(
            trajectories,
            _knowledge_graph(),
            seeds=(0,),
            split_seeds=(0,),
            proxy_thresholds=(0.38,),
            label_variants=("identity",),
            missingness_settings=((0.0, 0.0),),
            epochs=10,
        )

        self.assertEqual(len(runs), 1)
        self.assertIn("proxy_robustness", aggregates)
        self.assertGreaterEqual(aggregates["proxy_robustness"].gi_auc_mean, 0.0)

    def test_compare_models_handles_baselines(self) -> None:
        trajectories = _trajectories()
        kg = _knowledge_graph()
        proposed = build_population_model(trajectories, kg, epochs=40)
        baselines = make_proposal_baselines(trajectories, kg)

        compared = compare_models(trajectories, {"proposed": proposed, "lr_fg": baselines["lr_fg"]})

        self.assertIn("proposed", compared)
        self.assertIn("lr_fg", compared)
        self.assertIn("gbt_tabular", baselines)
        self.assertIn("elastic_net", baselines)
        self.assertIn("pgru", baselines)
        self.assertIn("food4healthkg", baselines)
        self.assertIn("pcgr", baselines)

    def test_new_baselines_produce_risk_vectors(self) -> None:
        trajectories = _trajectories()
        kg = _knowledge_graph()
        baselines = make_proposal_baselines(trajectories, kg)
        previous = trajectories[0].observations[0]
        target_food = trajectories[0].observations[1].food

        for name in ("elastic_net", "pgru", "food4healthkg", "pcgr", "ar_ps"):
            risk = baselines[name].predict_next_risk(target_food, previous.symptoms, previous.context)
            self.assertTrue(risk.gi)
            self.assertTrue(risk.mh)

    def test_doubly_robust_off_policy_evaluation_returns_valid_summary(self) -> None:
        trajectories = _trajectories()
        kg = _knowledge_graph()
        model = build_population_model(trajectories, kg, epochs=20)
        food_library = [
            FoodItem("c1", "milk option", {"lactose": 2.0}),
            FoodItem("c2", "salmon option", {"epa": 2.0}),
            FoodItem("c3", "balanced option", {"lactose": 0.5, "epa": 1.0}),
        ]

        summary = evaluate_recommendation_policy_offline(
            trajectories,
            model,
            behavior_trajectories=trajectories,
            food_library=food_library,
        )

        self.assertGreater(summary.num_trajectories, 0)
        self.assertGreaterEqual(summary.effective_sample_size, 0.0)
        self.assertGreaterEqual(summary.direct_method_cost, 0.0)
        self.assertGreaterEqual(summary.ips_cost, 0.0)
        self.assertGreaterEqual(summary.self_normalized_ips_cost, 0.0)
        self.assertGreaterEqual(summary.doubly_robust_cost, 0.0)

    def test_followed_vs_ignored_recommendation_evaluation_returns_summary(self) -> None:
        trajectories = _trajectories()
        kg = _knowledge_graph()
        model = build_population_model(trajectories, kg, epochs=20)
        food_library = [
            FoodItem("f2", "milk", {"lactose": 2.0}),
            FoodItem("f4", "salmon", {"epa": 2.0}),
            FoodItem("f6", "mixed", {"lactose": 1.0, "epa": 1.0}),
        ]

        summary, sensitivity = evaluate_recommendation_outcomes(
            trajectories,
            model,
            food_library=food_library,
        )

        self.assertGreaterEqual(summary.followed_count + summary.ignored_count, 1)
        self.assertGreaterEqual(summary.mean_follow_propensity, 0.0)
        self.assertLessEqual(summary.mean_follow_propensity, 1.0)
        self.assertTrue(sensitivity)

    def test_wilcoxon_and_significance_helpers_return_valid_values(self) -> None:
        result = paired_wilcoxon_signed_rank([0.8, 0.7, 0.9], [0.6, 0.4, 0.5])
        self.assertGreaterEqual(result.p_value, 0.0)
        self.assertLessEqual(result.p_value, 1.0)

        trajectories = _trajectories()
        kg = _knowledge_graph()
        proposed = build_population_model(trajectories, kg, epochs=40)
        baseline = PopulationLinearBaseline.from_trajectories(trajectories).fit(trajectories, epochs=20)

        comparison = benchmark_significance(trajectories, proposed, baseline, metric="gi_auc")
        self.assertGreaterEqual(comparison.p_value, 0.0)
        self.assertLessEqual(comparison.p_value, 1.0)

    def test_benchmark_significance_reuses_cached_patient_scores_across_metrics(self) -> None:
        left_model = object()
        right_model = object()
        trajectories = [object(), object()]
        score_cache: dict[tuple[int, bool], dict[str, list[float]]] = {}

        def fake_patient_level_scores(trajectory, model, *, adapt_patients=False, adaptation_cache=None):
            del adaptation_cache
            offset = 0.1 if model is left_model else 0.0
            return {
                "gi_auc": 0.6 + offset,
                "mh_brier": 0.2 + offset,
            }

        with patch("digest.evaluation._patient_level_scores", side_effect=fake_patient_level_scores) as scorer:
            benchmark_significance(
                trajectories,
                left_model,
                right_model,
                metric="gi_auc",
                score_cache=score_cache,
            )
            benchmark_significance(
                trajectories,
                left_model,
                right_model,
                metric="mh_brier",
                score_cache=score_cache,
            )

        self.assertEqual(scorer.call_count, 4)


if __name__ == "__main__":
    unittest.main()
