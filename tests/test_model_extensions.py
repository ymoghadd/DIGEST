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
from gbdt.model import (
    GI_TO_MH_BURDEN_COUPLING_FLOOR,
    GI_TO_MH_COUPLING_FLOOR,
    JointSymptomRiskModel,
    MH_TO_GI_COUPLING_FLOOR,
    ModelComponentConfig,
    PatientParameters,
    _coupling_transition_weight,
    _lagged_coupling_targets,
    _compute_positive_class_weights,
    _history_feature_values,
    _lagged_cross_domain_features,
    _mh_coupling_target,
    _prepare_population_transitions,
    _transition_context,
)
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

    def test_transition_context_uses_decision_time_context_only(self) -> None:
        previous = PatientObservation(
            time_index=1,
            food=FoodItem("f1", "meal1", {}),
            symptoms=SymptomState(gi={"bloating": 0.1}, mh={"anxiety": 0.2}),
            context=ContextFeatures(values={"stress": 0.2, "sleep_quality_score": 80.0}),
        )
        current = PatientObservation(
            time_index=3,
            food=FoodItem("f2", "meal2", {}),
            symptoms=SymptomState(gi={"bloating": 0.8}, mh={"anxiety": 0.9}),
            context=ContextFeatures(values={"stress": 0.9, "sleep_quality_score": 20.0}),
        )

        features = _transition_context(previous, current)

        self.assertEqual(features["stress"], 0.2)
        self.assertEqual(features["sleep_quality_score"], 80.0)
        self.assertNotIn("delta_ctx::stress", features)
        self.assertEqual(features["time_gap_days"], 2.0)

    def test_mh_coupling_target_preserves_signed_mh_delta(self) -> None:
        previous = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.7})
        worsening = SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.9})
        improving = SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.2})

        self.assertGreater(_mh_coupling_target(previous, worsening), 0.0)
        self.assertLess(_mh_coupling_target(previous, improving), 0.0)

    def test_coupling_transition_weight_upweights_gi_changes(self) -> None:
        flat_previous = SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})
        flat_current = SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})
        changing_current = SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0})

        self.assertLess(
            _coupling_transition_weight(flat_previous, flat_current),
            _coupling_transition_weight(flat_previous, changing_current),
        )

    def test_lagged_coupling_targets_ignore_small_future_changes(self) -> None:
        ordered = [
            PatientObservation(
                time_index=1,
                food=FoodItem("f1", "meal1", {}),
                symptoms=SymptomState(gi={"bloating": 0.1}, mh={"anxiety": 0.2}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=2,
                food=FoodItem("f2", "meal2", {}),
                symptoms=SymptomState(gi={"bloating": 0.3}, mh={"anxiety": 0.22}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=3,
                food=FoodItem("f3", "meal3", {}),
                symptoms=SymptomState(gi={"bloating": 0.4}, mh={"anxiety": 0.24}),
                context=ContextFeatures(),
            ),
        ]

        targets = _lagged_coupling_targets(ordered, 0, horizon=2, deadzone=0.05, baseline_mode="current")

        self.assertGreater(targets["mh_future_delta"], 0.0)
        self.assertEqual(targets["mh_future_direction_weight"], 0.0)
        self.assertEqual(targets["mh_future_direction_label"], 1.0)

    def test_lagged_cross_domain_features_capture_gi_t_to_mh_t_plus_1_signal(self) -> None:
        history = [
            PatientObservation(
                time_index=1,
                food=FoodItem("f1", "meal1", {}),
                symptoms=SymptomState(gi={"bloating": 0.2}, mh={"anxiety": 0.0}),
                context=ContextFeatures(),
            ),
            PatientObservation(
                time_index=2,
                food=FoodItem("f2", "meal2", {}),
                symptoms=SymptomState(gi={"bloating": 0.5}, mh={"anxiety": 0.1}),
                context=ContextFeatures(),
            ),
        ]

        features = _lagged_cross_domain_features({"bloating": 0.9}, history)

        self.assertEqual(features["lag_gi::bloating"], 0.9)
        self.assertGreater(features["lag_gi_burden_delta"], 0.0)
        self.assertIn("lag_gi_burden_mean_3", features)
        self.assertIn("lag_gi_burden_delta_3", features)
        self.assertIn("lag_gi_flare_indicator", features)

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
        return JointSymptomRiskModel(
            knowledge_graph=kg,
            parameters=params,
            component_config=ModelComponentConfig(use_family_features=True),
        )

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

    def test_predict_mh_given_gi_conditions_mh_on_supplied_gi_state(self) -> None:
        model = self._build_model()
        food = FoodItem("meal", "neutral", {})
        previous = SymptomState(gi={"bloating": 0.0}, mh={"anxiety": 0.0})

        low_gi = model.predict_mh_given_gi(
            food,
            previous,
            conditioned_gi={"bloating": 0.0},
            context=ContextFeatures(),
        )
        high_gi = model.predict_mh_given_gi(
            food,
            previous,
            conditioned_gi={"bloating": 1.0},
            context=ContextFeatures(),
        )

        self.assertLess(low_gi.mh["anxiety"], high_gi.mh["anxiety"])

    def test_training_loss_penalizes_missing_gi_to_mh_coupling(self) -> None:
        food = FoodItem("meal", "neutral", {})
        trajectories = [
            PatientTrajectory(
                patient_id="p1",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=food,
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 0.0}),
                        context=ContextFeatures(),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=food,
                        symptoms=SymptomState(gi={"bloating": 1.0}, mh={"anxiety": 1.0}),
                        context=ContextFeatures(),
                    ),
                ],
            )
        ]

        weak = self._build_model()
        weak.parameters.rho["anxiety"]["gi_burden"] = 0.0
        weak.parameters.rho_mh_burden["gi_burden"] = 0.0

        strong = self._build_model()
        strong.parameters.rho["anxiety"]["gi_burden"] = 1.5
        strong.parameters.rho_mh_burden["gi_burden"] = 1.5

        self.assertLess(strong.training_loss(trajectories), weak.training_loss(trajectories))

    def test_clip_cross_domain_coupling_preserves_nonnegative_gi_to_mh_effects(self) -> None:
        params = PatientParameters(
            gi_symptoms=["bloating"],
            mh_symptoms=["anxiety"],
            rho={"anxiety": {"bloating": -0.4}},
            psi={"bloating": {"anxiety": -0.3}},
            rho_mh_burden={"bloating": -0.2},
        )

        params.clip_cross_domain_coupling()

        self.assertEqual(params.rho["anxiety"]["gi_burden"], GI_TO_MH_COUPLING_FLOOR)
        self.assertEqual(params.rho_mh_burden["gi_burden"], GI_TO_MH_BURDEN_COUPLING_FLOOR)

    def test_direct_coupling_auxiliary_update_tracks_worsening_mh_delta(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={"lactose": {"fodmap": 1.0}},
            family_to_pathway={"fodmap": {"osmotic_load": 1.0}},
        )

        def build_params() -> PatientParameters:
            params = PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                compound_family_weights={"lactose": {"fodmap": 1.0}},
                beta_gi={"bloating": {"fodmap": 0.0}},
                beta_mh={"anxiety": {"fodmap": 0.0}},
                alpha_gi={"bloating": {"lactose": 0.0}},
                alpha_mh={"anxiety": {"lactose": 0.0}},
                gamma={"bloating": {"bloating": 0.0}},
                lambda_mh={"anxiety": {"anxiety": 0.0}},
                rho={"anxiety": {"bloating": 0.0}},
                psi={"bloating": {"anxiety": 0.0}},
                delta_gi={"bloating": {}},
                delta_mh={"anxiety": {}},
                eta_gi={"bloating": {"osmotic_load": 0.0}},
                eta_mh={"anxiety": {"osmotic_load": 0.0}},
                beta_mh_burden={"fodmap": 0.0},
                alpha_mh_burden={"lactose": 0.0},
                lambda_mh_burden={"anxiety": 0.0},
                rho_mh_burden={"bloating": 0.0},
                delta_mh_burden={},
                eta_mh_burden={"osmotic_load": 0.0},
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": 0.0},
                intercept_mh_burden=0.0,
            )
            params.ensure_support([], kg)
            return params

        worsening = build_params()
        worsening_priors = worsening.clone()
        stable = build_params()
        stable_priors = stable.clone()

        worsening_transition = [
            (
                {"lactose": 1.0},
                {"bloating": 1.0},
                {"anxiety": 0.0},
                {},
                [],
                {"mh::anxiety": 1.0, "mh_burden": 1.0, "mh_delta": 1.0, "mh_coupling_target": 1.0},
            )
        ]
        stable_transition = [
            (
                {"lactose": 1.0},
                {"bloating": 1.0},
                {"anxiety": 1.0},
                {},
                [],
                {"mh::anxiety": 1.0, "mh_burden": 1.0, "mh_delta": -1.0, "mh_coupling_target": -1.0},
            )
        ]

        worsening.train_epoch(
            worsening_transition,
            kg,
            worsening_priors,
            learning_rate=0.1,
            prior_strength=0.0,
            l1_cross_domain=0.0,
        )
        stable.train_epoch(
            stable_transition,
            kg,
            stable_priors,
            learning_rate=0.1,
            prior_strength=0.0,
            l1_cross_domain=0.0,
        )

        self.assertGreater(worsening.rho_mh_burden["gi_burden"], stable.rho_mh_burden["gi_burden"])

    def test_lagged_direction_coupling_updates_track_future_direction(self) -> None:
        kg = MechanisticKnowledgeGraph(
            compound_to_family={"lactose": {"fodmap": 1.0}},
            family_to_pathway={"fodmap": {"osmotic_load": 1.0}},
        )

        def build_params() -> PatientParameters:
            params = PatientParameters(
                gi_symptoms=["bloating"],
                mh_symptoms=["anxiety"],
                compound_family_weights={"lactose": {"fodmap": 1.0}},
                beta_gi={"bloating": {"fodmap": 0.0}},
                beta_mh={"anxiety": {"fodmap": 0.0}},
                alpha_gi={"bloating": {"lactose": 0.0}},
                alpha_mh={"anxiety": {"lactose": 0.0}},
                gamma={"bloating": {"bloating": 0.0}},
                lambda_mh={"anxiety": {"anxiety": 0.0}},
                rho={"anxiety": {"bloating": 0.0}},
                psi={"bloating": {"anxiety": 0.0}},
                delta_gi={"bloating": {}},
                delta_mh={"anxiety": {}},
                eta_gi={"bloating": {"osmotic_load": 0.0}},
                eta_mh={"anxiety": {"osmotic_load": 0.0}},
                beta_mh_burden={"fodmap": 0.0},
                alpha_mh_burden={"lactose": 0.0},
                lambda_mh_burden={"anxiety": 0.0},
                rho_mh_burden={"bloating": 0.0},
                delta_mh_burden={},
                eta_mh_burden={"osmotic_load": 0.0},
                intercept_gi={"bloating": 0.0},
                intercept_mh={"anxiety": 0.0},
                intercept_mh_burden=0.0,
            )
            params.ensure_support([], kg)
            return params

        worsening = build_params()
        worsening_priors = worsening.clone()
        improving = build_params()
        improving_priors = improving.clone()

        worsening_transition = [
            (
                {"lactose": 1.0},
                {"bloating": 1.0},
                {"anxiety": 0.0},
                {},
                [],
                {
                    "mh::anxiety": 1.0,
                    "mh_burden": 1.0,
                    "mh_future_delta": 0.8,
                    "mh_future_direction_label": 1.0,
                    "mh_future_direction_weight": 1.0,
                },
            )
        ]
        improving_transition = [
            (
                {"lactose": 1.0},
                {"bloating": 1.0},
                {"anxiety": 1.0},
                {},
                [],
                {
                    "mh::anxiety": 0.0,
                    "mh_burden": 0.0,
                    "mh_future_delta": -0.8,
                    "mh_future_direction_label": 0.0,
                    "mh_future_direction_weight": 1.0,
                },
            )
        ]

        worsening.train_epoch(
            worsening_transition,
            kg,
            worsening_priors,
            learning_rate=0.1,
            prior_strength=0.0,
            l1_cross_domain=0.0,
            coupling_target_mode="lagged_direction",
            coupling_aux_reg_weight=0.1,
        )
        improving.train_epoch(
            improving_transition,
            kg,
            improving_priors,
            learning_rate=0.1,
            prior_strength=0.0,
            l1_cross_domain=0.0,
            coupling_target_mode="lagged_direction",
            coupling_aux_reg_weight=0.1,
        )

        self.assertGreater(worsening.rho_mh_burden["gi_burden"], improving.rho_mh_burden["gi_burden"])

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
            trained.parameters.rho["anxiety"]["gi_burden"],
            model.parameters.rho["anxiety"]["gi_burden"],
        )
        self.assertNotEqual(
            trained.parameters.psi["bloating"]["mh_burden"],
            model.parameters.psi["bloating"]["mh_burden"],
        )
        self.assertGreaterEqual(
            trained.parameters.psi["bloating"]["mh_burden"],
            MH_TO_GI_COUPLING_FLOOR,
        )
        self.assertGreaterEqual(
            trained.parameters.rho["anxiety"]["gi_burden"],
            GI_TO_MH_COUPLING_FLOOR,
        )
        self.assertGreaterEqual(
            trained.parameters.rho_mh_burden["gi_burden"],
            GI_TO_MH_BURDEN_COUPLING_FLOOR,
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

    def test_compute_positive_class_weights_falls_back_to_raw_observations_without_transitions(self) -> None:
        trajectories = [
            PatientTrajectory(
                patient_id=f"p{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}", "meal", {}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if index == 0 else 0.0},
                            mh={"anxiety": 1.0 if index == 0 else 0.0},
                        ),
                        context=ContextFeatures(),
                    ),
                ],
            )
            for index in range(4)
        ]

        gi_weights = _compute_positive_class_weights(trajectories, "gi")
        mh_weights = _compute_positive_class_weights(trajectories, "mh")

        self.assertEqual(gi_weights["bloating"], 3.0)
        self.assertEqual(mh_weights["anxiety"], 3.0)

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

    def test_population_transitions_use_decision_time_context(self) -> None:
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
        self.assertEqual(transitions[0][3]["stress"], 0.2)
        self.assertEqual(transitions[0][3]["prev_ctx::stress"], 0.2)
        self.assertNotIn("delta_ctx::stress", transitions[0][3])
        self.assertIn("gi_delta", transitions[0][5])
        self.assertIn("mh_delta::anxiety", transitions[0][5])
        self.assertIn("coupling_transition_weight", transitions[0][5])
        self.assertIn("mh_future_delta", transitions[0][5])
        self.assertIn("mh_future_direction_label", transitions[0][5])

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
