"""Scientific bookkeeping checks for the compact ablation screen."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from digest.schemas import FoodItem, PatientObservation, PatientTrajectory, RiskVector, SymptomState

spec = importlib.util.spec_from_file_location(
    "component_ablation", Path(__file__).parents[1] / "scripts/run_component_ablation.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def test_scores_exclude_missing_domains_and_average_squared_errors():
    class Model:
        def predict_next_risk(self, *args, **kwargs):
            return RiskVector({"pain": .5}, {"fatigue": .5})

    food = FoodItem("f", "food", {})
    trajectory = PatientTrajectory("p", [
        PatientObservation(0, food, SymptomState({"pain": 0}, {})),
        PatientObservation(1, food, SymptomState({"pain": 0}, {})),
        PatientObservation(2, food, SymptomState({"pain": .5}, {"fatigue": 1})),
    ])
    scores = screen.score_patients([trajectory], Model())["p"]
    assert scores["gi"] == pytest.approx(.125)
    assert scores["mh"] == pytest.approx(.25)


def test_repeated_validation_patients_are_clustered_before_bootstrap():
    runs = []
    for seed in (0, 1):
        runs.extend([
            {"seed": seed, "variant": "reference", "patients": {"p": {"gi": .2}}},
            {"seed": seed, "variant": "no_state", "patients": {"p": {"gi": .1}}},
        ])
    result = screen.paired_summary(runs)["no_state"]["gi"]
    assert result["unique_validation_patients"] == 1
    assert result["delta_mse"] == pytest.approx(-.1)
    assert result["wins"] == 2


def test_auxiliary_loss_ablation_keeps_coupling_enabled():
    config, overrides = screen.variants()["coupling_both_no_aux"]
    assert config.gi_to_mh_enabled() and config.mh_to_gi_enabled()
    assert overrides == {"direct_coupling_weight": 0., "conditional_mh_coupling_weight": 0.}


@pytest.fixture
def recommendation_case():
    from digest.model import JointSymptomRiskModel, PatientParameters
    from digest.synthetic import SCENARIOS, SimulatorConfig, generate_dataset
    from digest.synthetic.foods import food_graph

    dataset = generate_dataset(SimulatorConfig(patients=6, observations=30,
                                               coupling=SCENARIOS["combined"]))
    train, validation = dataset.observed[:4], dataset.observed[4:5]
    graph = food_graph()
    model = JointSymptomRiskModel(graph, PatientParameters.from_population(train, graph),
                                 component_config=screen.variants()["reference"][0])
    return dataset, train, validation, model


@pytest.mark.parametrize("policy", ["coefficients", "hierarchical_residual"])
def test_recommendation_default_adapts_from_train_and_prefix_only(recommendation_case, monkeypatch, policy):
    from digest.synthetic import adaptation, hierarchical_residual
    from digest.synthetic.evaluation import evaluate_existing_recommender

    dataset, train, validation, model = recommendation_case
    module = adaptation if policy == "coefficients" else hierarchical_residual
    fit = module.fit_prior
    seen = []

    def tracked_fit(model_arg, patients, **kwargs):
        seen.append([t.patient_id for t in patients])
        return fit(model_arg, patients, **kwargs)

    monkeypatch.setattr(module, "fit_prior", tracked_fit)
    result, population, prior = screen.evaluate_recommendations(dataset, train, validation, model, policy)
    assert seen == [[t.patient_id for t in train]]
    assert prior["n_patients"] == len(train)
    assert result["recommendation_model"] == "population_with_" + policy
    assert population["recommendation_model"] == "population"
    assert sum(result["choice_counts"].values()) == result["count"]
    assert len([count for count in result["choice_counts"].values() if count]) > 1
    assert set(result["constant_food_mean_regret"]) == set(result["choice_counts"])

    trajectory = validation[0]
    changed = replace(trajectory, observations=[
        replace(o, symptoms=SymptomState(gi={"abdominal_pain": .99}, mh={"fatigue": .01}))
        if index >= 5 else o for index, o in enumerate(trajectory.observations)])
    again = evaluate_existing_recommender(dataset, [changed], model, adapt_patients=True,
                                          patient_adaptation=policy, coefficient_prior=prior)
    # Prediction of target 5 may use observations 0..4, never target 5 or later.
    for before, after in zip(result["rows"][:5], again["rows"][:5]):
        assert before["model_food_id"] == after["model_food_id"]
        assert before["patient_coefficients"] == after["patient_coefficients"]
        assert before["predicted_objective"] == after["predicted_objective"]


@pytest.mark.parametrize("policy", ["coefficients", "hierarchical_residual"])
def test_adaptation_preserves_food_blind_ablation_and_reports_ties(recommendation_case, policy):
    dataset, train, validation, model = recommendation_case
    model = replace(model, component_config=screen.variants()["history_recurrence_only"][0])
    result, population, prior = screen.evaluate_recommendations(dataset, train, validation, model, policy)
    assert prior["compounds"] == []
    assert not prior.get("use_food_features", False)
    assert result["tied_best_fraction"] == population["tied_best_fraction"] == 1
    assert all(row["tied_best_count"] == 6 for row in result["rows"])


def test_recommendation_prior_rejects_overlapping_patients(recommendation_case):
    dataset, train, _, model = recommendation_case
    with pytest.raises(ValueError, match="disjoint"):
        screen.evaluate_recommendations(dataset, train, train[:1], model)


def test_population_control_does_not_fit_adaptation(recommendation_case, monkeypatch):
    from digest.synthetic import adaptation

    dataset, train, validation, model = recommendation_case

    def forbidden(*args, **kwargs):
        raise AssertionError("Population-only policy must not fit patient adaptation")

    monkeypatch.setattr(adaptation, "fit_prior", forbidden)
    result, population, prior = screen.evaluate_recommendations(
        dataset, train, validation, model, policy="population")
    assert result["recommendation_model"] == "population"
    assert population is prior is None


def test_zero_hierarchical_residual_preserves_population_predictions(recommendation_case):
    import numpy as np
    from digest.synthetic import hierarchical_residual as residual
    from digest.synthetic.foods import food_library

    _, train, validation, model = recommendation_case
    prior = residual.fit_prior(model, train)
    corrected = residual.HierarchicalResidualModel(model, prior, np.zeros_like(prior["coefficients"]))
    history = validation[0].observations[:10]
    previous = history[-1]
    for food in food_library():
        base = model.rollout_do_risk([food], previous.symptoms, previous.context, history=history)[0]
        actual = corrected.predict(food, previous.symptoms, previous.context, history)
        assert actual.gi == pytest.approx(base.gi)
        assert actual.mh == pytest.approx(base.mh)
    with pytest.raises(ValueError, match="matching trained prior"):
        residual.adapt(model, validation[0], {**prior, "adaptation_version": "wrong"})
