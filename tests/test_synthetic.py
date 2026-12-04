from dataclasses import asdict, replace
import json

import pytest

from digest.model import (_cohort_from_context, _prepare_population_transitions,
                        _cross_domain_mechanism_state)
from digest.synthetic import SCENARIOS, SimulatorConfig, generate_dataset
from digest.synthetic.config import Coupling
from digest.synthetic.evaluation import (FitConfig, benchmark_components, fit_observed,
                                       run_benchmark, transition_diagnostics, existing_metrics)
from digest.synthetic.foods import food_graph, food_library
from digest.synthetic.oracle import counterfactual, structural_outcome, oracle_recommendation_label
from digest.synthetic.simulator import assert_observed, load_observed, behavior_policy
from digest.schemas import FoodItem


@pytest.fixture
def dataset():
    return generate_dataset(SimulatorConfig(patients=6, observations=30))


def test_deterministic_generation_and_splits(dataset):
    assert dataset == generate_dataset(dataset.config)
    other = generate_dataset(replace(dataset.config, seed=77))
    assert dataset.observed != other.observed
    groups = [set(t.patient_id for t in group) for group in dataset.splits()]
    assert all(groups)
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    assert set.union(*groups) == set(dataset.patients)
    assert dataset.splits() == generate_dataset(dataset.config).splits()


def test_null_and_independent_mechanisms(dataset):
    assert all(v == 0 for v in asdict(SCENARIOS["null"]).values())
    pid = dataset.observed[0].patient_id
    patient, record = dataset.patients[pid], dataset.transitions[pid][0]
    food = food_library()[3]
    base = structural_outcome(dataset.config, patient, record, food)
    for name, destination in (("gi_to_mh_direct", "mh"), ("gi_to_mh_mediated", "mh"),
                              ("mh_to_gi_direct", "gi"), ("mh_to_gi_mediated", "gi")):
        config = replace(dataset.config, coupling=Coupling(**{name: 1.0}))
        changed = structural_outcome(config, patient, record, food)
        assert list(getattr(changed, destination).values())[0] > list(getattr(base, destination).values())[0]
        other = "gi" if destination == "mh" else "mh"
        assert getattr(changed, other) == getattr(base, other)
        assert structural_outcome(replace(config, coupling=Coupling()), patient, record, food) == base


def test_mediated_requires_support_and_direct_does_not(dataset):
    pid = dataset.observed[0].patient_id
    patient, record = dataset.patients[pid], dataset.transitions[pid][0]
    zero_support = FoodItem("test_zero_support", "Test zero support", {"synthetic_c1": 0.0, "synthetic_c2": 0.0})
    base = structural_outcome(dataset.config, patient, record, zero_support)
    mediated = replace(dataset.config, coupling=SCENARIOS["mediated"])
    direct = replace(dataset.config, coupling=SCENARIOS["direct"])
    assert structural_outcome(mediated, patient, record, zero_support) == base
    assert structural_outcome(direct, patient, record, zero_support).mh["fatigue"] > base.mh["fatigue"]
    food = food_library()[2]
    assert structural_outcome(mediated, patient, record, food).mh["fatigue"] > structural_outcome(dataset.config, patient, record, food).mh["fatigue"]
    support = food_graph().domain_support_from_pathways(food_graph().pathway_activations(food))
    assert _cross_domain_mechanism_state("gi", {"abdominal_pain": record.previous_gi}, support)["gi_burden_x_pathway_support_mh"] == record.previous_gi


def test_counterfactual_reuses_noise_and_matches_factual(dataset):
    foods = {f.food_id: f for f in food_library()}
    for trajectory in dataset.observed:
        for record in dataset.transitions[trajectory.patient_id]:
            snapshot = asdict(record)
            patient = dataset.patients[trajectory.patient_id]
            assert counterfactual(dataset.config, patient, record, foods[record.action_id]) == trajectory.observations[record.target_index].symptoms
            for food in foods.values():
                assert counterfactual(dataset.config, patient, record, food) == structural_outcome(dataset.config, patient, record, food)
            assert asdict(record) == snapshot


def test_oracle_recommendation_labels_are_counterfactual_and_deterministic(dataset):
    foods = food_library()
    pid = dataset.observed[0].patient_id
    record = dataset.transitions[pid][0]
    label = oracle_recommendation_label(dataset.config, dataset.patients[pid], record, foods)
    assert label["optimal_food_id"] in label["candidate_objectives"]
    assert label == oracle_recommendation_label(dataset.config, dataset.patients[pid], record, foods)
    assert set(label["candidate_objectives"]) == {food.food_id for food in foods}
    assert label["optimal_objective"] == label["candidate_objectives"][label["optimal_food_id"]]


def test_observational_policy_and_timing(dataset):
    for trajectory in dataset.observed:
        for record in dataset.transitions[trajectory.patient_id]:
            probabilities = record.behavior_probabilities
            assert sum(probabilities.values()) == pytest.approx(1)
            assert min(probabilities.values()) >= dataset.config.exploration / 6
            assert record.selected_probability == probabilities[record.action_id]
            previous = trajectory.observations[record.target_index - 1]
            assert probabilities == behavior_policy(record.previous_gi, record.previous_mh, previous.food.food_id,
                                                      record.context, dataset.patients[trajectory.patient_id], 0.2)
    transitions = _prepare_population_transitions(dataset.observed)
    assert transitions[0][0] == dataset.observed[0].observations[1].food.compounds
    assert transitions[0][3]["synthetic_context"] == dataset.observed[0].observations[0].context.values["synthetic_context"]
    patient = next(iter(dataset.patients.values()))
    assert behavior_policy(0, 0, "", 0, patient, 0.2) != behavior_policy(1, 1, "", 0, patient, 0.2)


def test_observed_oracle_separation_and_roundtrip(dataset, tmp_path):
    dataset.save(tmp_path)
    assert load_observed(tmp_path / "observed.json") == dataset.observed
    payload = json.loads((tmp_path / "observed.json").read_text())
    payload[0]["oracle"] = {"rho_true": 1}
    (tmp_path / "invalid.json").write_text(json.dumps(payload))
    with pytest.raises(AssertionError):
        load_observed(tmp_path / "invalid.json")
    obs = dataset.observed[0].observations[0]
    obs.context.values["noise_gi"] = 0.2
    with pytest.raises(AssertionError):
        assert_observed(dataset.observed)
    with pytest.raises(AssertionError):
        fit_observed(dataset.observed, FitConfig(epochs=1))


def test_food_metadata_cannot_carry_oracle(dataset):
    dataset.observed[0].observations[0].food.metadata["rho_true"] = 1
    with pytest.raises(AssertionError):
        assert_observed(dataset.observed)


def test_temporal_coverage_weighting_and_valid_values():
    dataset = generate_dataset(SimulatorConfig(patients=6))
    assert_observed(dataset.observed)
    info = transition_diagnostics(dataset.observed)
    assert info["total_transitions"] == 6 * 49
    assert info["usable_after_history_warmup"] == 6 * 35
    assert info["full_14_day_history_fraction"] > 0.7
    assert info["fraction_full_weight"] > 0.5
    assert info["nonzero_14_day_exposure_transitions"] == info["history_checked_transitions"]
    assert info["nonzero_latent_volatility_transitions"] == info["history_checked_transitions"]
    with pytest.raises(ValueError):
        SimulatorConfig(observations=14)


def test_benchmark_config_and_existing_metrics(dataset, tmp_path):
    fit_config = FitConfig(epochs=1)
    result = run_benchmark(dataset, tmp_path, fit_config)
    config = json.loads((tmp_path / "model_config.json").read_text())
    expected_config = json.loads(json.dumps({
        "components": asdict(benchmark_components()),
        "fitting": asdict(fit_config),
    }))
    assert config["components"] == expected_config["components"]
    assert config["fitting"] == expected_config["fitting"]
    from digest.model import JointSymptomRiskModel
    model = JointSymptomRiskModel.load(tmp_path / "model.json")
    train, _, test = dataset.splits()
    assert result["evaluation"]["test"]["existing_ablation_metrics"] == existing_metrics(test, model)
    from digest.evaluation import evaluate_model
    native = evaluate_model(test, model, adapt_patients=False, coupling_target_mode="one_step_delta")
    metrics = result["evaluation"]["test"]["existing_ablation_metrics"]
    assert metrics["combined"]["coupling_slope"] == native.coupling_slope
    assert metrics["combined"]["coupling_spearman"] == native.coupling_spearman
    assert metrics["direct_only"]["coupling_slope"] == native.direct_gi_to_mh_coupling_slope
    assert metrics["mediated_only"]["coupling_slope"] == native.mediated_gi_to_mh_coupling_slope
    assert metrics["reverse"]["coupling_slope"] == native.reverse_coupling_slope
    serialized_model_components = json.loads(json.dumps(asdict(model.component_config)))
    assert serialized_model_components == config["components"]
    assert not model.component_config.use_temporal_proxy
    obs = train[0].observations[0]
    assert model._temporal_proxy_risk(obs.food.compounds, obs.symptoms, obs.context) is None
    assert _cohort_from_context(obs.context.values) == "nhanes"
    assert model.parameters.compound_family_weights == food_graph().compound_to_family
    for row in result["evaluation"]["test"]["oracle_response_comparison"].values():
        assert row["all_transitions"]["oracle_mean_response"] == 0
    assert "structural coefficient" in result["estimand_note"]


def test_signed_adaptation_learns_opposite_response_without_mutating_history():
    from digest.schemas import PatientObservation, PatientTrajectory, RiskVector, SymptomState
    from digest.synthetic.evaluation import _estimate_patient_food_response_scale

    class Predictor:
        def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
            return [RiskVector(gi={"pain": 0.5 + 0.25 * food.compounds["dose"]},
                               mh={"fatigue": 0.5 + 0.25 * food.compounds["dose"]})
                    for food in foods]

    food = FoodItem("food", "Food", {"dose": 1.0})
    negative = PatientTrajectory("negative", [
        PatientObservation(i, food, SymptomState(gi={"pain": 0.25}, mh={"fatigue": 0.25}))
        for i in range(13)])
    positive = replace(negative, observations=[replace(o, symptoms=SymptomState(
        gi={"pain": 0.75}, mh={"fatigue": 0.75})) for o in negative.observations])
    snapshot = asdict(negative)
    assert _estimate_patient_food_response_scale(Predictor(), negative) < 0
    assert _estimate_patient_food_response_scale(Predictor(), positive) == 1.0
    assert _estimate_patient_food_response_scale(
        Predictor(), negative, food_response_mode="positive") > 0
    assert asdict(negative) == snapshot
    assert _estimate_patient_food_response_scale(
        Predictor(), replace(negative, observations=negative.observations[:1]), prior_mean=-0.8) == -0.8
    with pytest.raises(ValueError, match="Unknown food response mode"):
        _estimate_patient_food_response_scale(Predictor(), negative, food_response_mode="invalid")


def test_llm_receives_adapted_predictions_and_prefix_only(dataset, monkeypatch):
    import digest.synthetic.evaluation as evaluation
    from digest.schemas import PatientTrajectory

    model = fit_observed(dataset.splits()[0], FitConfig(epochs=1))
    trajectory = dataset.splits()[2][0]
    captured = []
    prefixes = []

    def estimate(model_arg, prefix, *args, **kwargs):
        prefixes.append(prefix)
        assert kwargs["food_response_mode"] == "signed"
        return -1.0

    class Client:
        def available(self):
            return True

        def choose_food(self, prompt, candidate_ids):
            payload = json.loads(prompt[prompt.index("{\n"):])
            captured.append(payload)
            return candidate_ids[-1], "Chosen using adapted risks"

    monkeypatch.setattr(evaluation, "_estimate_patient_food_response_scale", estimate)
    result = evaluation.evaluate_existing_recommender(
        dataset, [trajectory], model, llm_client=Client(), adapt_patients=True)
    assert result["selection_source_counts"] == {"model": 0, "llm": len(trajectory.observations) - 1}
    assert all(row["food_response_scale"] == -1 for row in result["rows"])
    assert prefixes == [PatientTrajectory(trajectory.patient_id, trajectory.observations[:i])
                        for i in range(1, len(trajectory.observations))]
    first = trajectory.observations[0]
    adapted = evaluation._PatientFoodResponseModel(model, -1)
    foods = {food.food_id: food for food in food_library()}
    for candidate in captured[0]["candidates"]:
        food = foods[candidate["food_id"]]
        expected = adapted.rollout_do_risk([food], first.symptoms, first.context, history=[first])[0]
        assert candidate["gi_risk"] == pytest.approx(expected.aggregate()[0], abs=1e-6)
        assert candidate["mh_risk"] == pytest.approx(expected.aggregate()[1], abs=1e-6)
        contributions = adapted.estimate_family_contributions(food, first.symptoms, first.context, history=[first])
        for family, (gi, mh) in contributions.items():
            assert candidate["family_contributions"][family]["gi_delta"] == pytest.approx(gi, abs=1e-6)
            assert candidate["family_contributions"][family]["mh_delta"] == pytest.approx(mh, abs=1e-6)
    assert any(abs(candidate["gi_risk"] - model.rollout_do_risk(
        [foods[candidate["food_id"]]], first.symptoms, first.context, history=[first])[0].aggregate()[0]) > 1e-5
               for candidate in captured[0]["candidates"])


@pytest.mark.parametrize("adapt,mode", [(True, "signed"), (False, "positive")])
def test_benchmark_wires_llm_adaptation(dataset, tmp_path, monkeypatch, adapt, mode):
    import digest.synthetic.evaluation as evaluation
    calls = []

    class Client:
        def __init__(self, path):
            pass

        def available(self):
            return True

    def evaluate(*args, **kwargs):
        calls.append(kwargs)
        return {"adapt_patients": kwargs.get("adapt_patients", False)}

    monkeypatch.setattr(evaluation, "FrozenLocalHFRecommendationClient", Client)
    monkeypatch.setattr(evaluation, "evaluate_existing_recommender", evaluate)
    result = run_benchmark(dataset, tmp_path, FitConfig(epochs=1), llm_models=["local-test"],
                           food_response_mode=mode, llm_adapt_patients=adapt)
    llm_calls = [call for call in calls if "llm_client" in call]
    assert len(llm_calls) == 2
    assert all(call["adapt_patients"] is adapt and call["food_response_mode"] == mode for call in llm_calls)
    assert all(call["coefficient_prior"]["n_patients"] == len(dataset.splits()[0]) for call in llm_calls)
    assert result["evaluation"]["test"]["frozen_hf_llm::local-test"]["adapt_patients"] is adapt
    config = json.loads((tmp_path / "model_config.json").read_text())
    assert config["llm_adapt_patients"] is adapt
    assert config["food_response_mode"] == mode


@pytest.mark.parametrize("flags,mode,adapt", [
    ([], "signed", True),
    (["--food-response-mode", "positive", "--no-llm-adapt-patients"], "positive", False),
])
def test_benchmark_cli_forwards_adaptation(tmp_path, monkeypatch, flags, mode, adapt):
    import runpy
    import sys
    from pathlib import Path
    import digest.synthetic.evaluation as evaluation
    calls = []

    def benchmark(*args, **kwargs):
        calls.append(kwargs)
        return {"ground_truth": {}, "evaluation": {"test": {"existing_ablation_metrics": {}}},
                "diagnostics": {"test": {}}}

    monkeypatch.setattr(evaluation, "run_benchmark", benchmark)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(tmp_path), "--scenarios", "null",
                                    "--patients", "6", "--observations", "30", *flags])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_synthetic_coupling_benchmark.py"),
                   run_name="__main__")
    assert calls[0]["food_response_mode"] == mode
    assert calls[0]["llm_adapt_patients"] is adapt


def test_benchmark_cli_resume_rejects_old_adaptation_settings(tmp_path, monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path
    root = tmp_path / "null"
    root.mkdir()
    (root / "results.json").write_text("{}")
    (root / "model_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(tmp_path), "--scenarios", "null", "--resume"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_synthetic_coupling_benchmark.py"),
                       run_name="__main__")
    assert exc.value.code == 2
    assert "saved recommendation settings differ" in capsys.readouterr().err


def test_train_calibration_unpins_weak_opposite_food_responses():
    from digest.schemas import PatientObservation, PatientTrajectory, RiskVector, SymptomState
    from digest.synthetic.evaluation import (
        _estimate_patient_food_response_scale, _estimate_population_food_response_prior,
    )

    class WeakFoodModel:
        def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
            return [RiskVector(gi={"pain": 0.5 + 0.02 * food.compounds["dose"]},
                               mh={"fatigue": 0.5 + 0.02 * food.compounds["dose"]})
                    for food in foods]

    model = WeakFoodModel()
    food = FoodItem("food", "Food", {"dose": 1.0})
    patients = [PatientTrajectory(str(scale), [
        PatientObservation(i, food, SymptomState(
            gi={"pain": 0.5 + scale * 0.02}, mh={"fatigue": 0.5 + scale * 0.02}))
        for i in range(30)]) for scale in (-1, 1)]
    # Reproduce the observed failure: a narrow, already-shrunk prior pins even
    # perfectly consistent negative evidence to the population response.
    assert _estimate_patient_food_response_scale(
        model, patients[0], prior_mean=1, prior_variance=0.05, prior_strength=0.05) == 1
    prior = _estimate_population_food_response_prior(model, patients)
    assert prior["mean"] == pytest.approx(0)
    assert prior["variance"] == pytest.approx(1)
    assert prior["prior_strength"] < 0.05
    assert prior["calibration_transition_count"] == 30
    for patient, sign in zip(patients, (-1, 1)):
        fitted = _estimate_patient_food_response_scale(
            model, patient, prior_mean=prior["mean"], prior_variance=prior["variance"],
            prior_strength=prior["prior_strength"])
        assert fitted * sign > 0
        assert abs(fitted - sign) < 0.3


def test_uninformative_adaptation_does_not_choose_negative_endpoint():
    from digest.synthetic.evaluation import _select_food_response_scale, _food_response_candidates
    candidates = _food_response_candidates("signed")
    trace = [[0.01] * len(candidates) for _ in range(12)]
    assert _select_food_response_scale(trace, candidates, 1.0, 0.05, 0.0) == 1.0
    assert _select_food_response_scale([], candidates, 0.8, 0.05, 0.0) == 0.8
    with pytest.raises(ValueError, match="nonnegative"):
        _select_food_response_scale(trace, candidates, 1.0, 0.05, -1)


def test_independent_food_coefficients_recover_baselines_and_opposite_effects():
    import numpy as np
    from types import SimpleNamespace
    from digest.schemas import PatientObservation, PatientTrajectory, RiskVector, SymptomState
    from digest.synthetic.adaptation import adapt, design, sigmoid

    class FlatModel:
        knowledge_graph = food_graph()
        parameters = SimpleNamespace(gi_symptoms=["pain"], mh_symptoms=["fatigue"])

        def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
            return [RiskVector(gi={"pain": 0.5}, mh={"fatigue": 0.5}) for _ in foods]

    prior = {"compounds": ["synthetic_c1", "synthetic_c2"],
             "heads": [["gi", "pain"], ["mh", "fatigue"]],
             "coefficients": [[0, 0], [0, 0], [0, 0]], "ridge_strength": 0.001}
    truth = np.array([[0.4, -0.7], [1.2, -0.3], [-0.8, 1.4]])
    observations = []
    for i in range(61):
        food = food_library()[i % 6]
        gi, mh = design(food, prior["compounds"]) @ truth
        observations.append(PatientObservation(i, food, SymptomState(
            gi={"pain": sigmoid(gi)}, mh={"fatigue": sigmoid(mh)})))
    prefix = PatientTrajectory("patient", observations)
    before = asdict(prefix)
    fitted = adapt(FlatModel(), prefix, prior)
    assert np.allclose(fitted.coefficients, truth, atol=0.01)
    cold = adapt(FlatModel(), replace(prefix, observations=observations[:1]), prior)
    assert np.array_equal(cold.coefficients, prior["coefficients"])
    food = food_library()[1]
    predicted = fitted.rollout_do_risk([food], observations[-1].symptoms, history=observations)[0]
    expected = design(food, prior["compounds"]) @ truth
    assert predicted.gi["pain"] == pytest.approx(sigmoid(expected[0]), abs=0.001)
    assert predicted.mh["fatigue"] == pytest.approx(sigmoid(expected[1]), abs=0.001)
    assert asdict(prefix) == before
    # Later outcomes cannot enter an earlier prefix fit.
    changed_future = replace(observations[-1], symptoms=SymptomState(gi={"pain": 0}, mh={"fatigue": 1}))
    earlier = replace(prefix, observations=observations[:-1])
    assert np.array_equal(adapt(FlatModel(), earlier, prior).coefficients,
                          adapt(FlatModel(), replace(prefix, observations=[*observations[:-1], changed_future][:-1]), prior).coefficients)


def test_llm_coefficient_prompt_uses_all_candidates(dataset):
    from digest.synthetic.adaptation import fit_prior
    from digest.synthetic.evaluation import evaluate_existing_recommender
    model = fit_observed(dataset.splits()[0], FitConfig(epochs=1))
    prior = fit_prior(model, dataset.splits()[0])
    seen = []

    class Client:
        def available(self):
            return True

        def choose_food(self, prompt, candidate_ids):
            payload = json.loads(prompt[prompt.index("{\n"):])
            assert len(candidate_ids) == len(payload["candidates"]) == 6
            seen.append(payload)
            return candidate_ids[0], "Using personalized risks"

    result = evaluate_existing_recommender(dataset, dataset.splits()[1], model,
        llm_client=Client(), adapt_patients=True, patient_adaptation="coefficients", coefficient_prior=prior)
    assert result["selection_source_counts"]["llm"] == result["count"]
    assert all(row["patient_coefficients"] is not None for row in result["rows"])
    assert set(result["prediction_rmse"]) == {"gi", "mh"}
    assert seen


def test_requested_llm_failure_stops_before_training(dataset, tmp_path, monkeypatch):
    import digest.synthetic.evaluation as evaluation
    class Unavailable:
        error = "backend missing"
        def __init__(self, path):
            pass
        def available(self):
            return False
    monkeypatch.setattr(evaluation, "FrozenLocalHFRecommendationClient", Unavailable)
    with pytest.raises(RuntimeError, match="backend missing"):
        run_benchmark(dataset, tmp_path, llm_models=["missing"])
    assert not (tmp_path / "model.json").exists()


def test_frozen_llm_json_and_invalid_output(monkeypatch):
    from digest.synthetic.llm import FrozenLocalHFRecommendationClient
    client = FrozenLocalHFRecommendationClient("unused")
    monkeypatch.setattr(client, "generate", lambda prompt: '```json\n{"chosen_food_id": "a", "rationale": "lower risk"}\n```')
    assert client.choose_food("prompt", ["a", "b"]) == ("a", "lower risk")
    monkeypatch.setattr(client, "generate", lambda prompt: '{"chosen_food_id": "not-a-candidate"}')
    with pytest.raises(ValueError, match="after two attempts"):
        client.choose_food("prompt", ["a", "b"])


def test_expected_recommendation_ignores_realized_future_noise(dataset):
    pid = dataset.observed[0].patient_id
    patient, record = dataset.patients[pid], dataset.transitions[pid][0]
    foods = food_library()
    changed = replace(record, noise_gi=3.0, noise_mh=-3.0)
    label = oracle_recommendation_label(dataset.config, patient, record, foods)
    assert label['label_version'] == 'expected_joint_burden_v2'
    assert label == oracle_recommendation_label(dataset.config, patient, changed, foods)
    realized = oracle_recommendation_label(dataset.config, patient, changed, foods, noise_mode='realized')
    for food in foods:
        outcome = counterfactual(dataset.config, patient, changed, food)
        assert realized['candidate_objectives'][food.food_id] == pytest.approx(
            0.5 * (outcome.gi['abdominal_pain'] + outcome.mh['fatigue']))
    assert realized['candidate_objectives'] != label['candidate_objectives']


def test_expected_recommendation_matches_noise_integral(dataset):
    import numpy as np
    from digest.synthetic.oracle import _structural_logits
    pid = dataset.observed[0].patient_id
    patient, record = dataset.patients[pid], dataset.transitions[pid][0]
    foods = food_library()
    # Independent dense trapezoidal integration against the normal density.
    z = np.linspace(-9, 9, 20001)
    density = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    label = oracle_recommendation_label(dataset.config, patient, record, foods)
    for food in foods:
        for domain, mu in zip(('gi', 'mh'), _structural_logits(dataset.config, patient, record, food)):
            values = density / (1 + np.exp(-(mu + patient.noise_scale * z)))
            integral = np.sum((values[:-1] + values[1:]) * 0.5 * np.diff(z))
            assert label['candidate_outcomes'][food.food_id][domain + '_burden'] == pytest.approx(integral, abs=1e-10)
    noiseless_patient = replace(patient, noise_scale=0)
    noiseless_record = replace(record, noise_gi=0, noise_mh=0)
    expected = oracle_recommendation_label(dataset.config, noiseless_patient, record, foods)
    realized = oracle_recommendation_label(dataset.config, noiseless_patient, noiseless_record, foods, noise_mode='realized')
    assert expected['candidate_objectives'] == pytest.approx(realized['candidate_objectives'])


def test_evaluation_versions_expected_and_realized_metrics(dataset):
    from digest.synthetic.evaluation import fit_observed, evaluate_existing_recommender
    train, validation, _ = dataset.splits()
    model = fit_observed(train, FitConfig(epochs=1))
    result = evaluate_existing_recommender(dataset, validation[:1], model)
    assert result['oracle_label_version'] == 'expected_joint_burden_v2'
    assert result['realized_top1_accuracy'] == pytest.approx(
        sum(row['realized_hit'] for row in result['rows']) / result['count'])
    for row in result['rows']:
        assert row['oracle_label_version'] == result['oracle_label_version']
        assert row['hit'] == (row['model_food_id'] == row['oracle_optimal_food_id'])
        assert row['realized_regret'] >= 0
