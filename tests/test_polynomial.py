"""Opt-in basis: biological isolation, functional effect, and checkpoint parity."""
import pytest
from digest.polynomial import QuadraticExposureBasis,QuadraticRiskModel,PREFIX
from digest.synthetic.foods import food_library,food_graph
from digest.schemas import PatientObservation,PatientTrajectory,SymptomState
from digest.model import PatientParameters,JointSymptomRiskModel

def training():
    return [PatientTrajectory('p',[PatientObservation(i,f,SymptomState({'pain':.3},{'fatigue':.4}))
                                    for i,f in enumerate(food_library())])]

def test_basis_preserves_biology_and_inputs():
    train=training();graph=food_graph();basis=QuadraticExposureBasis.fit(train,graph.compound_to_family)
    for food in food_library():
        expanded=basis.food(food)
        assert graph.family_exposures(food)==basis.graph(graph).family_exposures(expanded)
        for c,center in basis.centers.items():
            assert expanded.compounds[PREFIX+c]==((food.compounds[c]-center)/basis.scales[c])**2
    assert not any(c.startswith(PREFIX) for c in train[0].observations[0].food.compounds)

def test_no_double_expansion():
    basis=QuadraticExposureBasis.fit(training(),food_graph().compound_to_family)
    with pytest.raises(ValueError):basis.food(basis.food(food_library()[0]))

def test_direct_quadratic_effect_and_checkpoint_reload(tmp_path):
    train=training();graph=food_graph();basis=QuadraticExposureBasis.fit(train,graph.compound_to_family)
    kg=basis.graph(graph);expanded=[basis.trajectory(t) for t in train]
    parameters=PatientParameters.from_population(expanded,kg);basis.zero_initial_coefficients(parameters)
    parameters.alpha_gi['pain'][PREFIX+'synthetic_c1']=.7
    wrapper=QuadraticRiskModel(JointSymptomRiskModel(kg,parameters),basis)
    initial=train[0].observations[0]
    risk=wrapper.rollout_do_risk([food_library()[1]],initial.symptoms,history=[initial])
    wrapper.save(tmp_path)
    assert QuadraticRiskModel.load(tmp_path).rollout_do_risk([food_library()[1]],initial.symptoms,history=[initial])==risk
    parameters.alpha_gi['pain'][PREFIX+'synthetic_c1']=0.
    other=wrapper.rollout_do_risk([food_library()[1]],initial.symptoms,history=[initial])
    assert abs(other[0].gi['pain']-risk[0].gi['pain'])>1e-5

def test_zero_quadratic_coefficients_recover_original_prediction():
    train=training();graph=food_graph();basis=QuadraticExposureBasis.fit(train,graph.compound_to_family)
    original=JointSymptomRiskModel(graph,PatientParameters.from_population(train,graph))
    kg=basis.graph(graph)
    parameters=PatientParameters.from_population([basis.trajectory(t) for t in train],kg)
    basis.zero_initial_coefficients(parameters)
    expanded=QuadraticRiskModel(JointSymptomRiskModel(kg,parameters),basis)
    initial=train[0].observations[0]
    for food in food_library():
        assert original.rollout_do_risk([food],initial.symptoms,history=[initial])==expanded.rollout_do_risk([food],initial.symptoms,history=[initial])
