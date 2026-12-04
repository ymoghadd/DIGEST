"""Opt-in, inspectable quadratic exposure basis for native DIGEST training.

Only direct exposure coefficients see the added basis columns. Polynomial
columns have no family/pathway edges and are explicitly mathematical features,
not new biological compounds. Existing models and defaults are unchanged.
"""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import numpy as np

from .knowledge_graph import MechanisticKnowledgeGraph
from .schemas import FoodItem,PatientTrajectory

PREFIX='__quadratic_basis__:'


@dataclass(frozen=True)
class QuadraticExposureBasis:
    centers: dict[str,float]
    scales: dict[str,float]

    @classmethod
    def fit(cls,trajectories,compounds):
        """Fit solely on observed foods from the supplied training patients."""
        compounds=sorted(compounds)
        if any(c.startswith(PREFIX) for c in compounds):raise ValueError('Already expanded basis')
        observations=[o for t in trajectories for o in t.observations[1:]]
        if not observations:raise ValueError('Training transitions are required')
        x=np.array([[o.food.compounds.get(c,0.) for c in compounds] for o in observations])
        if not np.isfinite(x).all():raise ValueError('Exposure values must be finite')
        centers=x.mean(0)
        scales=np.maximum(np.abs(x-centers).max(0),1e-8)
        return cls(dict(zip(compounds,map(float,centers))),dict(zip(compounds,map(float,scales))))

    def food(self,food:FoodItem):
        if any(c.startswith(PREFIX) for c in food.compounds):raise ValueError('Already expanded food')
        values=dict(food.compounds)
        for compound,center in self.centers.items():
            dose=values.get(compound,0.)
            if not np.isfinite(dose):raise ValueError('Exposure values must be finite')
            values[PREFIX+compound]=((dose-center)/self.scales[compound])**2
        return replace(food,compounds=values)

    def trajectory(self,trajectory:PatientTrajectory):
        return replace(trajectory,observations=[replace(o,food=self.food(o.food)) for o in trajectory.observations])

    def graph(self,graph):
        if any(c.startswith(PREFIX) for c in graph.compound_to_family):raise ValueError('Already expanded graph')
        return MechanisticKnowledgeGraph(
            compound_to_family={**{c:dict(v) for c,v in graph.compound_to_family.items()},
                                **{PREFIX+c:{} for c in self.centers}},
            compound_aliases=dict(graph.compound_aliases),
            family_to_pathway={k:dict(v) for k,v in graph.family_to_pathway.items()},
            pathway_to_domain={k:dict(v) for k,v in graph.pathway_to_domain.items()})

    def zero_initial_coefficients(self,parameters):
        """Shrink new direct coefficients toward zero, not correlation priors."""
        for field in ('alpha_gi','alpha_mh'):
            for coefficients in getattr(parameters,field).values():
                for c in self.centers:coefficients[PREFIX+c]=0.
        for field in ('alpha_gi_burden','alpha_mh_burden'):
            for c in self.centers:getattr(parameters,field)[PREFIX+c]=0.

    def save(self,path):
        Path(path).write_text(json.dumps({'version':'quadratic_exposure_v1','centers':self.centers,
                                        'scales':self.scales,'feature_prefix':PREFIX},indent=2)+'\n')

    @classmethod
    def load(cls,path):
        values=json.loads(Path(path).read_text())
        if values['version']!='quadratic_exposure_v1':raise ValueError('Unsupported polynomial basis')
        return cls(values['centers'],values['scales'])


class QuadraticRiskModel:
    """Prediction and serialization wrapper for the explicit exposure basis."""
    def __init__(self,model,basis):
        self.model=model
        self.basis=basis

    def __getattr__(self,name):
        return getattr(self.model,name)

    def rollout_do_risk(self,foods,previous_symptoms,context=None,history=None):
        transformed=[replace(o,food=self.basis.food(o.food)) for o in (history or [])]
        return self.model.rollout_do_risk([self.basis.food(f) for f in foods],previous_symptoms,context,history=transformed)

    def save(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        self.model.save(directory/'model.json');self.basis.save(directory/'quadratic_basis.json')

    @classmethod
    def load(cls,directory):
        from .model import JointSymptomRiskModel
        directory=Path(directory)
        return cls(JointSymptomRiskModel.load(directory/'model.json'),QuadraticExposureBasis.load(directory/'quadratic_basis.json'))
