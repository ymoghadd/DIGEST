"""Train-only hierarchical residual adapter with optional ranking supervision."""
import numpy as np

from ..schemas import RiskVector
from ..model import _latent_patient_state_values
from . import hierarchical
from .adaptation import PatientCoefficientModel, layout, logit, sigmoid
from .foods import food_library
from .oracle import oracle_recommendation_label

VERSION = "patient_hierarchical_residual_v1"


def feature_names(prior):
    names=["intercept", *[f"direct_{c}" for c in prior.get("compounds", [])],
           *[f"previous_{d}_{sym}" for d,sym in prior["heads"] for _ in [0] for d in [d]],
           *[f"context_{c}" for c in prior.get("contexts", [])]]
    # hierarchical.design uses head-major symptom x compound interactions.
    names += [f"{d}x{c}" for d,sym in prior["heads"] for c in prior.get("compounds", [])]
    return names

def residual_design(model, food, previous_symptoms, context, history, prior):
    base = hierarchical.design(food, previous_symptoms, context, prior)
    if not prior.get("state_compound_interactions"):
        return base
    state = _latent_patient_state_values(history or [])
    states = [state[k] for k in prior["state_features"]]
    doses = [food.compounds.get(c, 0.0) for c in prior["compounds"]]
    return np.r_[base, [v*d for v in states for d in doses]]

def observed_design(model, trajectory, prior):
    x, y = [], []
    for index in range(1, len(trajectory.observations)):
        previous, target = trajectory.observations[index - 1:index + 1]
        x.append(residual_design(model, target.food, previous.symptoms, previous.context,
                                 trajectory.observations[:index], prior))
        risk = model.rollout_do_risk([target.food], previous.symptoms, previous.context,
                                     history=trajectory.observations[:index])[0]
        y.append([logit(getattr(target.symptoms, domain)[symptom]) -
                  logit(getattr(risk, domain)[symptom]) for domain, symptom in prior["heads"]])
    return np.asarray(x), np.asarray(y)


def _ranking_refine_prior(model, prior, train, dataset, weight, ranking_mode="balanced",
                          margin_tau=0.01, margin_cap=0.01, hinge_weight=0.1):
    """Train-only ranking refinement, with optional hard/near-boundary pair focus."""
    if weight <= 0 or dataset is None:
        return prior
    foods = food_library(); heads = prior["heads"]
    coefficients = np.asarray(prior["coefficients"], dtype=float); anchor = coefficients.copy()
    pair_correct = {f.food_id: 0 for f in foods}; pair_total = {f.food_id: 0 for f in foods}
    gradient_abs = {f"{a.food_id}>{b.food_id}": 0.0 for a in foods for b in foods if a != b}
    for _ in range(20):
        by_food = {f.food_id: np.zeros_like(coefficients) for f in foods}; counts = {f.food_id: 0 for f in foods}
        for trajectory in train:
            records = dataset.transitions.get(trajectory.patient_id, ())
            for index, record in enumerate(records, start=1):
                if index >= len(trajectory.observations): break
                previous = trajectory.observations[index - 1]
                label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, foods)
                preferred = label["optimal_food_id"]; scores = {}; population_scores = {}; grads = {}
                for food in foods:
                    risk = model.rollout_do_risk([food], previous.symptoms, previous.context, history=trajectory.observations[:index])[0]
                    row = residual_design(model, food, previous.symptoms, previous.context, trajectory.observations[:index], prior)
                    vals=[]; base_vals=[]; dvals=[]
                    for j,(domain,symptom) in enumerate(heads):
                        base_value=getattr(risk,domain)[symptom]
                        value=sigmoid(logit(base_value)+float(row @ coefficients[:,j]))
                        base_vals.append(base_value); vals.append(value); dvals.append(value*(1-value)*row)
                    population_scores[food.food_id]=0.5*(base_vals[0]+base_vals[1])
                    scores[food.food_id]=0.5*(vals[0]+vals[1])
                    grads[food.food_id]=0.5*(dvals[0][:,None]+dvals[1][:,None])
                candidates=[]
                for food in foods:
                    if food.food_id == preferred: continue
                    pair_total[preferred] += 1
                    if scores[preferred] < scores[food.food_id]: pair_correct[preferred] += 1
                    oracle_margin=label["candidate_objectives"][food.food_id]-label["candidate_objectives"][preferred]
                    predicted_margin=scores[food.food_id]-scores[preferred]
                    population_margin=population_scores[food.food_id]-population_scores[preferred]
                    candidates.append((predicted_margin, abs(oracle_margin), food, oracle_margin, grads[food.food_id]-grads[preferred], population_margin))
                if ranking_mode in ("hard_top1", "hard_top2"):
                    k=1 if ranking_mode == "hard_top1" else 2
                    selected=sorted(candidates, key=lambda z: z[0])[:k]
                    pair_weight=1.0
                elif ranking_mode == "soft_boundary":
                    selected=candidates
                elif ranking_mode == "residual_margin":
                    selected=candidates
                else:
                    selected=candidates
                for predicted_margin, abs_oracle, food, oracle_margin, margin_grad, population_margin in selected:
                    if ranking_mode == "residual_margin":
                        target=oracle_margin-population_margin
                        current=predicted_margin-population_margin
                    else:
                        target=oracle_margin; current=predicted_margin
                    if ranking_mode == "soft_boundary":
                        pair_weight=float(np.exp(-abs_oracle/max(margin_tau,1e-8)))
                    else:
                        pair_weight=1.0
                    error=current-target
                    huber_grad=float(np.clip(error,-1.0,1.0))
                    contribution=pair_weight*huber_grad*margin_grad
                    if ranking_mode in ("hard_top1", "hard_top2", "soft_boundary"):
                        target_floor=min(abs(oracle_margin), margin_cap)
                        if predicted_margin < target_floor:
                            contribution += pair_weight*hinge_weight*(-margin_grad)
                    by_food[preferred] += contribution; counts[preferred] += 1
                    gradient_abs[f"{preferred}>{food.food_id}"] += float(np.linalg.norm(contribution))
        active=[k for k,v in counts.items() if v]
        if not active: break
        gradient=sum(by_food[k]/counts[k] for k in active)/len(active) + 0.1*(coefficients-anchor)
        coefficients -= 0.05*float(weight)*gradient
    total_gradient=sum(gradient_abs.values())
    prior=dict(prior); prior["coefficients"]=coefficients.tolist(); prior["ranking_loss_weight"]=float(weight)
    prior["ranking_mode"]=ranking_mode; prior["margin_tau"]=float(margin_tau); prior["margin_cap"]=float(margin_cap); prior["hinge_weight"]=float(hinge_weight)
    prior["pairwise_ranking_accuracy"]={k:{"correct":pair_correct[k],"count":pair_total[k],"accuracy":pair_correct[k]/pair_total[k] if pair_total[k] else None} for k in pair_total}
    prior["ranking_gradient_fraction"]={k:(v/total_gradient if total_gradient else 0.0) for k,v in gradient_abs.items()}
    return prior

def _shrinkage_diagnostics(model, train, prior):
    mean=np.asarray(prior["coefficients"],float).ravel(); cov=np.asarray(prior["coefficient_covariance"],float); noise=prior["noise_variance"]
    ratios=[]
    for t in train:
        x,y=observed_design(model,t,prior)
        if len(x):
            post,_=hierarchical.posterior(x,y,mean,cov,noise)
            mle,_=hierarchical.posterior(x,y,mean,np.eye(len(mean))*1e6,noise)
            denom=np.linalg.norm(mle-mean); ratios.append(1-np.linalg.norm(post-mean)/denom if denom>1e-12 else 1.0)
    prior["prior_to_posterior_shrinkage"]={"mean":float(np.mean(ratios)) if ratios else None,"patients":len(ratios),"definition":"1 - ||posterior-prior|| / ||unregularized-posterior-prior||"}
    return prior


def fit_prior(model, train, dataset=None, ranking_weight=0.0, ranking_mode="balanced", state_compound_interactions=False, margin_tau=0.01, margin_cap=0.01, hinge_weight=0.1):
    compounds, heads = layout(model); config=model.component_config
    if not any((config.use_compound_features, config.use_family_features, config.use_pathway_features)): compounds=[]
    prior={"adaptation_version":VERSION,"compounds":compounds,"heads":heads,
           "state_compound_interactions":bool(state_compound_interactions and config.patient_state_summaries_enabled()),
           "state_features":sorted(_latent_patient_state_values([])) if state_compound_interactions and config.patient_state_summaries_enabled() else [],
           "contexts":sorted({k for t in train for o in t.observations for k in o.context.values}),"base_prediction":"population_temporal_symptom_logits"}
    data=[observed_design(model,t,prior) for t in train if len(t.observations)>1]
    prior=hierarchical.fit_design_prior(data,prior)
    prior=_shrinkage_diagnostics(model,train,prior)
    return _ranking_refine_prior(model,prior,train,dataset,ranking_weight,ranking_mode, margin_tau=margin_tau, margin_cap=margin_cap, hinge_weight=hinge_weight)


class HierarchicalResidualModel(PatientCoefficientModel):
    def predict(self, food, previous_symptoms, context=None, history=None):
        risk=self._base_model.rollout_do_risk([food],previous_symptoms,context,history=history)[0]
        correction=residual_design(self._base_model,food,previous_symptoms,context,history,self.prior) @ self.coefficients
        values={"gi":dict(risk.gi),"mh":dict(risk.mh)}
        for (domain,symptom),value in zip(self.prior["heads"],correction): values[domain][symptom]=sigmoid(logit(getattr(risk,domain)[symptom])+float(value))
        return RiskVector(gi=values["gi"],mh=values["mh"])


def _posterior_covariance(x, prior):
    if not len(x):
        return np.asarray(prior["coefficient_covariance"])
    p=np.linalg.inv(np.asarray(prior["coefficient_covariance"]))
    gram=np.kron(x.T @ x, np.eye(len(prior["heads"])))
    return np.linalg.inv(p + gram / prior["noise_variance"])


def adapt(model,prefix,prior,diagnostic=False):
    if prior.get("adaptation_version") != VERSION: raise ValueError("Hierarchical residual adaptation requires a matching trained prior")
    x,y=observed_design(model,prefix,prior)
    coefficients,_=hierarchical.posterior(x,y,np.asarray(prior["coefficients"]).ravel(),prior["coefficient_covariance"],prior["noise_variance"])
    adapted = HierarchicalResidualModel(model,prior,coefficients.reshape(-1,len(prior["heads"])))
    if diagnostic:
        adapted.posterior_diagnostics = {
            "feature_names": feature_names(prior),
            "prior_mean": np.asarray(prior["coefficients"]).tolist(),
            "prior_variance": np.diag(np.asarray(prior["coefficient_covariance"])).reshape(-1, len(prior["heads"])).tolist(),
            "posterior_mean": coefficients.reshape(-1, len(prior["heads"])).tolist(),
            "posterior_variance": np.diag(_posterior_covariance(x, prior)).reshape(-1, len(prior["heads"])).tolist() if len(x) else np.zeros_like(coefficients).tolist(),
            "prefix_length": len(prefix.observations),
        }
    return adapted
