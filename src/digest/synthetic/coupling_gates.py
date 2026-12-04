"""Optional global post-hoc gates for the two learned coupling directions."""
from __future__ import annotations

from dataclasses import replace
from math import log
import numpy as np

from ..model import JointSymptomRiskModel
from .foods import food_library
from .oracle import oracle_recommendation_label


def _logit(x):
    x = min(max(float(x), 1e-6), 1 - 1e-6)
    return log(x / (1 - x))


class GlobalCouplingGates:
    """Scale GI->MH and MH->GI coupling contributions globally."""
    def __init__(self, model, gi_to_mh=1.0, mh_to_gi=1.0):
        self.model = model
        self.gi_to_mh = float(gi_to_mh)
        self.mh_to_gi = float(mh_to_gi)
        config = model.component_config
        if config.cross_domain_direction == "both":
            self._without_gi_to_mh = JointSymptomRiskModel(
                model.knowledge_graph, model.parameters,
                component_config=replace(config, cross_domain_direction="mh_to_gi"))
            self._without_mh_to_gi = JointSymptomRiskModel(
                model.knowledge_graph, model.parameters,
                component_config=replace(config, cross_domain_direction="gi_to_mh"))
        else:
            self._without_gi_to_mh = model
            self._without_mh_to_gi = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    @staticmethod
    def _blend(base, without, gate):
        from ..schemas import RiskVector
        values = {"gi": {}, "mh": {}}
        for domain in ("gi", "mh"):
            for symptom, value in getattr(base, domain).items():
                b = min(max(float(value), 1e-6), 1 - 1e-6)
                w = min(max(float(getattr(without, domain)[symptom]), 1e-6), 1 - 1e-6)
                values[domain][symptom] = 1 / (1 + np.exp(-(_logit(w) + gate * (_logit(b) - _logit(w)))))
        return RiskVector(gi=values["gi"], mh=values["mh"])

    def rollout_do_risk(self, foods, previous_symptoms, context=None, history=None):
        base = self.model.rollout_do_risk(foods, previous_symptoms, context, history=history)
        no_gi = self._without_gi_to_mh.rollout_do_risk(foods, previous_symptoms, context, history=history)
        no_mh = self._without_mh_to_gi.rollout_do_risk(foods, previous_symptoms, context, history=history)
        return [self._blend(self._blend(b, n_gi, self.gi_to_mh), n_mh, self.mh_to_gi)
                for b, n_gi, n_mh in zip(base, no_gi, no_mh)]


def fit_global_gates(dataset, train, model, regularization=0.1, grid=None):
    """Small train-only grid fit using an in-memory prediction cache.

    The cache is deliberately not written to disk: it is only a few MB for the
    synthetic benchmark and avoids rerunning temporal rollouts for every gate pair.
    """
    grid = tuple(grid or np.linspace(0.75, 1.25, 11))
    foods = food_library()
    food_ids = [food.food_id for food in foods]
    probe = GlobalCouplingGates(model, 1.0, 1.0)
    cached = []
    for trajectory in train:
        for index, record in enumerate(dataset.transitions[trajectory.patient_id], start=1):
            previous = trajectory.observations[index - 1]
            history = trajectory.observations[:index]
            label = oracle_recommendation_label(dataset.config, dataset.patients[trajectory.patient_id], record, foods, 0.5)
            base = model.rollout_do_risk(foods, previous.symptoms, previous.context, history=history)
            no_gi = probe._without_gi_to_mh.rollout_do_risk(foods, previous.symptoms, previous.context, history=history)
            no_mh = probe._without_mh_to_gi.rollout_do_risk(foods, previous.symptoms, previous.context, history=history)
            cached.append({
                "base_gi": np.asarray([sum(r.gi.values()) / max(len(r.gi), 1) for r in base]),
                "base_mh": np.asarray([sum(r.mh.values()) / max(len(r.mh), 1) for r in base]),
                "no_gi_mh": np.asarray([sum(r.mh.values()) / max(len(r.mh), 1) for r in no_gi]),
                "no_mh_gi": np.asarray([sum(r.gi.values()) / max(len(r.gi), 1) for r in no_mh]),
                "preferred": food_ids.index(label["optimal_food_id"]),
                "oracle": np.asarray([label["candidate_objectives"][f] for f in food_ids]),
            })

    def blend(base, without, gate):
        clip = lambda x: np.clip(x, 1e-6, 1 - 1e-6)
        logit_base = np.log(clip(base) / (1 - clip(base)))
        logit_without = np.log(clip(without) / (1 - clip(without)))
        z = logit_without + gate * (logit_base - logit_without)
        return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

    def loss(g1, g2):
        total = 0.0
        for ex in cached:
            predicted = 0.5 * (blend(ex["base_gi"], ex["no_mh_gi"], g2)
                               + blend(ex["base_mh"], ex["no_gi_mh"], g1))
            preferred = ex["preferred"]
            margins = [(predicted[j] - predicted[preferred], ex["oracle"][j] - ex["oracle"][preferred])
                       for j in range(len(foods)) if j != preferred]
            total += sum((a - b) ** 2 for a, b in margins) / len(margins)
            hardest = min(margins, key=lambda x: x[0])
            total += 0.5 * (hardest[0] - hardest[1]) ** 2
        return total / max(len(cached), 1) + regularization * ((g1 - 1) ** 2 + (g2 - 1) ** 2)
    best = (1.0, 1.0, loss(1.0, 1.0))
    for g1 in grid:
        for g2 in grid:
            value = loss(float(g1), float(g2))
            if value < best[2]:
                best = (float(g1), float(g2), value)
    return GlobalCouplingGates(model, best[0], best[1])
