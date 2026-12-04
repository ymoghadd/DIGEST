from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

from .model import JointSymptomRiskModel
from .schemas import ContextFeatures, FoodItem, RiskVector, SymptomState


@dataclass(slots=True, frozen=True)
class InterventionalEstimate:
    """Model-based estimate under an explicit food intervention."""

    food_id: str
    risk: RiskVector
    gi_total: float
    mh_total: float
    identified: bool
    estimand: str
    adjustment_set: tuple[str, ...]


@dataclass(slots=True, frozen=True)
class CausalEdge:
    parent: str
    child: str
    weight: float = 1.0
    semantics: str = "direct"


@dataclass(slots=True, frozen=True)
class CausalQuery:
    treatment: str
    outcome: str
    conditioned_on: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class IdentifiedEstimand:
    identified: bool
    treatment: str
    outcome: str
    adjustment_set: tuple[str, ...]
    estimand: str
    reason: str = ""


@dataclass(slots=True)
class SymbolicSCM:
    observed_nodes: set[str]
    edges: list[CausalEdge]
    latent_nodes: set[str] | None = None

    def __post_init__(self) -> None:
        self.latent_nodes = set(self.latent_nodes or set())
        self.observed_nodes = set(self.observed_nodes)

    @property
    def nodes(self) -> set[str]:
        return self.observed_nodes | set(self.latent_nodes or set())

    def parents(self, node: str) -> set[str]:
        return {edge.parent for edge in self.edges if edge.child == node}

    def children(self, node: str) -> set[str]:
        return {edge.child for edge in self.edges if edge.parent == node}

    def descendants(self, node: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.children(node))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.children(current) - seen)
        return seen

    def ancestors(self, node: str) -> set[str]:
        seen: set[str] = set()
        stack = list(self.parents(node))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self.parents(current) - seen)
        return seen

    def descendants_of_set(self, nodes: set[str]) -> set[str]:
        descendants: set[str] = set()
        for node in nodes:
            descendants.update(self.descendants(node))
        return descendants

    def _adjacent(self, node: str) -> set[str]:
        adjacent: set[str] = set()
        for edge in self.edges:
            if edge.parent == node:
                adjacent.add(edge.child)
            elif edge.child == node:
                adjacent.add(edge.parent)
        return adjacent

    def _has_arrow(self, source: str, target: str) -> bool:
        return any(edge.parent == source and edge.child == target for edge in self.edges)

    def _is_collider(self, left: str, middle: str, right: str) -> bool:
        return self._has_arrow(left, middle) and self._has_arrow(right, middle)

    def _ancestor_closure(self, nodes: set[str]) -> set[str]:
        closure = set(nodes)
        frontier = list(nodes)
        while frontier:
            node = frontier.pop()
            for parent in self.parents(node):
                if parent not in closure:
                    closure.add(parent)
                    frontier.append(parent)
        return closure

    def _simple_paths(self, start: str, end: str, allowed: set[str]) -> list[list[str]]:
        paths: list[list[str]] = []

        def dfs(current: str, target: str, visited: set[str], path: list[str]) -> None:
            if current == target:
                paths.append(list(path))
                return
            for neighbor in sorted(self._adjacent(current)):
                if neighbor in visited or neighbor not in allowed:
                    continue
                visited.add(neighbor)
                path.append(neighbor)
                dfs(neighbor, target, visited, path)
                path.pop()
                visited.remove(neighbor)

        dfs(start, end, {start}, [start])
        return paths

    def _path_active(self, path: list[str], conditioned: set[str]) -> bool:
        conditioned_descendants = self.descendants_of_set(conditioned)
        for index in range(1, len(path) - 1):
            left = path[index - 1]
            middle = path[index]
            right = path[index + 1]
            collider = self._is_collider(left, middle, right)
            if collider:
                if middle not in conditioned and middle not in conditioned_descendants:
                    return False
            else:
                if middle in conditioned:
                    return False
        return True

    def valid_backdoor_adjustment(self, treatment: str, outcome: str, adjustment_set: set[str]) -> bool:
        if adjustment_set & self.descendants(treatment):
            return False
        allowed = self._ancestor_closure({treatment, outcome, *adjustment_set})
        for path in self._simple_paths(treatment, outcome, allowed):
            if len(path) < 2:
                continue
            first_neighbor = path[1]
            if not self._has_arrow(first_neighbor, treatment):
                continue
            if self._path_active(path, adjustment_set):
                return False
        return True

    def identify_backdoor(self, treatment: str, outcome: str) -> IdentifiedEstimand:
        candidate_nodes = sorted(
            (
                self.observed_nodes
                - {treatment, outcome}
                - self.descendants(treatment)
                - {node for node in self.nodes if node in (self.latent_nodes or set())}
            )
        )
        for size in range(len(candidate_nodes) + 1):
            for subset in combinations(candidate_nodes, size):
                adjustment = set(subset)
                if not self.valid_backdoor_adjustment(treatment, outcome, adjustment):
                    continue
                if adjustment:
                    symbols = ", ".join(sorted(adjustment))
                    estimand = f"sum_{{{symbols}}} P({outcome} | {treatment}, {symbols}) P({symbols})"
                else:
                    estimand = f"P({outcome} | {treatment})"
                return IdentifiedEstimand(
                    identified=True,
                    treatment=treatment,
                    outcome=outcome,
                    adjustment_set=tuple(sorted(adjustment)),
                    estimand=estimand,
                    reason="Backdoor criterion satisfied.",
                )
        return IdentifiedEstimand(
            identified=False,
            treatment=treatment,
            outcome=outcome,
            adjustment_set=(),
            estimand="",
            reason="No observed adjustment set satisfied the backdoor criterion.",
        )

    @classmethod
    def from_joint_model(
        cls,
        model: JointSymptomRiskModel,
        *,
        threshold: float = 1e-6,
    ) -> "SymbolicSCM":
        observed_nodes: set[str] = {"F_t"}
        edges: list[CausalEdge] = []

        family_nodes: set[str] = set()
        pathway_nodes: set[str] = set()
        for compound, weights in model.parameters.compound_family_weights.items():
            compound_node = f"C::{compound}_t"
            observed_nodes.add(compound_node)
            edges.append(CausalEdge("F_t", compound_node, semantics="food_to_compound"))
            for family, weight in weights.items():
                if abs(weight) <= threshold:
                    continue
                family_node = f"G::{family}_t"
                observed_nodes.add(family_node)
                family_nodes.add(family_node)
                edges.append(CausalEdge(compound_node, family_node, weight=weight, semantics="compound_to_family"))

        for family_node in family_nodes:
            family = family_node.removeprefix("G::").removesuffix("_t")
            for pathway, weight in model.knowledge_graph.family_to_pathway.get(family, {}).items():
                if abs(weight) <= threshold:
                    continue
                pathway_node = f"P::{pathway}_t"
                observed_nodes.add(pathway_node)
                pathway_nodes.add(pathway_node)
                edges.append(CausalEdge(family_node, pathway_node, weight=weight, semantics="family_to_pathway"))

        for context_name in sorted(
            {
                name
                for weights in list(model.parameters.delta_gi.values()) + list(model.parameters.delta_mh.values())
                for name, value in weights.items()
                if abs(value) > threshold
            }
        ):
            context_node = f"X::{context_name}_t"
            observed_nodes.add(context_node)
            edges.append(CausalEdge(context_node, "F_t", semantics="history_to_treatment"))

        for symptom in model.parameters.gi_symptoms:
            prev_node = f"GI::{symptom}_t-1"
            current_node = f"GI::{symptom}_t"
            observed_nodes.update({prev_node, current_node})
            edges.append(CausalEdge(prev_node, "F_t", semantics="history_to_treatment"))
            for family, value in model.parameters.beta_gi.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"G::{family}_t", current_node, weight=value, semantics="family_to_gi"))
            for pathway_node in pathway_nodes:
                pathway = pathway_node.removeprefix("P::").removesuffix("_t")
                support = model.knowledge_graph.pathway_to_domain.get(pathway, {}).get("gi", 0.0)
                if abs(support) > threshold:
                    edges.append(CausalEdge(pathway_node, current_node, weight=support, semantics="pathway_to_gi"))
            for source, value in model.parameters.gamma.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"GI::{source}_t-1", current_node, weight=value, semantics="gi_temporal"))
            for source, value in model.parameters.psi.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"MH::{source}_t-1", current_node, weight=value, semantics="mh_to_gi"))
            for context_name, value in model.parameters.delta_gi.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"X::{context_name}_t", current_node, weight=value, semantics="context_to_gi"))

        for symptom in model.parameters.mh_symptoms:
            prev_node = f"MH::{symptom}_t-1"
            current_node = f"MH::{symptom}_t"
            observed_nodes.update({prev_node, current_node})
            edges.append(CausalEdge(prev_node, "F_t", semantics="history_to_treatment"))
            for family, value in model.parameters.beta_mh.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"G::{family}_t", current_node, weight=value, semantics="family_to_mh"))
            for pathway_node in pathway_nodes:
                pathway = pathway_node.removeprefix("P::").removesuffix("_t")
                support = model.knowledge_graph.pathway_to_domain.get(pathway, {}).get("mh", 0.0)
                if abs(support) > threshold:
                    edges.append(CausalEdge(pathway_node, current_node, weight=support, semantics="pathway_to_mh"))
            for source, value in model.parameters.lambda_mh.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"MH::{source}_t-1", current_node, weight=value, semantics="mh_temporal"))
            for source, value in model.parameters.rho.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"GI::{source}_t-1", current_node, weight=value, semantics="gi_to_mh"))
            for context_name, value in model.parameters.delta_mh.get(symptom, {}).items():
                if abs(value) > threshold:
                    edges.append(CausalEdge(f"X::{context_name}_t", current_node, weight=value, semantics="context_to_mh"))

        deduped: dict[tuple[str, str, str], CausalEdge] = {}
        for edge in edges:
            deduped[(edge.parent, edge.child, edge.semantics)] = edge
        return cls(observed_nodes=observed_nodes, edges=list(deduped.values()))


@dataclass(slots=True, frozen=True)
class SensitivityResult:
    """Rosenbaum-style sensitivity summary for paired observational effects."""

    gamma: float
    upper_tail_p_value: float
    favorable_pairs: int
    unfavorable_pairs: int


def estimate_interventional_risk(
    model: JointSymptomRiskModel,
    food: FoodItem,
    previous_symptoms: SymptomState,
    context: ContextFeatures | None = None,
) -> InterventionalEstimate:
    risk = model.estimate_do_risk(food, previous_symptoms, context)
    gi_total, mh_total = risk.aggregate()
    adjustment_set = tuple(
        list(sorted(previous_symptoms.gi))
        + list(sorted(previous_symptoms.mh))
        + (list(sorted(context.values)) if context is not None else [])
    )
    return InterventionalEstimate(
        food_id=food.food_id,
        risk=risk,
        gi_total=gi_total,
        mh_total=mh_total,
        identified=True,
        estimand="P(S_{t+1} | do(F_t=f), H_t, X_t) via one-step g-formula",
        adjustment_set=adjustment_set,
    )


def estimate_family_counterfactuals(
    model: JointSymptomRiskModel,
    food: FoodItem,
    previous_symptoms: SymptomState,
    context: ContextFeatures | None = None,
) -> dict[str, tuple[float, float]]:
    return model.estimate_family_contributions(food, previous_symptoms, context)


def r_sensitivity_analysis(
    pair_differences: list[float],
    gamma_values: list[float] | None = None,
) -> list[SensitivityResult]:
    values = gamma_values or [1.0, 1.25, 1.5, 2.0, 3.0]
    non_zero = [value for value in pair_differences if value != 0]
    favorable = sum(1 for value in non_zero if value > 0)
    unfavorable = sum(1 for value in non_zero if value < 0)
    total = favorable + unfavorable
    if total == 0:
        return [SensitivityResult(gamma=value, upper_tail_p_value=1.0, favorable_pairs=0, unfavorable_pairs=0) for value in values]

    results: list[SensitivityResult] = []
    for gamma in values:
        success_probability = gamma / (1.0 + gamma)
        tail = 0.0
        for wins in range(favorable, total + 1):
            tail += comb(total, wins) * (success_probability**wins) * ((1.0 - success_probability) ** (total - wins))
        results.append(
            SensitivityResult(
                gamma=gamma,
                upper_tail_p_value=min(max(tail, 0.0), 1.0),
                favorable_pairs=favorable,
                unfavorable_pairs=unfavorable,
            )
        )
    return results
