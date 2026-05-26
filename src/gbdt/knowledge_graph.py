from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .schemas import FoodItem

DEFAULT_FAMILY_TO_PATHWAY: dict[str, dict[str, float]] = {
    # Strong evidence: FODMAPs are poorly absorbed fermentable carbohydrates
    # linked to osmotic effects, gas production, distension, and IBS symptoms.
    "fodmap": {
        "osmotic_load": 1.0,
        "fermentation_pressure": 0.9,
        "gut_brain_signal": 0.2,
    },

    # Prebiotic fibers are strongly linked to microbial fermentation and SCFA production.
    # Anti-inflammatory and gut-brain effects are supported but more context-dependent.
    "prebiotic_fiber": {
        "scfa_production": 1.0,
        "anti_inflammatory": 0.4,
        "gut_brain_signal": 0.5,
        "fermentation_pressure": 0.3,
    },

    # Omega-3 has strong anti-inflammatory support and moderate evidence for HPA/gut-brain modulation.
    "omega3": {
        "anti_inflammatory": 1.0,
        "hpa_axis_regulation": 0.5,
        "gut_brain_signal": 0.4,
    },

    # Polyphenols have antioxidant/anti-inflammatory and microbiota-mediated gut-brain effects,
    # but compound-specific bioavailability varies.
    "polyphenol": {
        "anti_inflammatory": 0.7,
        "gut_brain_signal": 0.4,
    },

    # Tryptophan is central to serotonin/kynurenine metabolism and microbiota-gut-brain signaling,
    # but dietary tryptophan is not a direct deterministic serotonin input.
    "tryptophan_related": {
        "serotonin_synthesis": 0.8,
        "gut_brain_signal": 0.5,
    },

    # Capsaicinoids directly activate TRPV1-related sensory pathways.
    "capsaicinoid": {
        "visceral_stimulation": 1.0,
        "gut_brain_signal": 0.3,
    },

    # SCFAs are direct microbiota-derived signaling metabolites.
    "scfa": {
        "gut_brain_signal": 0.8,
        "anti_inflammatory": 0.5,
    },

    # High-fat meals are commonly reported GI symptom triggers,
    # especially in IBS/DGBI contexts.
    "high_fat_load": {
        "visceral_stimulation": 0.8,
        "gut_brain_signal": 0.2,
    },

    # Refined carbohydrates are not equivalent to FODMAPs.
    # Assign weaker osmotic/fermentation priors unless specific sugars/polyols are known.
    "refined_carbohydrate": {
        "osmotic_load": 0.3,
        "fermentation_pressure": 0.2,
        "gut_brain_signal": 0.1,
    },

    # Starch is only weakly fermentable unless resistant starch is known.
    "starch_load": {
        "fermentation_pressure": 0.2,
        "gut_brain_signal": 0.1,
    },

    # Animal lipid is a coarse proxy, not a direct mechanism.
    "animal_lipid": {
        "visceral_stimulation": 0.2,
    },

    # Caffeine/coffee can stimulate colonic motor activity and is commonly reported as a trigger.
    "stimulant": {
        "visceral_stimulation": 0.6,
        "gut_brain_signal": 0.3,
    },

    # Alcohol is commonly reported as a GI symptom trigger;
    # gut-brain contribution is plausible but nonspecific.
    "alcohol": {
        "visceral_stimulation": 0.6,
        "gut_brain_signal": 0.3,
    },

    # Sodium has weak direct support as a GI visceral-stimulation mechanism.
    "high_sodium": {
        "visceral_stimulation": 0.1,
    },

    # Hydration is better represented as its own pathway rather than anti-inflammatory.
    "hydration": {
        "hydration_status": 1.0,
    },

    # kcal/energy density is a weak proxy for meal/postprandial load.
    "energy_density": {
        "postprandial_load": 0.4,
        "visceral_stimulation": 0.2,
    },
}

NUTRIENT_FAMILY_MAP: dict[str, dict[str, float]] = {
    # General fiber is not always prebiotic fiber, so do not assign 1.0 unless subtype is known.
    "fiber": {
        "prebiotic_fiber": 0.7,
    },

    # Explicit omega-3 variables deserve full omega-3 mapping.
    "omega_3": {
        "omega3": 1.0,
    },
    "epa": {
        "omega3": 1.0,
    },
    "dha": {
        "omega3": 1.0,
    },
    "ala": {
        "omega3": 0.8,
    },

    # Generic PUFA includes omega-3 and omega-6, so it is only a weak omega-3 proxy.
    "polyunsaturated_fat": {
        "omega3": 0.25,
    },

    # MUFA contributes weakly to fat load but is not inherently a trigger.
    "monounsaturated_fat": {
        "high_fat_load": 0.15,
    },

    "total_fat": {
        "high_fat_load": 1.0,
    },

    "saturated_fat": {
        "high_fat_load": 0.9,
        "animal_lipid": 0.4,
    },

    # Total sugar is not automatically FODMAP.
    "sugar": {
        "refined_carbohydrate": 1.0,
        "fodmap": 0.15,
    },

    # Specific poorly absorbed sugars/polyols get stronger FODMAP priors.
    "fructose": {
        "fodmap": 0.8,
        "refined_carbohydrate": 0.4,
    },
    "lactose": {
        "fodmap": 0.8,
    },
    "sorbitol": {
        "fodmap": 1.0,
    },
    "mannitol": {
        "fodmap": 1.0,
    },
    "polyol": {
        "fodmap": 1.0,
    },

    "carbohydrate": {
        "starch_load": 0.5,
        "refined_carbohydrate": 0.2,
    },

    # Protein is a weak proxy for animal-source intake unless source is known.
    "protein": {
        "animal_lipid": 0.05,
    },

    # Cholesterol is a better animal-source proxy than protein but still indirect.
    "cholesterol": {
        "animal_lipid": 0.5,
    },

    "sodium": {
        "high_sodium": 1.0,
    },

    "caffeine": {
        "stimulant": 1.0,
    },

    "alcohol": {
        "alcohol": 1.0,
    },

    "water": {
        "hydration": 1.0,
    },

    "kcal": {
        "energy_density": 0.3,
    },
}


def _normalize_text(value: str) -> str:
    lowered = value.lower().replace("-", " ")
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(lowered.split())


def _tokenize_text(value: str) -> set[str]:
    normalized = _normalize_text(value)
    return set(normalized.split()) if normalized else set()


def _contains_phrase(phrases: tuple[str, ...], values: tuple[str, ...]) -> bool:
    normalized_values = tuple(_normalize_text(value) for value in values if value)
    return any(phrase in value for phrase in phrases for value in normalized_values)


def _contains_token(tokens: set[str], values: tuple[str, ...]) -> bool:
    return any(_tokenize_text(value) & tokens for value in values if value)


def infer_family_weights(
    *,
    aliases: tuple[str, ...] = (),
    taxonomy: tuple[str, ...] = (),
) -> dict[str, float]:
    weights: dict[str, float] = {}
    alias_values = tuple(value for value in aliases if value)
    taxonomy_values = tuple(value for value in taxonomy if value)
    all_values = alias_values + taxonomy_values
    exact_aliases = {_normalize_text(value) for value in alias_values if value}

    if (
        _contains_phrase(("omega 3", "omega3", "docosahexaenoic acid", "eicosapentaenoic acid"), alias_values)
        or _contains_token({"epa", "dha"}, alias_values)
    ):
        weights["omega3"] = 1.0
    if _contains_token({"fiber", "fibre", "pectin", "inulin", "oligosaccharide", "oligosaccharides"}, all_values):
        weights["prebiotic_fiber"] = 1.0
    if _contains_token(
        {"lactose", "fructose", "fructan", "fructans", "galactan", "galactans", "polyol", "polyols", "sorbitol", "mannitol"},
        alias_values,
    ):
        weights["fodmap"] = 1.0
    if exact_aliases & {
        "short chain fatty acid",
        "short chain fatty acids",
        "acetic acid",
        "propionic acid",
        "butyric acid",
        "acetate",
        "propionate",
        "butyrate",
    }:
        weights["scfa"] = 1.0
    if _contains_token({"tryptophan", "kynurenine", "serotonin"}, alias_values):
        weights["tryptophan_related"] = 1.0
    if _contains_token({"capsaicin", "capsaicinoid", "capsaicinoids"}, alias_values):
        weights["capsaicinoid"] = 1.0
    if _contains_token({"flavonoid", "flavonoids", "polyphenol", "polyphenols", "phenylpropanoid", "phenylpropanoids"}, all_values):
        weights["polyphenol"] = 1.0
    return weights


@dataclass(slots=True)
class MechanisticKnowledgeGraph:
    """
    Lightweight mechanistic graph:
    food compounds -> compound families -> gut-brain pathways.
    """

    compound_to_family: dict[str, dict[str, float]] = field(default_factory=dict)
    compound_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    family_to_pathway: dict[str, dict[str, float]] = field(default_factory=dict)
    pathway_to_domain: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "osmotic_load": {"gi": 1.0, "mh": 0.1},
            "fermentation_pressure": {"gi": 0.9, "mh": 0.2},
            "visceral_stimulation": {"gi": 0.8, "mh": 0.2},
            "anti_inflammatory": {"gi": -0.4, "mh": -0.4},
            "scfa_production": {"gi": -0.2, "mh": -0.3},
            "serotonin_synthesis": {"gi": -0.1, "mh": -0.6},
            "hpa_axis_regulation": {"gi": -0.2, "mh": -0.5},
            "gut_brain_signal": {"gi": 0.2, "mh": 0.4},
        }
    )

    def family_exposures(
        self,
        food: FoodItem,
        remove_families: set[str] | None = None,
    ) -> dict[str, float]:
        blocked = remove_families or set()
        families: dict[str, float] = {}
        for compound_id, amount in food.compounds.items():
            weights = self.prior_family_weights(compound_id)
            for family_id, weight in weights.items():
                if family_id in blocked:
                    continue
                families[family_id] = families.get(family_id, 0.0) + amount * weight
        return families

    def prior_family_weights(self, compound_id: str) -> dict[str, float]:
        weights = self.compound_to_family.get(compound_id, {})
        if weights:
            return weights
        return NUTRIENT_FAMILY_MAP.get(compound_id, {})

    def pathway_activations(self, food: FoodItem, remove_families: set[str] | None = None) -> dict[str, float]:
        return self.pathway_activations_from_families(self.family_exposures(food, remove_families=remove_families))

    def pathway_activations_from_families(self, family_exposures: dict[str, float]) -> dict[str, float]:
        activations: dict[str, float] = {}
        for family_id, exposure in family_exposures.items():
            weights = self.family_to_pathway.get(family_id, {})
            for pathway_id, weight in weights.items():
                activations[pathway_id] = activations.get(pathway_id, 0.0) + exposure * weight
        return activations

    def domain_support_from_pathways(self, pathway_activations: dict[str, float]) -> dict[str, float]:
        support = {"gi": 0.0, "mh": 0.0}
        for pathway_id, activation in pathway_activations.items():
            weights = self.pathway_to_domain.get(pathway_id, {})
            support["gi"] += activation * weights.get("gi", 0.0)
            support["mh"] += activation * weights.get("mh", 0.0)
        return support

    def top_families(self, food: FoodItem, limit: int = 3) -> list[tuple[str, float]]:
        return sorted(
            self.family_exposures(food).items(),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]

    def top_pathways(self, food: FoodItem, limit: int = 3) -> list[tuple[str, float]]:
        return sorted(
            self.pathway_activations(food).items(),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]

    def enrich_from_foodatlas_entities(self, foodatlas_root: str | Path) -> "MechanisticKnowledgeGraph":
        from .data_sources import _parse_list_literal, load_foodatlas_tables

        tables = load_foodatlas_tables(foodatlas_root)
        chemical_entities = {
            row["foodatlas_id"]: row
            for row in tables["entities"]
            if row.get("entity_type") == "chemical"
        }
        chemical_groups = {row["foodatlas_id"]: row for row in tables["chemical_groups"]}
        lookup_by_name: dict[str, set[str]] = defaultdict(set)
        for row in tables["lookup_table_chemical"]:
            normalized = _normalize_text(str(row.get("name", "") or ""))
            if not normalized:
                continue
            for entity_id in _parse_list_literal(row.get("foodatlas_id", "")):
                lookup_by_name[normalized].add(str(entity_id))

        for compound_id, aliases in self.compound_aliases.items():
            matched_ids: set[str] = set()
            for alias in aliases:
                matched_ids.update(lookup_by_name.get(_normalize_text(alias), set()))
            if not matched_ids:
                continue
            weights: dict[str, float] = {}
            for entity_id in matched_ids:
                row = chemical_entities.get(entity_id)
                if not row:
                    continue
                groups = chemical_groups.get(entity_id, {})
                entity_aliases = (
                    str(row.get("common_name", "") or ""),
                    str(row.get("scientific_name", "") or ""),
                    *[str(item) for item in _parse_list_literal(row.get("synonyms", ""))],
                )
                taxonomy = (
                    *[str(item) for item in _parse_list_literal(groups.get("chebi", ""))],
                    *[str(item) for item in _parse_list_literal(groups.get("cdno", ""))],
                )
                for family, value in infer_family_weights(aliases=entity_aliases, taxonomy=taxonomy).items():
                    weights[family] = max(weights.get(family, 0.0), value)
            if weights:
                merged = dict(self.compound_to_family.get(compound_id, {}))
                merged.update(weights)
                self.compound_to_family[compound_id] = merged
        return self

    @classmethod
    def from_foodb_compounds(
        cls,
        foodb_root: str | Path,
        family_to_pathway: dict[str, dict[str, float]] | None = None,
        compound_limit: int | None = None,
        foodatlas_root: str | Path | None = None,
    ) -> "MechanisticKnowledgeGraph":
        root = Path(foodb_root).expanduser()
        compound_to_family: dict[str, dict[str, float]] = {}
        graph_aliases: dict[str, tuple[str, ...]] = {}
        with (root / "Compound.json").open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                public_id = str(row.get("public_id") or row.get("id"))
                aliases = tuple(
                    value
                    for value in (
                        str(row.get("name", "") or ""),
                        str(row.get("moldb_iupac", "") or ""),
                    )
                    if value
                )
                weights = infer_family_weights(
                    aliases=aliases,
                    taxonomy=(
                        str(row.get("kingdom", "") or ""),
                        str(row.get("superklass", "") or ""),
                        str(row.get("klass", "") or ""),
                        str(row.get("subklass", "") or ""),
                    ),
                )
                if not weights and row.get("klass"):
                    weights[str(row["klass"]).strip().lower().replace(" ", "_")] = 0.5
                if weights:
                    compound_to_family[public_id] = weights
                if aliases:
                    graph_aliases[public_id] = aliases
                if compound_limit is not None and index + 1 >= compound_limit:
                    break
        graph = cls(
            compound_to_family=compound_to_family,
            compound_aliases=graph_aliases,
            family_to_pathway=family_to_pathway or dict(DEFAULT_FAMILY_TO_PATHWAY),
        )
        if foodatlas_root is not None:
            graph.enrich_from_foodatlas_entities(foodatlas_root)
        return graph
