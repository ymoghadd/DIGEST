from __future__ import annotations

import argparse
import ast
import csv
import json
import random
import re
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from functools import lru_cache
from math import log
from pathlib import Path
import xml.etree.ElementTree as ET

from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState


def _cohort_context_flags(cohort: str) -> dict[str, float]:
    return {
        "cohort_nhanes": 1.0 if cohort == "nhanes" else 0.0,
        "cohort_ai4fooddb": 1.0 if cohort == "ai4fooddb" else 0.0,
        "cohort_ai4fooddb_temporal": 1.0 if cohort == "ai4fooddb_temporal" else 0.0,
        "cohort_ibs_multi_omics": 1.0 if cohort == "ibs_multi_omics" else 0.0,
        "cohort_flaredown": 1.0 if cohort == "flaredown" else 0.0,
    }


def _label_provenance_flags(
    *,
    gi_observed: bool,
    mh_observed: bool,
) -> dict[str, float]:
    return {
        "gi_labels_observed": 1.0 if gi_observed else 0.0,
        "gi_labels_inferred": 0.0 if gi_observed else 1.0,
        "mh_labels_observed": 1.0 if mh_observed else 0.0,
        "mh_labels_inferred": 0.0 if mh_observed else 1.0,
    }


def _missing_indicator(name: str, values: dict[str, float]) -> dict[str, float]:
    return {
        f"{name}_present": 1.0 if values else 0.0,
        f"{name}_missing": 0.0 if values else 1.0,
    }


class AccessMode(StrEnum):
    PUBLIC_DIRECT = "public_direct"
    PUBLIC_MANUAL = "public_manual"
    APPLICATION_REQUIRED = "application_required"
    CONTACT_REQUIRED = "contact_required"


@dataclass(slots=True, frozen=True)
class DatasetRecord:
    slug: str
    name: str
    category: str
    role: str
    access_mode: AccessMode
    source_url: str
    download_url: str | None = None
    api_url: str | None = None
    license: str | None = None
    notes: str = ""


@dataclass(slots=True, frozen=True)
class DatasetStageResult:
    slug: str
    destination: Path
    downloaded: bool
    message: str


PROPOSAL_DATASETS: tuple[DatasetRecord, ...] = (
    DatasetRecord(
        slug="foodatlas",
        name="FoodAtlas",
        category="knowledge_graph",
        role="Primary food -> chemical -> disease graph, including CTD, HMDB links, and ChEMBL-style chemical grounding.",
        access_mode=AccessMode.PUBLIC_MANUAL,
        source_url="https://www.foodatlas.ai/food-composition-downloads",
        license="See source site",
        notes=(
            "Use this as the proposal's consolidated knowledge-graph layer rather than "
            "treating CTD or HMDB as separate current-work datasets. The public download "
            "page exposes versioned buttons rather than a stable raw file URL that is safe "
            "to hardcode here."
        ),
    ),
    DatasetRecord(
        slug="foodb",
        name="FooDB",
        category="food_composition",
        role="Primary food composition layer covering compounds, nutrients, and most proposal-level polyphenol needs.",
        access_mode=AccessMode.PUBLIC_MANUAL,
        source_url="https://www.foodb.ca/downloads",
        license="See FooDB terms",
        notes=(
            "Use this as the consolidated composition source in the proposal, absorbing the "
            "practical role otherwise assigned to USDA FoodData Central and most of "
            "Phenol-Explorer. Bulk CSV, JSON, XML, and MySQL dumps are available from the "
            "downloads page."
        ),
    ),
    DatasetRecord(
        slug="open_food_facts",
        name="Open Food Facts",
        category="food_composition",
        role="Ingredient lists, product metadata, and nutrition labels.",
        access_mode=AccessMode.PUBLIC_DIRECT,
        source_url=(
            "https://wiki.openfoodfacts.org/index.php?mobileaction=toggle_view_desktop&title="
            "Reusing_Open_Food_Facts_Data"
        ),
        download_url="https://static.openfoodfacts.org/data/openfoodfacts-products.jsonl.gz",
        license="ODbL",
        notes="Large product dump in compressed JSONL format.",
    ),
    DatasetRecord(
        slug="foodon",
        name="FoodOn",
        category="ontology",
        role="Food ontology normalization and term mapping.",
        access_mode=AccessMode.PUBLIC_DIRECT,
        source_url="https://github.com/FoodOntology/foodon",
        download_url="http://purl.obolibrary.org/obo/foodon.owl",
        license="CC-BY-4.0",
        notes="Stable ontology release URL from the official repository.",
    ),
    DatasetRecord(
        slug="reactome",
        name="Reactome",
        category="pathways",
        role="Pathway hierarchy, reaction, and mapping files.",
        access_mode=AccessMode.PUBLIC_MANUAL,
        source_url="https://reactome.org/download-data",
        license="Creative Commons, see Reactome license",
        notes=(
            "Reactome offers many file types. Select the specific pathway, mapping, or database "
            "dump you want from the download portal."
        ),
    ),
    DatasetRecord(
        slug="nhanes_diet_bowel_health",
        name="NHANES Dietary Recall + Bowel Health",
        category="longitudinal_population",
        role="Dietary recall files plus bowel health questionnaire data.",
        access_mode=AccessMode.PUBLIC_MANUAL,
        source_url=(
            "https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?"
            "Component=Questionnaire&CycleBeginYear=2009"
        ),
        license="Publicly available government data",
        notes=(
            "Pair bowel health files such as BHQ_F.xpt with dietary files such as DR1IFF_* and "
            "DR2IFF_* from the relevant NHANES cycles."
        ),
    ),
    DatasetRecord(
        slug="uk_biobank",
        name="UK Biobank",
        category="longitudinal_population",
        role="Population prior pre-training and external validation.",
        access_mode=AccessMode.APPLICATION_REQUIRED,
        source_url="https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/",
        license="Application-controlled",
        notes=(
            "Access is restricted to eligible researchers via application and approved project "
            "setup."
        ),
    ),
    DatasetRecord(
        slug="ai4fooddb",
        name="AI4FoodDB",
        category="multimodal_longitudinal",
        role="Current-scope temporal multimodal dataset for diet, biomarkers, wearables, and GI-relevant response modeling.",
        access_mode=AccessMode.PUBLIC_DIRECT,
        source_url="https://github.com/AI4Food/AI4FoodDB",
        download_url="https://bidalab.eps.uam.es/static/AI4FoodDB/AI4FoodDB.zip",
        license="Research-only, non-commercial",
        notes=(
            "Use this in place of the contact-only EMA studies in the proposal. The current "
            "scope excludes AI4FoodDB's food-image and gut-microbiome extensions; those are "
            "future-work items rather than present infrastructure."
        ),
    ),
)

DEFAULT_FOODATLAS_ROOT = Path("~/data/foodatlas").expanduser()
DEFAULT_FOODB_ROOT = Path("~/data/foodb_2020_04_07_json").expanduser()
DEFAULT_NHANES_ROOT = Path("~/data/nhanes_diet_bowel_health").expanduser()
DEFAULT_AI4FOODDB_ROOT = Path("~/data/ai4fooddb").expanduser()
DEFAULT_FOODNEXTDB_ROOT = Path("~/data/foodnextdb/FoodNExtDB").expanduser()
DEFAULT_IBS_MULTI_OMICS_ROOT = Path("~/data/IBS_multi_omics").expanduser()
DEFAULT_FLAREDOWN_ROOT = Path("~/data/FlareDown.csv").expanduser()
DEFAULT_NHANES_FOOD_CODEBOOK = DEFAULT_NHANES_ROOT / "DRXFCD_F.xpt"

GI_SYMPTOM_COLUMNS = {
    "bowel_urgency": "BHQ070",
    "constipation": "BHQ080",
    "diarrhea": "BHQ090",
    "abnormal_stool_form": "BHQ060",
    "bowel_frequency_irregular": "BHD050",
}

MH_SYMPTOM_COLUMNS = {
    "anhedonia": "DPQ010",
    "depressed_mood": "DPQ020",
    "sleep_disturbance": "DPQ030",
    "fatigue": "DPQ040",
    "appetite_change": "DPQ050",
    "low_self_worth": "DPQ060",
    "concentration_difficulty": "DPQ070",
    "psychomotor_change": "DPQ080",
}

FLAREDOWN_GI_CONDITION_TERMS = frozenset(
    {
        "ibs",
        "irritable bowel syndrome",
        "crohn s disease",
        "crohn disease",
        "ulcerative colitis",
        "ibd",
        "gerd",
        "celiac disease",
    }
)

FLAREDOWN_GI_SYMPTOM_ALIASES = {
    "abdominal_pain": (
        "abdominal pain",
        "stomach pain",
        "stomach cramps",
    ),
    "bloating": ("bloating", "gas"),
    "constipation": ("constipation",),
    "diarrhea": ("diarrhea",),
    "nausea": ("nausea",),
}

FLAREDOWN_MH_SYMPTOM_ALIASES = {
    "anxiety": ("anxiety",),
    "depressed_mood": ("depression",),
    "fatigue": ("fatigue", "fatigue and tiredness"),
    "sleep_disturbance": ("insomnia",),
    "concentration_difficulty": ("brain fog", "difficulty concentrating"),
    "irritability": ("irritability",),
}

FLAREDOWN_FOOD_LIKE_TAGS = frozenset(
    {
        "alcohol",
        "caffeine",
        "coffee",
        "dairy",
        "gluten",
        "sugar",
        "tea",
    }
)

_FLAREDOWN_GI_ALIAS_TO_SYMPTOM = {
    alias: symptom for symptom, aliases in FLAREDOWN_GI_SYMPTOM_ALIASES.items() for alias in aliases
}
_FLAREDOWN_MH_ALIAS_TO_SYMPTOM = {
    alias: symptom for symptom, aliases in FLAREDOWN_MH_SYMPTOM_ALIASES.items() for alias in aliases
}

FOOD_TEXT_STOPWORDS = {
    "and",
    "or",
    "with",
    "without",
    "nfs",
    "ns",
    "as",
    "to",
    "from",
    "food",
    "product",
    "products",
    "fluid",
    "form",
    "forms",
    "raw",
    "cooked",
    "dry",
    "fresh",
    "plain",
    "regular",
    "style",
    "type",
}


def list_datasets() -> list[DatasetRecord]:
    return list(PROPOSAL_DATASETS)


def get_dataset(slug: str) -> DatasetRecord:
    for record in PROPOSAL_DATASETS:
        if record.slug == slug:
            return record
    raise KeyError(f"Unknown dataset slug: {slug}")


def public_downloadable_datasets() -> list[DatasetRecord]:
    return [d for d in PROPOSAL_DATASETS if d.access_mode == AccessMode.PUBLIC_DIRECT]


def write_catalog_json(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{**asdict(record), "access_mode": record.access_mode.value} for record in PROPOSAL_DATASETS]
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return output_path


def render_download_guide(slug: str) -> str:
    record = get_dataset(slug)
    lines = [
        f"{record.name} [{record.slug}]",
        f"Category: {record.category}",
        f"Role: {record.role}",
        f"Access mode: {record.access_mode.value}",
        f"Source: {record.source_url}",
    ]
    if record.download_url:
        lines.append(f"Direct download: {record.download_url}")
    if record.api_url:
        lines.append(f"API: {record.api_url}")
    if record.license:
        lines.append(f"License: {record.license}")
    if record.notes:
        lines.append(f"Notes: {record.notes}")
    return "\n".join(lines)


def download_dataset(slug: str, destination_dir: str | Path) -> Path:
    record = get_dataset(slug)
    if record.access_mode != AccessMode.PUBLIC_DIRECT or not record.download_url:
        raise ValueError(
            f"{slug} is not configured for automatic download. "
            "Use render_download_guide() for manual instructions."
        )

    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    filename = record.download_url.rstrip("/").split("/")[-1]
    output_path = destination / filename
    urllib.request.urlretrieve(record.download_url, output_path)
    return output_path


def default_data_root() -> Path:
    return Path("~/data").expanduser()


def write_dataset_guide(slug: str, destination_dir: str | Path) -> Path:
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    guide_path = destination / "README.txt"
    guide_path.write_text(render_download_guide(slug) + "\n", encoding="utf-8")
    return guide_path


def stage_dataset(slug: str, root_dir: str | Path = "~/data") -> DatasetStageResult:
    record = get_dataset(slug)
    root = Path(root_dir).expanduser()
    destination = root / slug
    if record.access_mode == AccessMode.PUBLIC_DIRECT and record.download_url:
        downloaded_path = download_dataset(slug, destination)
        return DatasetStageResult(
            slug=slug,
            destination=downloaded_path,
            downloaded=True,
            message=f"Downloaded {record.name} to {downloaded_path}",
        )

    guide_path = write_dataset_guide(slug, destination)
    return DatasetStageResult(
        slug=slug,
        destination=guide_path,
        downloaded=False,
        message=(
            f"{record.name} requires {record.access_mode.value}; wrote instructions to "
            f"{guide_path}"
        ),
    )


def stage_all_datasets(root_dir: str | Path = "~/data") -> list[DatasetStageResult]:
    return [stage_dataset(record.slug, root_dir=root_dir) for record in PROPOSAL_DATASETS]


def _read_tsv(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        values = line.split("\t")
        rows.append(dict(zip(header, values)))
    return rows


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _safe_float(value: object, default: float = 0.0) -> float:
    if value in (None, "", "NA"):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_list_literal(value: str) -> list[object]:
    if not value:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    return parsed if isinstance(parsed, list) else []


def _safe_mean(values: list[float]) -> float:
    usable = [value for value in values if value == value]
    if not usable:
        return 0.0
    return sum(usable) / len(usable)


def _flaredown_normalize_label(value: object) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value or "").strip().casefold())
    return " ".join(normalized.split())


def _flaredown_slug(value: object) -> str:
    return _flaredown_normalize_label(value).replace(" ", "_")


def _flaredown_severity(value: object) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        score = float(text)
    except ValueError:
        return None
    if score < 0.0 or score > 4.0:
        return None
    return score / 4.0


def _flaredown_food_compounds(names: set[str]) -> dict[str, float]:
    compounds: dict[str, float] = {}
    for raw_name in sorted(names):
        name = _flaredown_normalize_label(raw_name)
        if not name:
            continue
        compounds[f"trigger_{_flaredown_slug(name)}"] = 1.0
        if "water" in name:
            compounds["water"] = compounds.get("water", 0.0) + 1.0
        if any(token in name for token in ("coffee", "tea", "caffeine", "energy drink")):
            compounds["caffeine"] = compounds.get("caffeine", 0.0) + 1.0
        if any(token in name for token in ("alcohol", "beer", "wine", "vodka", "whiskey", "liquor", "cocktail")):
            compounds["alcohol"] = compounds.get("alcohol", 0.0) + 1.0
        if any(token in name for token in ("sugar", "candy", "chocolate", "dessert", "soda")):
            compounds["sugar"] = compounds.get("sugar", 0.0) + 1.0
        if any(token in name for token in ("dairy", "milk", "cheese", "yogurt", "cream", "ice cream")):
            compounds["saturated_fat"] = compounds.get("saturated_fat", 0.0) + 0.8
        if any(token in name for token in ("gluten", "bread", "pasta", "rice", "toast", "pizza", "cereal", "starch", "oatmeal")):
            compounds["carbohydrate"] = compounds.get("carbohydrate", 0.0) + 1.0
        if any(token in name for token in ("banana", "apple", "orange", "fruit", "salad", "vegetable", "berries", "strawberries")):
            compounds["fiber"] = compounds.get("fiber", 0.0) + 0.8
        if any(token in name for token in ("chicken", "egg", "eggs", "bacon", "beef", "pork")):
            compounds["protein"] = compounds.get("protein", 0.0) + 0.8
        if any(token in name for token in ("chips", "fries", "fried", "fast food")):
            compounds["total_fat"] = compounds.get("total_fat", 0.0) + 1.0
            compounds["sodium"] = compounds.get("sodium", 0.0) + 0.3
    return compounds


def _flaredown_context_flags(tags: set[str], weather: set[str]) -> dict[str, float]:
    normalized_tags = {_flaredown_normalize_label(tag) for tag in tags}
    normalized_weather = {_flaredown_normalize_label(value) for value in weather}
    return {
        "flaredown_stress_tag": 1.0 if {"stressed", "worried", "anxious"} & normalized_tags else 0.0,
        "flaredown_good_sleep_tag": 1.0 if {"good sleep", "slept in", "woke naturally"} & normalized_tags else 0.0,
        "flaredown_bad_sleep_tag": 1.0 if {"bad sleep", "poor sleep"} & normalized_tags else 0.0,
        "flaredown_exercise_tag": 1.0 if {"walked", "exercise", "hiking", "yoga"} & normalized_tags else 0.0,
        "flaredown_period_tag": 1.0 if "period" in normalized_tags else 0.0,
        "flaredown_work_tag": 1.0 if {"went to work", "worked", "work"} & normalized_tags else 0.0,
        "flaredown_weather_logged": 1.0 if normalized_weather else 0.0,
        "flaredown_rainy_weather": 1.0 if any("rain" in value for value in normalized_weather) else 0.0,
    }


def _sort_rows_by_visit(rows: list[dict[str, str | float]]) -> list[dict[str, str | float]]:
    return sorted(rows, key=lambda row: (_safe_float(row.get("visit"), 0.0), _safe_float(row.get("period"), 0.0)))


def _earliest_row(rows: list[dict[str, str | float]]) -> dict[str, str | float]:
    return _sort_rows_by_visit(rows)[0] if rows else {}


def _latest_row(rows: list[dict[str, str | float]]) -> dict[str, str | float]:
    return _sort_rows_by_visit(rows)[-1] if rows else {}


def _parse_range_value(value: object, default: float = 0.0) -> float:
    if value in (None, "", "NA"):
        return default
    text = str(value).strip().casefold()
    if not text:
        return default
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    range_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", text)
    if range_match:
        return (float(range_match.group(1)) + float(range_match.group(2))) / 2.0
    greater_match = re.fullmatch(r">=\s*(\d+(?:\.\d+)?)", text) or re.fullmatch(r">\s*(\d+(?:\.\d+)?)", text)
    if greater_match:
        return float(greater_match.group(1)) + 1.0
    less_match = re.fullmatch(r"<=\s*(\d+(?:\.\d+)?)", text) or re.fullmatch(r"<\s*(\d+(?:\.\d+)?)", text)
    if less_match:
        return max(float(less_match.group(1)) - 1.0, 0.0)
    return default


def _bounded_score(value: object, maximum: float) -> float:
    if maximum <= 0:
        return 0.0
    return min(max(_safe_float(value, 0.0) / maximum, 0.0), 1.0)


def _defecation_rate_per_day(value: object) -> float:
    text = str(value or "").strip().casefold()
    if not text or text == "na":
        return 0.0
    known = {
        "daily": 1.0,
        "every_two": 0.5,
        "every_three": 1.0 / 3.0,
        "every_four": 0.25,
        "twice_daily": 2.0,
        "three_daily": 3.0,
        "more_than_three_daily": 4.0,
    }
    if text in known:
        return known[text]
    if "daily" in text and "three" in text:
        return 3.0
    if "daily" in text and "two" in text:
        return 2.0
    if "every" in text and "two" in text:
        return 0.5
    if "every" in text and "three" in text:
        return 1.0 / 3.0
    return _parse_range_value(text, default=0.0)


def _clip01(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _normalize_by(value: float, scale: float) -> float:
    if scale <= 0.0:
        return 0.0
    return _clip01(value / scale)


def _safe_std(values: list[float]) -> float:
    usable = [value for value in values if value == value]
    if len(usable) < 2:
        return 0.0
    mean = sum(usable) / len(usable)
    variance = sum((value - mean) ** 2 for value in usable) / (len(usable) - 1)
    return variance ** 0.5


def _date_key(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        return text[:10]


def _normalize_food_text(value: str) -> str:
    lowered = value.lower()
    lowered = lowered.replace("&", " and ")
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    return " ".join(lowered.split())


def _food_tokens(value: str) -> tuple[str, ...]:
    normalized = _normalize_food_text(value)
    return tuple(
        token
        for token in normalized.split()
        if len(token) > 1 and token not in FOOD_TEXT_STOPWORDS
    )


def _token_similarity(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    if not left or not right:
        return 0.0
    left_set = set(left)
    right_set = set(right)
    overlap = len(left_set & right_set)
    if overlap == 0:
        return 0.0
    containment = overlap / len(left_set)
    jaccard = overlap / len(left_set | right_set)
    return 0.7 * containment + 0.3 * jaccard


def load_foodatlas_tables(root_dir: str | Path = DEFAULT_FOODATLAS_ROOT) -> dict[str, list[dict[str, str]]]:
    root = Path(root_dir).expanduser()
    return {
        "entities": _read_tsv(root / "entities.tsv"),
        "triplets": _read_tsv(root / "triplets.tsv"),
        "relationships": _read_tsv(root / "relationships.tsv"),
        "chemical_groups": _read_tsv(root / "chemical_groups.tsv"),
        "metadata_contains": _read_tsv(root / "metadata_contains.tsv"),
        "metadata_diseases": _read_tsv(root / "metadata_diseases.tsv"),
        "lookup_table_food": _read_tsv(root / "lookup_table_food.tsv"),
        "lookup_table_chemical": _read_tsv(root / "lookup_table_chemical.tsv"),
    }


def load_foodatlas_food_to_chemicals(root_dir: str | Path = DEFAULT_FOODATLAS_ROOT) -> dict[str, dict[str, float]]:
    tables = load_foodatlas_tables(root_dir)
    relationships = {row["foodatlas_id"]: row["name"] for row in tables["relationships"]}
    entity_types = {row["foodatlas_id"]: row["entity_type"] for row in tables["entities"]}
    metadata_contains = {row["foodatlas_id"]: row for row in tables["metadata_contains"]}

    result: dict[str, dict[str, float]] = defaultdict(dict)
    for row in tables["triplets"]:
        if relationships.get(row["relationship_id"]) != "contains":
            continue
        head_id = row["head_id"]
        tail_id = row["tail_id"]
        if entity_types.get(head_id) != "food" or entity_types.get(tail_id) != "chemical":
            continue
        weight = 1.0
        metadata_ids = _parse_list_literal(row.get("metadata_ids", ""))
        if metadata_ids:
            metadata = metadata_contains.get(str(metadata_ids[0]))
            if metadata:
                conc = _safe_float(metadata.get("conc_value"), 0.0)
                weight = conc if conc > 0 else 1.0
        result[head_id][tail_id] = weight
    return dict(result)


@lru_cache(maxsize=1)
def _cached_foodatlas_food_metadata(root_dir_str: str) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    tables = load_foodatlas_tables(Path(root_dir_str))
    foods = [row for row in tables["entities"] if row["entity_type"] == "food"]
    names_by_id: dict[str, str] = {}
    aliases_by_id: dict[str, tuple[str, ...]] = {}
    for row in foods:
        aliases: list[str] = []
        common_name = row.get("common_name", "")
        if common_name:
            aliases.append(common_name)
        aliases.extend(str(item) for item in _parse_list_literal(row.get("synonyms", "")) if item)
        if aliases:
            names_by_id[row["foodatlas_id"]] = common_name or aliases[0]
            aliases_by_id[row["foodatlas_id"]] = tuple(aliases)
    return aliases_by_id, names_by_id


@lru_cache(maxsize=1)
def _cached_foodatlas_food_index(root_dir_str: str) -> tuple[dict[str, tuple[str, ...]], dict[str, str], dict[str, set[str]], dict[str, tuple[str, ...]]]:
    aliases_by_id, names_by_id = _cached_foodatlas_food_metadata(root_dir_str)
    exact: dict[str, set[str]] = defaultdict(set)
    token_index: dict[str, set[str]] = defaultdict(set)
    tokens_by_id: dict[str, tuple[str, ...]] = {}
    for entity_id, aliases in aliases_by_id.items():
        best_tokens: tuple[str, ...] = ()
        for alias in aliases:
            normalized = _normalize_food_text(alias)
            exact[normalized].add(entity_id)
            tokens = _food_tokens(alias)
            if len(tokens) > len(best_tokens):
                best_tokens = tokens
            for token in set(tokens):
                token_index[token].add(entity_id)
        tokens_by_id[entity_id] = best_tokens
    return {key: tuple(sorted(value)) for key, value in exact.items()}, names_by_id, token_index, tokens_by_id


def load_foodb_food_items(
    root_dir: str | Path = DEFAULT_FOODB_ROOT,
    limit_foods: int | None = None,
    min_compounds: int = 1,
) -> list[FoodItem]:
    root = Path(root_dir).expanduser()
    food_rows = _read_jsonl(root / "Food.json")
    compound_rows = _read_jsonl(root / "Compound.json")

    foods_by_id = {str(row["id"]): row for row in food_rows}
    compounds_by_id = {str(row["id"]): row for row in compound_rows}
    compounds_for_food: dict[str, dict[str, float]] = defaultdict(dict)

    with (root / "Content.json").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_type") != "Compound":
                continue
            food_id = str(row.get("food_id"))
            compound_id = str(row.get("source_id"))
            amount = _safe_float(row.get("standard_content"), 0.0)
            if amount <= 0:
                continue
            compound = compounds_by_id.get(compound_id)
            if not compound:
                continue
            public_id = str(compound.get("public_id") or compound_id)
            compounds_for_food[food_id][public_id] = compounds_for_food[food_id].get(public_id, 0.0) + amount

    items: list[FoodItem] = []
    for food_id, compounds in compounds_for_food.items():
        if len(compounds) < min_compounds:
            continue
        food = foods_by_id.get(food_id)
        if not food:
            continue
        items.append(
            FoodItem(
                food_id=str(food.get("public_id") or food_id),
                name=str(food.get("name") or food_id),
                compounds=compounds,
                metadata={
                    "food_group": str(food.get("food_group") or ""),
                    "food_subgroup": str(food.get("food_subgroup") or ""),
                    "scientific_name": str(food.get("name_scientific") or ""),
                },
            )
        )
        if limit_foods is not None and len(items) >= limit_foods:
            break
    return items


@lru_cache(maxsize=1)
def _cached_foodb_food_items(root_dir_str: str) -> tuple[FoodItem, ...]:
    return tuple(load_foodb_food_items(Path(root_dir_str)))


@lru_cache(maxsize=1)
def _cached_foodb_food_index(root_dir_str: str) -> tuple[tuple[FoodItem, ...], dict[str, tuple[int, ...]], dict[str, set[int]], dict[int, tuple[str, ...]]]:
    items = _cached_foodb_food_items(root_dir_str)
    exact: dict[str, set[int]] = defaultdict(set)
    token_index: dict[str, set[int]] = defaultdict(set)
    tokens_by_index: dict[int, tuple[str, ...]] = {}
    for index, item in enumerate(items):
        aliases = [item.name]
        scientific_name = str(item.metadata.get("scientific_name", "") or "")
        if scientific_name:
            aliases.append(scientific_name)
        best_tokens: tuple[str, ...] = ()
        for alias in aliases:
            normalized = _normalize_food_text(alias)
            if normalized:
                exact[normalized].add(index)
            tokens = _food_tokens(alias)
            if len(tokens) > len(best_tokens):
                best_tokens = tokens
            for token in set(tokens):
                token_index[token].add(index)
        tokens = best_tokens
        tokens_by_index[index] = tokens
    return items, {key: tuple(sorted(value)) for key, value in exact.items()}, token_index, tokens_by_index


@lru_cache(maxsize=1)
def _cached_nhanes_food_codebook(root_dir_str: str) -> dict[int, str]:
    root = Path(root_dir_str)
    path = root / DEFAULT_NHANES_FOOD_CODEBOOK.name
    if not path.exists():
        return {}
    rows = _load_xpt_as_rows(path)
    return {
        int(_safe_float(row.get("DRXFDCD"), -1)): str(row.get("DRXFCLD") or row.get("DRXFCSD") or "")
        for row in rows
        if int(_safe_float(row.get("DRXFDCD"), -1)) >= 0
    }


def _load_xpt_as_rows(path: Path) -> list[dict[str, float]]:
    try:
        import pyreadstat
    except ImportError as exc:
        raise RuntimeError("pyreadstat is required to read NHANES XPT files") from exc

    data, _meta = pyreadstat.read_xport(str(path), output_format="dict")
    columns = list(data.keys())
    if not columns:
        return []
    row_count = len(data[columns[0]])
    rows: list[dict[str, float]] = []
    for index in range(row_count):
        rows.append({column: data[column][index] for column in columns})
    return rows


def _rows_by_seqn(rows: list[dict[str, float]]) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for row in rows:
        seqn = int(_safe_float(row.get("SEQN"), -1))
        if seqn >= 0:
            result[seqn] = row
    return result


def _group_rows_by_seqn(rows: list[dict[str, float]]) -> dict[int, list[dict[str, float]]]:
    result: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in rows:
        seqn = int(_safe_float(row.get("SEQN"), -1))
        if seqn >= 0:
            result[seqn].append(row)
    return result


def _load_optional_xpt_rows(path: Path) -> list[dict[str, float]]:
    return _load_xpt_as_rows(path) if path.exists() else []


def _food_from_totals(prefix: str, row: dict[str, float]) -> FoodItem:
    nutrients = {
        "kcal": _safe_float(row.get(f"{prefix}TKCAL")),
        "protein": _safe_float(row.get(f"{prefix}TPROT")),
        "carbohydrate": _safe_float(row.get(f"{prefix}TCARB")),
        "sugar": _safe_float(row.get(f"{prefix}TSUGR")),
        "fiber": _safe_float(row.get(f"{prefix}TFIBE")),
        "total_fat": _safe_float(row.get(f"{prefix}TTFAT")),
        "saturated_fat": _safe_float(row.get(f"{prefix}TSFAT")),
        "monounsaturated_fat": _safe_float(row.get(f"{prefix}TMFAT")),
        "polyunsaturated_fat": _safe_float(row.get(f"{prefix}TPFAT")),
        "cholesterol": _safe_float(row.get(f"{prefix}TCHOL")),
        "sodium": _safe_float(row.get(f"{prefix}TSODI")),
        "caffeine": _safe_float(row.get(f"{prefix}TCAFF")),
        "alcohol": _safe_float(row.get(f"{prefix}TALCO")),
        "water": _safe_float(row.get(f"{prefix}TMOIS")),
    }
    seqn = int(_safe_float(row.get("SEQN"), -1))
    day = 1 if prefix == "DR1" else 2
    return FoodItem(
        food_id=f"nhanes-{seqn}-day{day}",
        name=f"NHANES day {day} totals",
        compounds={key: value for key, value in nutrients.items() if value > 0},
        metadata={"source": "NHANES", "day": str(day)},
    )


def _best_foodb_match(
    description: str,
    foodb_items: tuple[FoodItem, ...],
    foodb_exact: dict[str, tuple[int, ...]],
    foodb_token_index: dict[str, set[int]],
    foodb_tokens_by_index: dict[int, tuple[str, ...]],
) -> tuple[FoodItem | None, float]:
    query_tokens = _food_tokens(description)
    query_normalized = _normalize_food_text(description)
    if query_normalized in foodb_exact:
        return foodb_items[foodb_exact[query_normalized][0]], 1.0
    candidate_indices: set[int] = set()
    for token in set(query_tokens):
        candidate_indices.update(foodb_token_index.get(token, set()))
    best_score = 0.0
    best_item: FoodItem | None = None
    for index in candidate_indices:
        item = foodb_items[index]
        score = _token_similarity(query_tokens, foodb_tokens_by_index.get(index, ()))
        if score > best_score:
            best_score = score
            best_item = item
    return best_item, best_score


def _best_foodatlas_match(
    description: str,
    foodatlas_exact: dict[str, tuple[str, ...]],
    foodatlas_token_index: dict[str, set[str]],
    foodatlas_tokens_by_id: dict[str, tuple[str, ...]],
) -> tuple[str | None, float]:
    query_tokens = _food_tokens(description)
    query_normalized = _normalize_food_text(description)
    if query_normalized in foodatlas_exact:
        return foodatlas_exact[query_normalized][0], 1.0
    candidate_ids: set[str] = set()
    for token in set(query_tokens):
        candidate_ids.update(foodatlas_token_index.get(token, set()))
    best_score = 0.0
    best_id: str | None = None
    for entity_id in candidate_ids:
        score = _token_similarity(query_tokens, foodatlas_tokens_by_id.get(entity_id, ()))
        if score > best_score:
            best_score = score
            best_id = entity_id
    return best_id, best_score


def _map_nhanes_item_to_compounds(
    description: str,
    grams: float,
    foodb_items: tuple[FoodItem, ...],
    foodb_exact: dict[str, tuple[int, ...]],
    foodb_token_index: dict[str, set[int]],
    foodb_tokens_by_index: dict[int, tuple[str, ...]],
) -> FoodItem:
    compounds: dict[str, float] = {}
    metadata: dict[str, float | str] = {"source": "NHANES-mapped", "description": description}
    scale = max(grams, 1.0) / 100.0

    foodb_match, foodb_score = _best_foodb_match(
        description,
        foodb_items,
        foodb_exact,
        foodb_token_index,
        foodb_tokens_by_index,
    )
    if foodb_match is not None and foodb_score >= 0.8:
        for compound_id, amount in foodb_match.compounds.items():
            compounds[compound_id] = compounds.get(compound_id, 0.0) + amount * scale * foodb_score
        metadata["foodb_match"] = foodb_match.name
        metadata["foodb_match_score"] = foodb_score

    return FoodItem(
        food_id=f"mapped::{_normalize_food_text(description)[:80]}",
        name=description,
        compounds=compounds,
        metadata=metadata,
    )


def _aggregate_nhanes_day_from_iff(
    seqn: int,
    day: int,
    rows: list[dict[str, float]],
    codebook: dict[int, str],
    foodb_items: tuple[FoodItem, ...],
    foodb_exact: dict[str, tuple[int, ...]],
    foodb_token_index: dict[str, set[int]],
    foodb_tokens_by_index: dict[int, tuple[str, ...]],
    totals_row: dict[str, float],
) -> FoodItem:
    totals_food = _food_from_totals(f"DR{day}", totals_row)
    compounds: dict[str, float] = dict(totals_food.compounds)
    matched_items = 0
    total_items = 0
    item_names: list[tuple[float, str]] = []
    matched_foodb_names: list[tuple[float, str]] = []
    for row in rows:
        code = int(_safe_float(row.get(f"DR{day}IFDCD"), -1))
        if code < 0:
            continue
        total_items += 1
        description = codebook.get(code, f"NHANES code {code}")
        grams = _safe_float(row.get(f"DR{day}IGRMS"), 0.0)
        item_names.append((grams, description))
        mapped = _map_nhanes_item_to_compounds(
            description,
            grams,
            foodb_items,
            foodb_exact,
            foodb_token_index,
            foodb_tokens_by_index,
        )
        if mapped.compounds:
            matched_items += 1
            matched_name = str(mapped.metadata.get("foodb_match") or mapped.name)
            matched_foodb_names.append((grams, matched_name))
            for compound_id, amount in mapped.compounds.items():
                compounds[compound_id] = compounds.get(compound_id, 0.0) + amount

    top_item_names = [name for _grams, name in sorted(item_names, reverse=True)[:3]]
    top_matched_names = [name for _grams, name in sorted(matched_foodb_names, reverse=True)[:3]]
    display_name = ", ".join(top_matched_names or top_item_names) or f"NHANES day {day} meal"

    if compounds:
        return FoodItem(
            food_id=f"nhanes-{seqn}-day{day}",
            name=display_name,
            compounds=compounds,
            metadata={
                **totals_food.metadata,
                "source": "NHANES-DRIFF",
                "day": str(day),
                "mapped_items": float(matched_items),
                "total_items": float(total_items),
                "observed_items": " | ".join(top_item_names),
                "matched_foodb_items": " | ".join(top_matched_names),
            },
        )

    return totals_food


def _gi_symptoms(row: dict[str, float]) -> dict[str, float]:
    symptoms: dict[str, float] = {}
    for name, column in GI_SYMPTOM_COLUMNS.items():
        value = _safe_float(row.get(column), 0.0)
        if column == "BHQ060":
            symptoms[name] = 1.0 if value not in (0.0, 3.0, 4.0) else 0.0
        elif column == "BHD050":
            symptoms[name] = 1.0 if value > 3.0 else 0.0
        else:
            symptoms[name] = 1.0 if value in (1.0, 2.0) else 0.0
    return symptoms


def _mh_symptoms(row: dict[str, float]) -> dict[str, float]:
    return {
        name: 1.0 if _safe_float(row.get(column), 0.0) >= 1.0 else 0.0
        for name, column in MH_SYMPTOM_COLUMNS.items()
    }


def _neutral_symptoms(observed: SymptomState) -> SymptomState:
    return SymptomState(
        gi={name: 0.0 for name in observed.gi},
        mh={name: 0.0 for name in observed.mh},
    )


def _yes_count(row: dict[str, float], prefix: str) -> float:
    count = 0.0
    for key, value in row.items():
        if not key.startswith(prefix) or key == "SEQN":
            continue
        if _safe_float(value, -999.0) == 1.0:
            count += 1.0
    return count


def _text_from_row(row: dict[str, float], columns: tuple[str, ...]) -> str:
    return " ".join(str(row.get(column) or "") for column in columns).strip().casefold()


def _rx_context(rows: list[dict[str, float]]) -> dict[str, float]:
    psych_keywords = (
        "antidepress",
        "antipsych",
        "anxiol",
        "benzodiazep",
        "mood",
        "ssri",
        "snri",
        "psych",
    )
    gi_keywords = (
        "laxative",
        "antidiarr",
        "omepraz",
        "pantopraz",
        "lansopraz",
        "esomepraz",
        "famotidine",
        "ranitidine",
        "gastro",
        "bowel",
        "constipat",
        "diarrhea",
        "diarrhoea",
        "ibs",
        "reflux",
    )
    medication_count = float(len(rows))
    psych_count = 0.0
    gi_count = 0.0
    for row in rows:
        text = _text_from_row(row, ("RXDDRUG", "RXDDRGID", "RXQSEEN"))
        if any(keyword in text for keyword in psych_keywords):
            psych_count += 1.0
        if any(keyword in text for keyword in gi_keywords):
            gi_count += 1.0
    return {
        "medication_count": medication_count,
        "psych_medication_count": psych_count,
        "gi_medication_count": gi_count,
        "any_medication": 1.0 if medication_count > 0.0 else 0.0,
        "any_psych_medication": 1.0 if psych_count > 0.0 else 0.0,
        "any_gi_medication": 1.0 if gi_count > 0.0 else 0.0,
    }


def _context(
    demo: dict[str, float],
    sleep: dict[str, float],
    activity: dict[str, float],
    mcq: dict[str, float] | None = None,
    diq: dict[str, float] | None = None,
    alq: dict[str, float] | None = None,
    smq: dict[str, float] | None = None,
    rx_rows: list[dict[str, float]] | None = None,
) -> ContextFeatures:
    mcq = mcq or {}
    diq = diq or {}
    alq = alq or {}
    smq = smq or {}
    rx_rows = rx_rows or []
    diabetes_code = _safe_float(diq.get("DIQ010"), 0.0)
    current_smoking_code = _safe_float(smq.get("SMQ040"), 0.0)
    drinks_per_day = _safe_float(alq.get("ALQ130"), 0.0)
    alcohol_days_per_year = _safe_float(alq.get("ALQ120Q"), 0.0)
    alcohol_period_unit = _safe_float(alq.get("ALQ120U"), 0.0)
    normalized_alcohol_frequency = alcohol_days_per_year
    if alcohol_period_unit == 2.0:
        normalized_alcohol_frequency *= 4.0
    elif alcohol_period_unit == 3.0:
        normalized_alcohol_frequency *= 52.0
    rx_context = _rx_context(rx_rows)
    return ContextFeatures(
        values={
            "age_years": _safe_float(demo.get("RIDAGEYR")),
            "female": 1.0 if _safe_float(demo.get("RIAGENDR")) == 2.0 else 0.0,
            "sleep_hours": _safe_float(sleep.get("SLD010H")),
            "vigorous_work": 1.0 if _safe_float(activity.get("PAQ605")) == 1.0 else 0.0,
            "moderate_work": 1.0 if _safe_float(activity.get("PAQ620")) == 1.0 else 0.0,
            "walk_bike": 1.0 if _safe_float(activity.get("PAQ635")) == 1.0 else 0.0,
            "activity_days": _safe_float(activity.get("PAQ640")),
            "chronic_condition_count": _yes_count(mcq, "MCQ"),
            "any_chronic_condition": 1.0 if _yes_count(mcq, "MCQ") > 0.0 else 0.0,
            "diabetes_flag": 1.0 if diabetes_code == 1.0 else 0.0,
            "borderline_diabetes_flag": 1.0 if diabetes_code == 3.0 else 0.0,
            "alcohol_use_flag": 1.0 if _safe_float(alq.get("ALQ101")) == 1.0 or drinks_per_day > 0.0 else 0.0,
            "heavy_alcohol_flag": 1.0 if drinks_per_day >= 4.0 else 0.0,
            "alcohol_days_per_year": normalized_alcohol_frequency,
            "ever_smoked_flag": 1.0 if _safe_float(smq.get("SMQ020")) == 1.0 else 0.0,
            "current_smoker_flag": 1.0 if current_smoking_code in (1.0, 2.0) else 0.0,
            "sleep_context_missing": 0.0 if sleep else 1.0,
            "activity_context_missing": 0.0 if activity else 1.0,
            "mcq_context_missing": 0.0 if mcq else 1.0,
            "diq_context_missing": 0.0 if diq else 1.0,
            "alq_context_missing": 0.0 if alq else 1.0,
            "smq_context_missing": 0.0 if smq else 1.0,
            "rx_context_missing": 0.0 if rx_rows else 1.0,
            **_cohort_context_flags("nhanes"),
            **_label_provenance_flags(gi_observed=True, mh_observed=True),
            **rx_context,
        }
    )


def _ensure_ai4fooddb_extracted(root_dir: str | Path) -> Path:
    root = Path(root_dir).expanduser()
    participant_info = root / "participant_information.csv"
    if participant_info.exists():
        return root
    archive_path = root / "AI4FoodDB.zip"
    if archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(root)
        if participant_info.exists():
            return root
    raise FileNotFoundError(
        f"Could not find extracted AI4FoodDB files under {root}. "
        "Expected participant_information.csv or AI4FoodDB.zip."
    )


def _rows_by_participant(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row.get("id") or ""): row for row in rows if row.get("id")}


def _group_rows_by_participant(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        participant_id = str(row.get("id") or "")
        if participant_id:
            grouped[participant_id].append(row)
    return grouped


def _aggregate_ai4fooddb_daily_directory(directory: Path) -> dict[str, dict[str, float]]:
    if not directory.exists():
        return {}
    grouped_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(directory.glob("*.csv")):
        participant_id = path.name.split("_", 2)[0] + "_" + path.name.split("_", 2)[1]
        for row in _read_csv_rows(path):
            for key, value in row.items():
                if key == "timestamp":
                    continue
                grouped_values[participant_id][key].append(_safe_float(value, 0.0))
    aggregates: dict[str, dict[str, float]] = {}
    for participant_id, columns in grouped_values.items():
        aggregates[participant_id] = {key: _safe_mean(values) for key, values in columns.items()}
    return aggregates


def _ai4fooddb_medication_context(row: dict[str, str]) -> dict[str, float]:
    medication_columns = (
        "oral_contraceptive",
        "ring_contraceptive",
        "antidepressants",
        "antiacids",
        "antihistamines",
        "antiinflamatory",
        "iron",
        "calcium",
        "antihypertensives",
        "thyroid_hormone",
        "antibiotics",
        "other_medication",
    )
    medication_count = sum(1.0 for column in medication_columns if _safe_float(row.get(column), 0.0) >= 1.0)
    return {
        "medication_count": medication_count,
        "any_medication": 1.0 if medication_count > 0.0 else 0.0,
        "psych_medication_count": 1.0 if _safe_float(row.get("antidepressants"), 0.0) >= 1.0 else 0.0,
        "gi_medication_count": 1.0 if _safe_float(row.get("antiacids"), 0.0) >= 1.0 else 0.0,
        "any_psych_medication": 1.0 if _safe_float(row.get("antidepressants"), 0.0) >= 1.0 else 0.0,
        "any_gi_medication": 1.0 if _safe_float(row.get("antiacids"), 0.0) >= 1.0 else 0.0,
    }


def _ai4fooddb_food_item(
    participant: dict[str, str],
    lifestyle: dict[str, str],
    activity_summary: dict[str, float],
    label: str,
) -> FoodItem:
    alcohol_midpoint = _parse_range_value(lifestyle.get("alcohol"), default=0.0)
    compounds = {
        "prescribed_kcal": _safe_float(participant.get("intervention_diet_kcal"), 0.0),
        "water_ml": _safe_float(lifestyle.get("water_ml"), 0.0),
        "other_beverages_ml": _safe_float(lifestyle.get("others_ml"), 0.0),
        "meals_per_day": _safe_float(lifestyle.get("daily_meals"), 0.0),
        "appetite_score": _safe_float(lifestyle.get("appetite"), 0.0),
        "alcohol_units_midpoint": alcohol_midpoint,
        "avg_daily_steps": activity_summary.get("steps", 0.0),
        "avg_daily_calories": activity_summary.get("calories", 0.0),
    }
    return FoodItem(
        food_id=f"ai4fooddb::{participant.get('id', 'unknown')}::{label}",
        name=f"AI4FoodDB proxy diet {label}",
        compounds={key: value for key, value in compounds.items() if value > 0.0},
        metadata={
            "source": "AI4FoodDB-proxy",
            "participant_id": str(participant.get("id") or ""),
            "diet_kcal": str(participant.get("intervention_diet_kcal") or ""),
        },
    )


def _ai4fooddb_context(
    participant: dict[str, str],
    lifestyle: dict[str, str],
    health: dict[str, str],
    anthropometrics: dict[str, str],
    biomarkers: dict[str, str],
    oviedo: dict[str, str],
    activity_summary: dict[str, float],
) -> ContextFeatures:
    illness_columns = (
        "hyperthyroidism",
        "hypothyroidism",
        "hypercholesterolemia",
        "triglyceridemia",
        "hypertension",
        "depression",
        "diabetes",
        "lactose_intolerance",
        "other_illness",
    )
    chronic_condition_count = sum(1.0 for column in illness_columns if _safe_float(health.get(column), 0.0) >= 1.0)
    cigarettes_per_day = sum(
        _safe_float(lifestyle.get(column), 0.0) for column in ("cigarettes_day", "cigars_day", "pipe_day")
    )
    alcohol_midpoint = _parse_range_value(lifestyle.get("alcohol"), default=0.0)
    sleep_hours = _safe_mean(
        [
            _safe_float(lifestyle.get("sleep_weekdays"), 0.0),
            _safe_float(lifestyle.get("sleep_weekend"), 0.0),
            _safe_float(oviedo.get("6a_hours_sleep"), 0.0),
        ]
    )
    values = {
        "age_years": _safe_float(participant.get("age"), 0.0),
        "female": 1.0 if str(participant.get("sex") or "").strip().casefold() == "female" else 0.0,
        "sleep_hours": sleep_hours,
        "vigorous_work": 1.0 if activity_summary.get("minutes_in_default_zone_3", 0.0) > 0.0 else 0.0,
        "moderate_work": 1.0 if activity_summary.get("minutes_in_default_zone_2", 0.0) > 0.0 else 0.0,
        "walk_bike": 1.0 if activity_summary.get("distance", 0.0) > 0.0 else 0.0,
        "activity_days": 7.0 if activity_summary else 0.0,
        "avg_daily_steps": activity_summary.get("steps", 0.0),
        "avg_daily_distance": activity_summary.get("distance", 0.0),
        "resting_heart_rate": activity_summary.get("resting_heart_rate", 0.0),
        "chronic_condition_count": chronic_condition_count,
        "any_chronic_condition": 1.0 if chronic_condition_count > 0.0 else 0.0,
        "diabetes_flag": 1.0 if _safe_float(health.get("diabetes"), 0.0) >= 1.0 else 0.0,
        "borderline_diabetes_flag": 0.0,
        "alcohol_use_flag": 1.0 if alcohol_midpoint > 0.0 else 0.0,
        "heavy_alcohol_flag": 1.0 if alcohol_midpoint >= 10.0 else 0.0,
        "alcohol_days_per_year": 365.0 if alcohol_midpoint > 0.0 else 0.0,
        "ever_smoked_flag": 1.0 if cigarettes_per_day > 0.0 else 0.0,
        "current_smoker_flag": 1.0 if cigarettes_per_day > 0.0 else 0.0,
        "bmi_kg_m2": _safe_float(anthropometrics.get("bmi_kg_m2"), 0.0),
        "waist_cm": _safe_float(anthropometrics.get("waist_cm"), 0.0),
        "visceral_fat_level": _safe_float(anthropometrics.get("visceral_fat_level"), 0.0),
        "glucose_mg_dl": _safe_float(biomarkers.get("glu_mg_dl"), 0.0),
        "hba1c_perc": _safe_float(biomarkers.get("hba1c_perc"), 0.0),
        "cholesterol_mg_dl": _safe_float(biomarkers.get("chol_mg_dl"), 0.0),
        "triglycerides_mg_dl": _safe_float(biomarkers.get("tri_mg_dl"), 0.0),
        "hdl_mg_dl": _safe_float(biomarkers.get("hdl_mg_dl"), 0.0),
        "ldl_mg_dl": _safe_float(biomarkers.get("ldl_mg_dl"), 0.0),
        "crp_mg_dl": _safe_float(biomarkers.get("crp_mg_dl"), 0.0),
        "sleep_satisfaction_score": _safe_float(oviedo.get("sleep_satisfaction_score"), 0.0),
        "insomnia_score": _safe_float(oviedo.get("insomnia_score"), 0.0),
        "somnolence_score": _safe_float(oviedo.get("somnolence_score"), 0.0),
        **_cohort_context_flags("ai4fooddb"),
        **_label_provenance_flags(gi_observed=True, mh_observed=True),
    }
    values.update(_ai4fooddb_medication_context(health))
    return ContextFeatures(values=values)


def _ai4fooddb_symptoms(
    lifestyle: dict[str, str],
    oviedo: dict[str, str],
    dass: dict[str, str],
) -> SymptomState:
    defecation_rate = _defecation_rate_per_day(lifestyle.get("defecation"))
    constipation = 1.0 if 0.0 < defecation_rate < 1.0 else 0.0
    diarrhea = 1.0 if defecation_rate > 2.0 else 0.0
    gi = {
        "bowel_urgency": diarrhea,
        "constipation": constipation,
        "diarrhea": diarrhea,
        "abnormal_stool_form": 1.0 if constipation or diarrhea else 0.0,
        "bowel_frequency_irregular": 1.0 if defecation_rate not in (0.0, 1.0) else 0.0,
    }
    mh = {
        "anhedonia": _bounded_score(dass.get("16_no_enthusiasm"), 3.0),
        "depressed_mood": _bounded_score(dass.get("depression_score"), 21.0),
        "sleep_disturbance": max(
            _bounded_score(oviedo.get("insomnia_score"), 45.0),
            _bounded_score(lifestyle.get("insomnia"), 1.0),
        ),
        "fatigue": max(
            _bounded_score(oviedo.get("somnolence_score"), 30.0),
            _bounded_score(oviedo.get("7_tiredness_not_sleep"), 4.0),
        ),
        "appetite_change": _bounded_score(lifestyle.get("appetite"), 5.0),
        "low_self_worth": _bounded_score(dass.get("17_selfworth"), 3.0),
        "concentration_difficulty": _bounded_score(dass.get("stress_score"), 21.0),
        "psychomotor_change": _bounded_score(dass.get("11_agitation"), 3.0),
    }
    return SymptomState(gi=gi, mh=mh)


def load_ai4fooddb_population_dataset(
    root_dir: str | Path = DEFAULT_AI4FOODDB_ROOT,
    max_patients: int | None = None,
) -> list[PatientTrajectory]:
    """Load the coarse two-visit AI4FoodDB cohort using proxy diet exposures.

    This path intentionally does not ingest DS3 / FoodNExtDB meal-image labels.
    Each visit is summarized into a synthetic food exposure built from broad
    lifestyle and intervention fields such as prescribed kcal, water intake,
    meal frequency, appetite, and aggregate activity.
    """
    root = _ensure_ai4fooddb_extracted(root_dir)
    participant_rows = _read_csv_rows(root / "participant_information.csv")
    participants_by_id = _rows_by_participant(participant_rows)
    lifestyle_by_id = _rows_by_participant(_read_csv_rows(root / "DS2_LifestyleHealth" / "lifestyle.csv"))
    health_by_id = _rows_by_participant(_read_csv_rows(root / "DS2_LifestyleHealth" / "health.csv"))
    anthropometrics_by_id = _group_rows_by_participant(
        _read_csv_rows(root / "DS1_AnthropometricMeasurements" / "anthropometrics.csv")
    )
    biomarkers_by_id = _group_rows_by_participant(_read_csv_rows(root / "DS4_Biomarkers" / "biomarkers.csv"))
    oviedo_by_id = _group_rows_by_participant(_read_csv_rows(root / "DS8_SleepActivity" / "OviedoSleepQuestionnaire.csv"))
    dass_by_id = _group_rows_by_participant(_read_csv_rows(root / "DS9_EmotionalState" / "DASS-21.csv"))
    activity_by_id = _aggregate_ai4fooddb_daily_directory(root / "DS7_PhysicalActivity" / "additional_physical_activity_data")

    trajectories: list[PatientTrajectory] = []
    for participant_id in sorted(participants_by_id):
        participant = participants_by_id[participant_id]
        lifestyle = lifestyle_by_id.get(participant_id, {})
        health = health_by_id.get(participant_id, {})
        baseline_anthropometrics = _earliest_row(anthropometrics_by_id.get(participant_id, []))
        followup_anthropometrics = _latest_row(anthropometrics_by_id.get(participant_id, []))
        baseline_biomarkers = _earliest_row(biomarkers_by_id.get(participant_id, []))
        followup_biomarkers = _latest_row(biomarkers_by_id.get(participant_id, []))
        baseline_oviedo = _earliest_row(oviedo_by_id.get(participant_id, []))
        followup_oviedo = _latest_row(oviedo_by_id.get(participant_id, []))
        followup_dass = _latest_row(dass_by_id.get(participant_id, []))
        activity_summary = activity_by_id.get(participant_id, {})

        baseline_context = _ai4fooddb_context(
            participant,
            lifestyle,
            health,
            baseline_anthropometrics,
            baseline_biomarkers,
            baseline_oviedo,
            activity_summary,
        )
        followup_context = _ai4fooddb_context(
            participant,
            lifestyle,
            health,
            followup_anthropometrics or baseline_anthropometrics,
            followup_biomarkers or baseline_biomarkers,
            followup_oviedo or baseline_oviedo,
            activity_summary,
        )
        target_symptoms = _ai4fooddb_symptoms(lifestyle, followup_oviedo or baseline_oviedo, followup_dass)
        baseline_symptoms = _neutral_symptoms(target_symptoms)
        observations = [
            PatientObservation(
                time_index=1,
                food=_ai4fooddb_food_item(participant, lifestyle, activity_summary, "baseline"),
                symptoms=baseline_symptoms,
                context=baseline_context,
            ),
            PatientObservation(
                time_index=2,
                food=_ai4fooddb_food_item(participant, lifestyle, activity_summary, "followup"),
                symptoms=target_symptoms,
                context=followup_context,
            ),
        ]
        trajectories.append(
            PatientTrajectory(
                patient_id=f"ai4fooddb::{participant_id}",
                observations=observations,
            )
        )
        if max_patients is not None and len(trajectories) >= max_patients:
            break
    return trajectories


def _foodnextdb_majority_labels(path: Path) -> dict[str, tuple[str, str, str]]:
    grouped: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in _read_csv_rows(path):
        image_id = str(row.get("id") or "")
        if not image_id:
            continue
        for field in ("category", "subcategory", "cooking_style"):
            value = str(row.get(field) or "").strip()
            if value:
                grouped[image_id][field][value] += 1
    resolved: dict[str, tuple[str, str, str]] = {}
    for image_id, fields in grouped.items():
        category = max(fields.get("category", {"": 1}).items(), key=lambda item: item[1])[0]
        subcategory = max(fields.get("subcategory", {"": 1}).items(), key=lambda item: item[1])[0]
        cooking_style = max(fields.get("cooking_style", {"": 1}).items(), key=lambda item: item[1])[0]
        resolved[image_id] = (category, subcategory, cooking_style)
    return resolved


def _food_label_proxy_compounds(category: str, subcategory: str, cooking_style: str) -> dict[str, float]:
    category_text = f"{category} {subcategory}".casefold()
    style_text = cooking_style.casefold()
    compounds: dict[str, float] = defaultdict(float)

    if "water" in category_text:
        compounds["water"] += 1.5
    if "fruit" in category_text:
        compounds["fiber"] += 1.0
        compounds["sugar"] += 0.4
        compounds["carbohydrate"] += 0.4
        compounds["water"] += 0.5
    if "vegetable" in category_text or "greens" in category_text or "gazpacho" in category_text or "salmorejo" in category_text:
        compounds["fiber"] += 1.0
        compounds["carbohydrate"] += 0.2
        compounds["water"] += 0.4
    if "bread" in category_text or "pasta" in category_text or "potato" in category_text or "cereal" in category_text:
        compounds["carbohydrate"] += 1.0
        compounds["kcal"] += 0.6
    if "whole grain" in category_text or "legume" in category_text or "nut" in category_text:
        compounds["fiber"] += 0.9
        compounds["protein"] += 0.4
        compounds["carbohydrate"] += 0.5
    if "fish" in category_text or "seafood" in category_text:
        compounds["protein"] += 0.8
        compounds["polyunsaturated_fat"] += 0.4
        compounds["kcal"] += 0.5
    if "meat" in category_text or "poultry" in category_text or "egg" in category_text:
        compounds["protein"] += 0.9
        compounds["total_fat"] += 0.5
        compounds["cholesterol"] += 0.4
        compounds["kcal"] += 0.7
    if "cured meat" in category_text or "cold cut" in category_text:
        compounds["sodium"] += 0.8
        compounds["saturated_fat"] += 0.6
    if "cheese" in category_text or "dairy" in category_text or "milk" in category_text or "yogurt" in category_text:
        compounds["protein"] += 0.5
        compounds["total_fat"] += 0.4
        compounds["saturated_fat"] += 0.3
    if "olive oil" in category_text or "oil" in category_text or "fat" in category_text:
        compounds["monounsaturated_fat"] += 0.8
        compounds["total_fat"] += 1.0
        compounds["kcal"] += 0.8
    if "soft drink" in category_text or "sweet" in category_text or "pastr" in category_text or "biscuit" in category_text:
        compounds["sugar"] += 1.1
        compounds["carbohydrate"] += 0.8
        compounds["kcal"] += 0.8
    if "alcohol" in category_text:
        compounds["alcohol"] += 1.0
        compounds["water"] += 0.2
    if "coffee" in category_text or "infusion" in category_text:
        compounds["caffeine"] += 0.7
        compounds["water"] += 0.3
    if "fast food" in category_text:
        compounds["total_fat"] += 1.0
        compounds["saturated_fat"] += 0.7
        compounds["sodium"] += 0.8
        compounds["carbohydrate"] += 0.7
        compounds["kcal"] += 1.0
    if "sauce" in category_text or "condiment" in category_text or "olive" in category_text:
        compounds["sodium"] += 0.4
        compounds["total_fat"] += 0.3
    if "traditional mediterranean dishes" in category.casefold():
        compounds["fiber"] += 0.4
        compounds["protein"] += 0.5
        compounds["carbohydrate"] += 0.6
        compounds["total_fat"] += 0.3
        compounds["kcal"] += 0.9

    if "fried" in style_text:
        compounds["total_fat"] += 0.5
        compounds["saturated_fat"] += 0.2
        compounds["kcal"] += 0.4
    if "preserved" in style_text or "canned" in style_text or "jarred" in style_text:
        compounds["sodium"] += 0.4
    if "fresh" in style_text:
        compounds["water"] += 0.2
    if "fermented" in style_text:
        compounds["sodium"] += 0.1

    return dict(compounds)


def _load_foodnextdb_daily_foods(root_dir: str | Path = DEFAULT_FOODNEXTDB_ROOT) -> dict[str, dict[str, FoodItem]]:
    root = Path(root_dir).expanduser()
    if not root.exists():
        return {}
    participant_foods: dict[str, dict[str, FoodItem]] = {}
    for participant_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        participant_id = participant_dir.name
        timestamp_path = participant_dir / f"{participant_id}_timestamps.csv"
        labels_path = participant_dir / f"{participant_id}_labeled_data.csv"
        if not timestamp_path.exists() or not labels_path.exists():
            continue
        labels_by_image = _foodnextdb_majority_labels(labels_path)
        timestamps = _read_csv_rows(timestamp_path)
        compounds_by_date: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        categories_by_date: dict[str, list[str]] = defaultdict(list)
        for row in timestamps:
            image_id = str(row.get("id") or "")
            date = _date_key(row.get("timestamp"))
            if not image_id or not date or image_id not in labels_by_image:
                continue
            category, subcategory, cooking_style = labels_by_image[image_id]
            categories_by_date[date].append(subcategory or category)
            for compound, amount in _food_label_proxy_compounds(category, subcategory, cooking_style).items():
                compounds_by_date[date][compound] += amount
        if not compounds_by_date:
            continue
        participant_foods[participant_id] = {
            date: FoodItem(
                food_id=f"foodnextdb::{participant_id}::{date}",
                name=", ".join(categories_by_date[date][:3]) or "FoodNExtDB day",
                compounds=dict(compounds),
                metadata={
                    "source": "FoodNExtDB",
                    "meal_event_count": float(len(categories_by_date[date])),
                    "top_labels": " | ".join(categories_by_date[date][:5]),
                },
            )
            for date, compounds in compounds_by_date.items()
        }
    return participant_foods


def _aggregate_daily_time_series_directory(
    directory: Path,
    *,
    timestamp_column: str,
) -> dict[str, dict[str, dict[str, float]]]:
    if not directory.exists():
        return {}
    result: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(directory.glob("*.csv")):
        participant_id = path.name.split("_", 2)[0] + "_" + path.name.split("_", 2)[1]
        for row in _read_csv_rows(path):
            date = _date_key(row.get(timestamp_column))
            if not date:
                continue
            for key, value in row.items():
                if key == timestamp_column:
                    continue
                result[participant_id][date][key].append(_safe_float(value, 0.0))
    aggregated: dict[str, dict[str, dict[str, float]]] = {}
    for participant_id, by_date in result.items():
        aggregated[participant_id] = {}
        for date, columns in by_date.items():
            aggregated[participant_id][date] = {key: _safe_mean(values) for key, values in columns.items()}
    return aggregated


def _aggregate_daily_sleep_sessions(directory: Path) -> dict[str, dict[str, dict[str, float]]]:
    if not directory.exists():
        return {}
    result: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(directory.glob("*.csv")):
        participant_id = path.name.split("_", 2)[0] + "_" + path.name.split("_", 2)[1]
        for row in _read_csv_rows(path):
            date = _date_key(row.get("start_time"))
            if not date:
                continue
            for key, value in row.items():
                if key in {"sleep_id", "start_time", "end_time", "main_sleep"}:
                    continue
                result[participant_id][date][key].append(_safe_float(value, 0.0))
    aggregated: dict[str, dict[str, dict[str, float]]] = {}
    for participant_id, by_date in result.items():
        aggregated[participant_id] = {}
        for date, columns in by_date.items():
            aggregated[participant_id][date] = {key: _safe_mean(values) for key, values in columns.items()}
    return aggregated


def _aggregate_daily_glucose(directory: Path) -> dict[str, dict[str, dict[str, float]]]:
    if not directory.exists():
        return {}
    aggregated: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for path in sorted(directory.glob("*.csv")):
        participant_id = path.name.split("_", 2)[0] + "_" + path.name.split("_", 2)[1]
        values_by_date: dict[str, list[float]] = defaultdict(list)
        for row in _read_csv_rows(path):
            date = _date_key(row.get("timestamp"))
            if not date:
                continue
            values_by_date[date].append(_safe_float(row.get("glucose_value_in_mg_dl"), 0.0))
        for date, values in values_by_date.items():
            usable = [value for value in values if value > 0.0]
            if not usable:
                continue
            aggregated[participant_id][date] = {
                "glucose_mean": _safe_mean(usable),
                "glucose_max": max(usable),
                "glucose_std": _safe_std(usable),
                "glucose_excursion": max(usable) - min(usable),
                "glucose_readings": float(len(usable)),
            }
    return dict(aggregated)


def _dass_by_visit(rows: list[dict[str, str]]) -> dict[float, dict[str, str]]:
    return {_safe_float(row.get("visit"), 0.0): row for row in rows}


def _baseline_gi_priors(lifestyle: dict[str, str]) -> tuple[float, float, float]:
    defecation_rate = _defecation_rate_per_day(lifestyle.get("defecation"))
    constipation_prior = 0.7 if 0.0 < defecation_rate < 1.0 else 0.1
    diarrhea_prior = 0.7 if defecation_rate > 2.0 else 0.1
    irregular_prior = 0.7 if defecation_rate not in (0.0, 1.0) else 0.1
    return constipation_prior, diarrhea_prior, irregular_prior


def _temporal_ai4fooddb_symptoms(
    *,
    date: str,
    lifestyle: dict[str, str],
    participant: dict[str, str],
    daily_food: FoodItem | None,
    daily_activity: dict[str, float],
    daily_stress: dict[str, float],
    daily_sleep_quality: dict[str, float],
    daily_sleep_session: dict[str, float],
    daily_hrv: dict[str, float],
    daily_glucose: dict[str, float],
    dass_rows: list[dict[str, str]],
) -> SymptomState:
    food_compounds = daily_food.compounds if daily_food is not None else {}
    constipation_prior, diarrhea_prior, irregular_prior = _baseline_gi_priors(lifestyle)
    stress_norm = _normalize_by(daily_stress.get("stress_score", 0.0), 100.0)
    poor_sleep = 1.0 - _normalize_by(daily_sleep_quality.get("overall_score", 0.0), 100.0)
    sleep_debt = _clip01((420.0 - daily_sleep_session.get("minutes_asleep", 420.0)) / 180.0)
    low_activity = 1.0 - _normalize_by(daily_activity.get("steps", 0.0), 8000.0)
    low_water = 1.0 - _normalize_by(food_compounds.get("water", 0.0) + _safe_float(lifestyle.get("water_ml"), 0.0) / 1000.0, 3.0)
    fiber_norm = _normalize_by(food_compounds.get("fiber", 0.0), 5.0)
    sugar_norm = _normalize_by(food_compounds.get("sugar", 0.0), 5.0)
    fat_norm = _normalize_by(food_compounds.get("total_fat", 0.0), 4.0)
    alcohol_norm = _normalize_by(food_compounds.get("alcohol", 0.0), 2.0)
    caffeine_norm = _normalize_by(food_compounds.get("caffeine", 0.0), 2.0)
    glucose_variability = _normalize_by(daily_glucose.get("glucose_excursion", 0.0), 80.0)
    constipation = _clip01(
        0.35 * constipation_prior
        + 0.15 * low_water
        + 0.15 * low_activity
        + 0.15 * (1.0 - fiber_norm)
        + 0.10 * poor_sleep
        + 0.10 * sleep_debt
        + 0.10 * stress_norm
    )
    diarrhea = _clip01(
        0.30 * diarrhea_prior
        + 0.20 * stress_norm
        + 0.15 * sugar_norm
        + 0.10 * fat_norm
        + 0.10 * alcohol_norm
        + 0.10 * caffeine_norm
        + 0.05 * glucose_variability
    )
    irregularity = _clip01(max(irregular_prior, constipation, diarrhea, abs(constipation - diarrhea)))
    bowel_urgency = _clip01(0.65 * diarrhea + 0.20 * stress_norm + 0.15 * caffeine_norm)
    abnormal_stool = _clip01(max(constipation, diarrhea))

    dass_visit_map = _dass_by_visit(dass_rows)
    participant_mood_anchor = _bounded_score(dass_visit_map.get(3.0, dass_visit_map.get(2.0, {})).get("depression_score"), 21.0)
    baseline_anxiety_anchor = _bounded_score(dass_visit_map.get(3.0, dass_visit_map.get(2.0, {})).get("anxiety_score"), 21.0)
    stress_level = _clip01(0.75 * stress_norm + 0.15 * poor_sleep + 0.10 * baseline_anxiety_anchor)
    gi_scores = {
        "bowel_urgency": bowel_urgency,
        "constipation": constipation,
        "diarrhea": diarrhea,
        "abnormal_stool_form": abnormal_stool,
        "bowel_frequency_irregular": irregularity,
    }
    gi = dict(gi_scores)
    mh = {"stress_level": 1.0 if stress_level >= 0.45 else 0.0}
    return SymptomState(gi=gi, mh=mh)


def _temporal_ai4fooddb_context(
    *,
    participant: dict[str, str],
    lifestyle: dict[str, str],
    health: dict[str, str],
    anthropometrics: dict[str, str],
    daily_activity: dict[str, float],
    daily_stress: dict[str, float],
    daily_sleep_quality: dict[str, float],
    daily_sleep_session: dict[str, float],
    daily_hrv: dict[str, float],
    daily_glucose: dict[str, float],
) -> ContextFeatures:
    base_context = _ai4fooddb_context(
        participant,
        lifestyle,
        health,
        anthropometrics,
        {},
        {},
        daily_activity,
    ).values
    base_context.update(
        {
            "daily_stress_score": daily_stress.get("stress_score", 0.0),
            "daily_sleep_points": daily_stress.get("sleep_points", 0.0),
            "daily_responsiveness_points": daily_stress.get("responsiveness_points", 0.0),
            "daily_exertion_points": daily_stress.get("exertion_points", 0.0),
            "sleep_quality_score": daily_sleep_quality.get("overall_score", 0.0),
            "sleep_restlessness": daily_sleep_quality.get("restlessness", 0.0),
            "minutes_asleep": daily_sleep_session.get("minutes_asleep", 0.0),
            "minutes_awake": daily_sleep_session.get("minutes_awake", 0.0),
            "rmssd": daily_hrv.get("rmssd", 0.0),
            "nrem_hr": daily_hrv.get("nrem_hr", 0.0),
            "hrv_entropy": daily_hrv.get("entropy", 0.0),
            "glucose_mean": daily_glucose.get("glucose_mean", 0.0),
            "glucose_max": daily_glucose.get("glucose_max", 0.0),
            "glucose_std": daily_glucose.get("glucose_std", 0.0),
            "glucose_excursion": daily_glucose.get("glucose_excursion", 0.0),
            **_cohort_context_flags("ai4fooddb_temporal"),
            **_label_provenance_flags(gi_observed=False, mh_observed=True),
        }
    )
    base_context.update(_missing_indicator("activity_stream", daily_activity))
    base_context.update(_missing_indicator("stress_stream", daily_stress))
    base_context.update(_missing_indicator("sleep_quality_stream", daily_sleep_quality))
    base_context.update(_missing_indicator("sleep_session_stream", daily_sleep_session))
    base_context.update(_missing_indicator("hrv_stream", daily_hrv))
    base_context.update(_missing_indicator("glucose_stream", daily_glucose))
    return ContextFeatures(values=base_context)


def load_ai4fooddb_temporal_population_dataset(
    root_dir: str | Path = DEFAULT_AI4FOODDB_ROOT,
    foodnextdb_root_dir: str | Path = DEFAULT_FOODNEXTDB_ROOT,
    max_patients: int | None = None,
    min_observations: int = 3,
) -> list[PatientTrajectory]:
    """Load day-level AI4FoodDB trajectories with FoodNExtDB meal labels.

    Foods come from DS3 / FoodNExtDB meal-image timestamps and labels when
    present. GI targets remain inferred proxy labels derived from the available
    longitudinal streams, while the MH target is observed daily stress.
    """
    root = _ensure_ai4fooddb_extracted(root_dir)
    participant_rows = _read_csv_rows(root / "participant_information.csv")
    participants_by_id = _rows_by_participant(participant_rows)
    lifestyle_by_id = _rows_by_participant(_read_csv_rows(root / "DS2_LifestyleHealth" / "lifestyle.csv"))
    health_by_id = _rows_by_participant(_read_csv_rows(root / "DS2_LifestyleHealth" / "health.csv"))
    anthropometrics_by_id = _group_rows_by_participant(
        _read_csv_rows(root / "DS1_AnthropometricMeasurements" / "anthropometrics.csv")
    )
    dass_by_id = _group_rows_by_participant(_read_csv_rows(root / "DS9_EmotionalState" / "DASS-21.csv"))
    food_by_id = _load_foodnextdb_daily_foods(foodnextdb_root_dir)
    activity_by_id = _aggregate_daily_time_series_directory(
        root / "DS7_PhysicalActivity" / "additional_physical_activity_data",
        timestamp_column="timestamp",
    )
    stress_by_id = _aggregate_daily_time_series_directory(
        root / "DS9_EmotionalState" / "stress_score",
        timestamp_column="timestamp",
    )
    sleep_quality_by_id = _aggregate_daily_sleep_sessions(root / "DS8_SleepActivity" / "sleep_quality")
    sleep_session_by_id = _aggregate_daily_sleep_sessions(root / "DS8_SleepActivity" / "additional_sleep_data")
    hrv_by_id = _aggregate_daily_time_series_directory(
        root / "DS8_SleepActivity" / "heart_rate_variability",
        timestamp_column="timestamp",
    )
    glucose_by_id = _aggregate_daily_glucose(root / "DS4_Biomarkers" / "glucose_levels")

    trajectories: list[PatientTrajectory] = []
    for participant_id in sorted(participants_by_id):
        participant = participants_by_id[participant_id]
        lifestyle = lifestyle_by_id.get(participant_id, {})
        health = health_by_id.get(participant_id, {})
        anthropometrics = _latest_row(anthropometrics_by_id.get(participant_id, []))
        dates = sorted(
            set(food_by_id.get(participant_id, {}))
            | set(activity_by_id.get(participant_id, {}))
            | set(stress_by_id.get(participant_id, {}))
            | set(sleep_quality_by_id.get(participant_id, {}))
            | set(sleep_session_by_id.get(participant_id, {}))
            | set(hrv_by_id.get(participant_id, {}))
            | set(glucose_by_id.get(participant_id, {}))
        )
        observations: list[PatientObservation] = []
        first_date = datetime.fromisoformat(dates[0]).date() if dates else None
        for index, date in enumerate(dates, start=1):
            daily_activity = activity_by_id.get(participant_id, {}).get(date, {})
            daily_stress = stress_by_id.get(participant_id, {}).get(date, {})
            daily_sleep_quality = sleep_quality_by_id.get(participant_id, {}).get(date, {})
            daily_sleep_session = sleep_session_by_id.get(participant_id, {}).get(date, {})
            daily_hrv = hrv_by_id.get(participant_id, {}).get(date, {})
            daily_glucose = glucose_by_id.get(participant_id, {}).get(date, {})
            daily_food = food_by_id.get(participant_id, {}).get(
                date,
                _ai4fooddb_food_item(participant, lifestyle, daily_activity, date),
            )
            symptoms = _temporal_ai4fooddb_symptoms(
                date=date,
                lifestyle=lifestyle,
                participant=participant,
                daily_food=daily_food,
                daily_activity=daily_activity,
                daily_stress=daily_stress,
                daily_sleep_quality=daily_sleep_quality,
                daily_sleep_session=daily_sleep_session,
                daily_hrv=daily_hrv,
                daily_glucose=daily_glucose,
                dass_rows=dass_by_id.get(participant_id, []),
            )
            context = _temporal_ai4fooddb_context(
                participant=participant,
                lifestyle=lifestyle,
                health=health,
                anthropometrics=anthropometrics,
                daily_activity=daily_activity,
                daily_stress=daily_stress,
                daily_sleep_quality=daily_sleep_quality,
                daily_sleep_session=daily_sleep_session,
                daily_hrv=daily_hrv,
                daily_glucose=daily_glucose,
            )
            context.values.update(_missing_indicator("food_log", daily_food.compounds))
            observations.append(
                PatientObservation(
                    time_index=((datetime.fromisoformat(date).date() - first_date).days + 1) if first_date is not None else index,
                    food=FoodItem(
                        food_id=daily_food.food_id,
                        name=daily_food.name,
                        compounds=daily_food.compounds,
                        metadata={**daily_food.metadata, "date": date, "source": "AI4FoodDB-temporal"},
                    ),
                    symptoms=symptoms,
                    context=context,
                )
            )
        if len(observations) < min_observations:
            continue
        trajectories.append(PatientTrajectory(patient_id=f"ai4fooddb-temporal::{participant_id}", observations=observations))
        if max_patients is not None and len(trajectories) >= max_patients:
            break
    return trajectories


def load_nhanes_population_dataset(
    root_dir: str | Path = DEFAULT_NHANES_ROOT,
    max_patients: int | None = None,
    foodb_root: str | Path = DEFAULT_FOODB_ROOT,
) -> list[PatientTrajectory]:
    root = Path(root_dir).expanduser()
    bhq = _rows_by_seqn(_load_xpt_as_rows(root / "BHQ_F.xpt"))
    dpq = _rows_by_seqn(_load_xpt_as_rows(root / "DPQ_F.xpt"))
    demo = _rows_by_seqn(_load_xpt_as_rows(root / "DEMO_F.xpt"))
    sleep = _rows_by_seqn(_load_xpt_as_rows(root / "SLQ_F.xpt"))
    activity = _rows_by_seqn(_load_xpt_as_rows(root / "PAQ_F.xpt"))
    mcq = _rows_by_seqn(_load_optional_xpt_rows(root / "MCQ_F.xpt"))
    diq = _rows_by_seqn(_load_optional_xpt_rows(root / "DIQ_F.xpt"))
    alq = _rows_by_seqn(_load_optional_xpt_rows(root / "ALQ_F.xpt"))
    smq = _rows_by_seqn(_load_optional_xpt_rows(root / "SMQ_F.xpt"))
    rx = _group_rows_by_seqn(_load_optional_xpt_rows(root / "RXQ_RX_F.xpt"))
    dr1 = _rows_by_seqn(_load_xpt_as_rows(root / "DR1TOT_F.xpt"))
    dr2 = _rows_by_seqn(_load_xpt_as_rows(root / "DR2TOT_F.xpt"))
    dr1_iff_rows = _load_optional_xpt_rows(root / "DR1IFF_F.xpt")
    dr2_iff_rows = _load_optional_xpt_rows(root / "DR2IFF_F.xpt")

    codebook = _cached_nhanes_food_codebook(str(root))
    foodb_items, foodb_exact, foodb_token_index, foodb_tokens_by_index = _cached_foodb_food_index(str(Path(foodb_root).expanduser()))

    dr1_iff_by_seqn: dict[int, list[dict[str, float]]] = defaultdict(list)
    dr2_iff_by_seqn: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in dr1_iff_rows:
        seqn = int(_safe_float(row.get("SEQN"), -1))
        if seqn >= 0:
            dr1_iff_by_seqn[seqn].append(row)
    for row in dr2_iff_rows:
        seqn = int(_safe_float(row.get("SEQN"), -1))
        if seqn >= 0:
            dr2_iff_by_seqn[seqn].append(row)

    seqns = sorted(set(dr1) & set(dr2) & set(bhq) & set(dpq) & set(demo))
    trajectories: list[PatientTrajectory] = []

    for seqn in seqns:
        row_context = _context(
            demo.get(seqn, {}),
            sleep.get(seqn, {}),
            activity.get(seqn, {}),
            mcq.get(seqn, {}),
            diq.get(seqn, {}),
            alq.get(seqn, {}),
            smq.get(seqn, {}),
            rx.get(seqn, []),
        )
        target_symptoms = SymptomState(gi=_gi_symptoms(bhq[seqn]), mh=_mh_symptoms(dpq[seqn]))
        baseline_symptoms = _neutral_symptoms(target_symptoms)
        observations = [
            PatientObservation(
                time_index=1,
                food=_aggregate_nhanes_day_from_iff(
                    seqn,
                    1,
                    dr1_iff_by_seqn.get(seqn, []),
                    codebook,
                    foodb_items,
                    foodb_exact,
                    foodb_token_index,
                    foodb_tokens_by_index,
                    dr1[seqn],
                ),
                symptoms=baseline_symptoms,
                context=row_context,
            ),
            PatientObservation(
                time_index=2,
                food=_aggregate_nhanes_day_from_iff(
                    seqn,
                    2,
                    dr2_iff_by_seqn.get(seqn, []),
                    codebook,
                    foodb_items,
                    foodb_exact,
                    foodb_token_index,
                    foodb_tokens_by_index,
                    dr2[seqn],
                ),
                symptoms=target_symptoms,
                context=row_context,
            ),
        ]
        trajectories.append(PatientTrajectory(patient_id=str(seqn), observations=observations))
        if max_patients is not None and len(trajectories) >= max_patients:
            break

    return trajectories


def load_augmented_population_dataset(
    nhanes_root_dir: str | Path = DEFAULT_NHANES_ROOT,
    ai4fooddb_root_dir: str | Path = DEFAULT_AI4FOODDB_ROOT,
    foodnextdb_root_dir: str | Path = DEFAULT_FOODNEXTDB_ROOT,
    foodb_root_dir: str | Path = DEFAULT_FOODB_ROOT,
    max_nhanes_patients: int | None = None,
    max_ai4fooddb_patients: int | None = None,
    temporal_ai4fooddb: bool = False,
) -> list[PatientTrajectory]:
    if temporal_ai4fooddb:
        ai4fooddb_trajectories = load_ai4fooddb_temporal_population_dataset(
            ai4fooddb_root_dir,
            foodnextdb_root_dir,
            max_patients=max_ai4fooddb_patients,
        )
    else:
        ai4fooddb_trajectories = load_ai4fooddb_population_dataset(
            ai4fooddb_root_dir,
            max_patients=max_ai4fooddb_patients,
        )
    return [
        *load_nhanes_population_dataset(nhanes_root_dir, max_patients=max_nhanes_patients, foodb_root=foodb_root_dir),
        *ai4fooddb_trajectories,
    ]


def load_flaredown_population_dataset(
    root_path: str | Path = DEFAULT_FLAREDOWN_ROOT,
    *,
    max_patients: int | None = None,
    min_observations: int = 2,
    gi_conditions_only: bool = True,
) -> list[PatientTrajectory]:
    """Load Flaredown check-ins as longitudinal trigger -> symptom trajectories.

    The Flaredown export contains self-tracked symptoms, foods, tags, and other
    contextual signals. This loader treats GI/MH symptom rows as observed labels,
    keeps food and food-like trigger tags as coarse exposure variables, and
    preserves non-food tags/weather/treatment counts as context.
    """

    csv_path = Path(root_path).expanduser()
    if not csv_path.exists():
        raise FileNotFoundError(f"Flaredown CSV not found at {csv_path}.")

    user_profiles: dict[str, dict[str, object]] = {}
    eligible_order: list[str] = []
    eligible_seen: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            user_id = str(row.get("user_id") or "").strip()
            if not user_id:
                continue
            profile = user_profiles.setdefault(
                user_id,
                {
                    "age": 0.0,
                    "sex": "",
                    "country": "",
                    "conditions": set(),
                },
            )
            if not profile["age"]:
                profile["age"] = _safe_float(row.get("age"), 0.0)
            if not profile["sex"]:
                profile["sex"] = _flaredown_normalize_label(row.get("sex"))
            if not profile["country"]:
                profile["country"] = str(row.get("country") or "").strip().upper()
            if str(row.get("trackable_type") or "") != "Condition":
                continue
            condition_name = _flaredown_normalize_label(row.get("trackable_name"))
            if not condition_name:
                continue
            cast_conditions = profile["conditions"]
            if isinstance(cast_conditions, set):
                cast_conditions.add(condition_name)
            if gi_conditions_only and condition_name in FLAREDOWN_GI_CONDITION_TERMS and user_id not in eligible_seen:
                eligible_seen.add(user_id)
                eligible_order.append(user_id)

    if gi_conditions_only:
        selected_user_ids = eligible_order
    else:
        selected_user_ids = sorted(user_profiles)
    selected_users = set(selected_user_ids)

    records: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            user_id = str(row.get("user_id") or "").strip()
            if user_id not in selected_users:
                continue
            checkin_date = str(row.get("checkin_date") or "").strip()
            if not checkin_date:
                continue
            daily = records[user_id].setdefault(
                checkin_date,
                {
                    "foods": set(),
                    "tags": set(),
                    "weather": set(),
                    "gi": {},
                    "mh": {},
                    "treatment_count": 0.0,
                },
            )
            trackable_type = str(row.get("trackable_type") or "")
            trackable_name = str(row.get("trackable_name") or "").strip()
            normalized_name = _flaredown_normalize_label(trackable_name)
            if trackable_type == "Food":
                cast_foods = daily["foods"]
                if isinstance(cast_foods, set) and normalized_name:
                    cast_foods.add(trackable_name)
            elif trackable_type == "Tag":
                if normalized_name in FLAREDOWN_FOOD_LIKE_TAGS:
                    cast_foods = daily["foods"]
                    if isinstance(cast_foods, set):
                        cast_foods.add(trackable_name)
                else:
                    cast_tags = daily["tags"]
                    if isinstance(cast_tags, set) and normalized_name:
                        cast_tags.add(trackable_name)
            elif trackable_type == "Weather":
                cast_weather = daily["weather"]
                if isinstance(cast_weather, set) and normalized_name:
                    cast_weather.add(trackable_name or str(row.get("trackable_value") or ""))
            elif trackable_type == "Treatment":
                daily["treatment_count"] = float(daily.get("treatment_count", 0.0)) + 1.0
            elif trackable_type == "Symptom":
                severity = _flaredown_severity(row.get("trackable_value"))
                if severity is None or not normalized_name:
                    continue
                if normalized_name in _FLAREDOWN_GI_ALIAS_TO_SYMPTOM:
                    symptom = _FLAREDOWN_GI_ALIAS_TO_SYMPTOM[normalized_name]
                    cast_gi = daily["gi"]
                    if isinstance(cast_gi, dict):
                        cast_gi[symptom] = max(float(cast_gi.get(symptom, 0.0)), severity)
                if normalized_name in _FLAREDOWN_MH_ALIAS_TO_SYMPTOM:
                    symptom = _FLAREDOWN_MH_ALIAS_TO_SYMPTOM[normalized_name]
                    cast_mh = daily["mh"]
                    if isinstance(cast_mh, dict):
                        cast_mh[symptom] = max(float(cast_mh.get(symptom, 0.0)), severity)

    trajectories: list[PatientTrajectory] = []
    for user_id in selected_user_ids:
        profile = user_profiles.get(user_id, {})
        user_days = records.get(user_id, {})
        observations: list[PatientObservation] = []
        for time_index, checkin_date in enumerate(sorted(user_days), start=1):
            daily = user_days[checkin_date]
            foods = set(daily.get("foods", set()))
            tags = set(daily.get("tags", set()))
            weather = set(daily.get("weather", set()))
            gi = dict(daily.get("gi", {}))
            mh = dict(daily.get("mh", {}))
            compounds = _flaredown_food_compounds(foods)
            if not compounds and not gi and not mh and not tags and not weather:
                continue
            conditions = profile.get("conditions", set())
            is_female = _flaredown_normalize_label(profile.get("sex")) == "female"
            is_ibs = False
            is_ibd = False
            if isinstance(conditions, set):
                is_ibs = bool({"ibs", "irritable bowel syndrome"} & conditions)
                is_ibd = bool({"crohn s disease", "crohn disease", "ulcerative colitis", "ibd"} & conditions)
            context_values = {
                **_cohort_context_flags("flaredown"),
                **_label_provenance_flags(gi_observed=bool(gi), mh_observed=bool(mh)),
                "age_years": _safe_float(profile.get("age"), 0.0),
                "female": 1.0 if is_female else 0.0,
                "flaredown_food_trigger_count": float(len(foods)),
                "flaredown_context_tag_count": float(len(tags)),
                "flaredown_treatment_count": float(daily.get("treatment_count", 0.0)),
                "flaredown_has_gi_condition_history": 1.0 if isinstance(conditions, set) and bool(conditions & FLAREDOWN_GI_CONDITION_TERMS) else 0.0,
                "flaredown_has_ibs_history": 1.0 if is_ibs else 0.0,
                "flaredown_has_ibd_history": 1.0 if is_ibd else 0.0,
                **_flaredown_context_flags(tags, weather),
            }
            observations.append(
                PatientObservation(
                    time_index=time_index,
                    food=FoodItem(
                        food_id=f"flaredown::{user_id}::{checkin_date}",
                        name=f"Flaredown check-in {checkin_date}",
                        compounds=compounds,
                        metadata={
                            "source": "Flaredown",
                            "checkin_date": checkin_date,
                            "foods": "|".join(sorted(foods)),
                            "country": str(profile.get("country") or ""),
                        },
                    ),
                    symptoms=SymptomState(gi=gi, mh=mh),
                    context=ContextFeatures(values=context_values),
                )
            )
        if len(observations) < min_observations:
            continue
        trajectories.append(PatientTrajectory(patient_id=f"flaredown::{user_id}", observations=observations))
    if max_patients is not None:
        return trajectories[:max_patients]
    return trajectories


def write_population_dataset_json(
    trajectories: list[PatientTrajectory],
    path: str | Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(trajectory) for trajectory in trajectories]
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_XLSX_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_XLSX_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return [
        "".join(text.text or "" for text in item.iter(f"{_XLSX_NS}t"))
        for item in root.findall(f"{_XLSX_NS}si")
    ]


def _xlsx_sheet_targets(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    rel_map = {
        relationship.attrib["Id"]: relationship.attrib["Target"]
        for relationship in relationships.findall(f"{_XLSX_PKG_REL_NS}Relationship")
    }
    sheets: list[tuple[str, str]] = []
    sheets_element = workbook.find(f"{_XLSX_NS}sheets")
    if sheets_element is None:
        return sheets
    for sheet in sheets_element:
        target = rel_map.get(sheet.attrib[f"{_XLSX_REL_NS}id"])
        if target is None:
            continue
        normalized_target = target if target.startswith("xl/") else f"xl/{target.lstrip('/')}"
        sheets.append((sheet.attrib["name"], normalized_target))
    return sheets


def _xlsx_sheet_rows(archive: zipfile.ZipFile, target: str, shared_strings: list[str]) -> list[list[str]]:
    root = ET.fromstring(archive.read(target))
    rows: list[list[str]] = []
    for row in root.findall(f".//{_XLSX_NS}sheetData/{_XLSX_NS}row"):
        values: list[str] = []
        for cell in row.findall(f"{_XLSX_NS}c"):
            reference = cell.attrib.get("r", "")
            column_letters = "".join(character for character in reference if character.isalpha())
            if column_letters:
                column_index = 0
                for character in column_letters:
                    column_index = column_index * 26 + (ord(character.upper()) - ord("A") + 1)
                while len(values) < column_index - 1:
                    values.append("")
            value = cell.find(f"{_XLSX_NS}v")
            if value is None:
                values.append("")
                continue
            if cell.attrib.get("t") == "s":
                values.append(shared_strings[int(value.text)])
            else:
                values.append(value.text or "")
        rows.append(values)
    return rows


def _normalize_ibs_alias(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        return str(int(float(text)))
    return text


def _ibs_aliases(value: object) -> set[str]:
    normalized = _normalize_ibs_alias(value)
    if not normalized:
        return set()
    aliases: set[str] = set()
    if normalized.isdigit():
        aliases.add(normalized)
    sample_match = re.match(r"^(\d+)\.T\.", normalized)
    if sample_match:
        aliases.add(normalized)
        aliases.add(sample_match.group(1))
    biopsy_match = re.match(r"^(\d+)-\d+$", normalized)
    if biopsy_match:
        aliases.add(normalized)
        aliases.add(biopsy_match.group(1))
    prefixed_biopsy_match = re.match(r"^1000(\d+)$", normalized)
    if prefixed_biopsy_match:
        aliases.add(prefixed_biopsy_match.group(1))
    return aliases


def _choose_ibs_canonical_id(aliases: set[str]) -> str | None:
    if not aliases:
        return None
    digit_aliases = sorted((alias for alias in aliases if alias.isdigit()), key=lambda alias: (-len(alias), alias))
    if digit_aliases:
        return digit_aliases[0]
    return sorted(aliases)[0]


def _xlsx_dict_rows(
    path: str | Path,
    *,
    sheet_name: str | None = None,
) -> list[dict[str, str]]:
    workbook_path = Path(path)
    if not workbook_path.exists():
        return []
    with zipfile.ZipFile(workbook_path) as archive:
        shared_strings = _xlsx_shared_strings(archive)
        targets = _xlsx_sheet_targets(archive)
        if not targets:
            return []
        if sheet_name is None:
            target = targets[0][1]
        else:
            target = next((sheet_target for name, sheet_target in targets if name == sheet_name), None)
            if target is None:
                return []
        rows = _xlsx_sheet_rows(archive, target, shared_strings)
    if not rows:
        return []
    header = [str(value) for value in rows[0]]
    results: list[dict[str, str]] = []
    for row in rows[1:]:
        results.append(
            {
                header[index]: str(row[index]) if index < len(row) else ""
                for index in range(len(header))
            }
        )
    return results


def _ibs_normalize_feature_name(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value).strip().casefold())
    return normalized.strip("_")


def _ibs_optional_float(value: object) -> float | None:
    text = str(value or "").strip()
    if not text or text.casefold() in {"na", "nd", "nan"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _ibs_is_flare(value: str) -> bool:
    normalized = str(value or "").strip().casefold()
    return "flare" in normalized and "non" not in normalized


def _ibs_timepoint_value(sample_id: str, raw_timepoint: object) -> float:
    sample_text = str(sample_id or "").strip()
    raw_text = str(raw_timepoint or "").strip()
    flare_offset = 0.5 if _ibs_is_flare(sample_text) or _ibs_is_flare(raw_text) else 0.0
    for candidate in (raw_text, sample_text):
        match = re.search(r"(?:\.T\.|v)(\d+)", candidate)
        if match:
            return float(match.group(1)) + flare_offset
        numeric = _ibs_optional_float(candidate)
        if numeric is not None:
            return numeric + flare_offset
    return 0.0 + flare_offset


def _ibs_build_alias_lookup(root_dir: str | Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for row in _xlsx_dict_rows(Path(root_dir) / "Supplementary data IV source data Tryptophan metabolomics.xlsx"):
        subject_id = _normalize_ibs_alias(row.get("SubjectID"))
        if not subject_id:
            continue
        for field in ("SubjectID", "ID_on_tube", "SampleID"):
            for alias in _ibs_aliases(row.get(field)):
                lookup[alias] = subject_id
    for patient_id in extract_ibs_multi_omics_patient_ids(root_dir):
        lookup.setdefault(patient_id, patient_id)
    return lookup


def _ibs_canonical_patient_id(alias_lookup: dict[str, str], *values: object) -> str | None:
    aliases: set[str] = set()
    for value in values:
        aliases.update(_ibs_aliases(value))
    if not aliases:
        return None
    for alias in sorted(aliases, key=lambda item: (-len(item), item)):
        canonical = alias_lookup.get(alias)
        if canonical:
            return canonical
    return _choose_ibs_canonical_id(aliases)


def _ibs_extract_feature_values(
    row: dict[str, str],
    *,
    excluded: set[str],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for name, raw_value in row.items():
        if name in excluded:
            continue
        value = _ibs_optional_float(raw_value)
        if value is None:
            continue
        features[_ibs_normalize_feature_name(name)] = max(value, 0.0)
    return features


def _ibs_quantile(values: list[float], quantile: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * quantile))))
    return ordered[index]


def _ibs_scale_compounds(records: dict[str, dict[str, dict[str, object]]]) -> None:
    values_by_feature: dict[str, list[float]] = defaultdict(list)
    for samples in records.values():
        for record in samples.values():
            for name, value in dict(record.get("compounds", {})).items():
                if value > 0.0:
                    values_by_feature[name].append(value)
    scales = {
        name: max(_ibs_quantile(values, 0.95), 1e-6)
        for name, values in values_by_feature.items()
    }
    for samples in records.values():
        for record in samples.values():
            compounds = dict(record.get("compounds", {}))
            record["compounds"] = {
                name: _clip01(log(1.0 + value) / log(1.0 + scales.get(name, 1.0)))
                for name, value in compounds.items()
                if value > 0.0
            }


def _ibs_proxy_symptoms(
    *,
    cohort_label: str,
    flare: bool,
    compounds: dict[str, float],
) -> SymptomState:
    normalized = str(cohort_label or "").strip().casefold()
    healthy = "healthy" in normalized
    ibs_c = "ibs_c" in normalized or "ibs-c" in normalized
    ibs_d = "ibs_d" in normalized or "ibs-d" in normalized

    constipation = 0.05 if healthy else 0.75 if ibs_c else 0.15 if ibs_d else 0.45
    diarrhea = 0.05 if healthy else 0.75 if ibs_d else 0.15 if ibs_c else 0.45
    irregularity = 0.05 if healthy else 0.65
    flare_boost = 0.15 if flare else 0.0
    constipation = _clip01(constipation + flare_boost * 0.5)
    diarrhea = _clip01(diarrhea + flare_boost * 0.8)
    bowel_urgency = _clip01(0.7 * diarrhea + 0.2 * flare_boost)
    abnormal_stool = _clip01(max(constipation, diarrhea))
    irregularity = _clip01(max(irregularity, abnormal_stool))

    stress_features = (
        compounds.get("kynurenine_no_is", 0.0)
        + compounds.get("anthranilate_pg_mg", 0.0)
        + compounds.get("ifng", 0.0)
        + compounds.get("il_18", 0.0)
        + compounds.get("tnf_a", 0.0)
    )
    protective_features = 0.5 * compounds.get("serotonin", 0.0) + 0.5 * compounds.get("melatonin_pg_mg", 0.0)
    stress_level = _clip01(
        (0.15 if not healthy else 0.0)
        + (0.2 if flare else 0.0)
        + 0.35 * stress_features
        + 0.15 * max(0.0, 1.0 - protective_features)
    )

    return SymptomState(
        gi={
            "bowel_urgency": bowel_urgency,
            "constipation": constipation,
            "diarrhea": diarrhea,
            "abnormal_stool_form": abnormal_stool,
            "bowel_frequency_irregular": irregularity,
        },
        mh={"stress_level": 1.0 if stress_level >= 0.45 else 0.0},
    )


def load_ibs_multi_omics_population_dataset(
    root_dir: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    *,
    min_observations: int = 2,
) -> list[PatientTrajectory]:
    """Load IBS multi-omics trajectories using metabolomics/cytokine proxy labels.

    This loader currently integrates the metabolomics and cytokine workbooks and
    derives GI/MH proxy labels from cohort subtype, flare markers, and selected
    inflammatory / tryptophan-related features. The sparse microbiome matrices
    are intentionally excluded from this first transfer-learning pipeline.
    """

    root = Path(root_dir).expanduser()
    alias_lookup = _ibs_build_alias_lookup(root)
    records: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    serum_context: dict[str, dict[str, float]] = defaultdict(dict)

    def get_record(patient_id: str, sample_id: str, raw_timepoint: object, cohort: str) -> dict[str, object]:
        patient_records = records[patient_id]
        record = patient_records.setdefault(
            sample_id,
            {
                "sample_id": sample_id,
                "time_value": _ibs_timepoint_value(sample_id, raw_timepoint),
                "cohort": cohort,
                "flare": _ibs_is_flare(sample_id),
                "context": {},
                "compounds": {},
            },
        )
        if cohort and not record.get("cohort"):
            record["cohort"] = cohort
        record["time_value"] = _ibs_timepoint_value(sample_id, raw_timepoint)
        return record

    trp_path = root / "Supplementary data IV source data Tryptophan metabolomics.xlsx"
    for row in _xlsx_dict_rows(trp_path):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("SubjectID"), row.get("ID_on_tube"), row.get("SampleID"))
        if patient_id is None:
            continue
        sample_id = str(row.get("SampleID") or f"{row.get('ID_on_tube', '')}.T.{row.get('time_point', '')}").strip()
        record = get_record(patient_id, sample_id, row.get("time_point"), str(row.get("Cohort") or ""))
        record["context"].update(
            {
                "subject_numeric_id": _ibs_optional_float(row.get("SubjectID")) or 0.0,
                "tube_id": _ibs_optional_float(row.get("ID_on_tube")) or 0.0,
            }
        )
        record["compounds"].update(
            _ibs_extract_feature_values(
                row,
                excluded={"BIOME_ID_nr", "Cohort", "SubjectID", "time_point", "alt_name", "ID_on_tube", "SampleID"},
            )
        )

    bile_path = root / "Supplementary data V source data bile acid metabolomics.xlsx"
    for row in _xlsx_dict_rows(bile_path):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("ID_on_tube"), row.get("SampleID"))
        if patient_id is None:
            continue
        sample_id = str(row.get("SampleID") or f"{row.get('ID_on_tube', '')}.T.{row.get('Time point', '')}").strip()
        record = get_record(patient_id, sample_id, row.get("Time point"), str(row.get("Group") or ""))
        record["flare"] = bool(record.get("flare")) or _ibs_is_flare(str(row.get("Flare") or ""))
        if (age := _ibs_optional_float(row.get("Age"))) is not None:
            record["context"]["age_years"] = age
        if (bmi := _ibs_optional_float(row.get("BMI"))) is not None:
            record["context"]["bmi_kg_m2"] = bmi
        gender = str(row.get("Gender") or "").strip().casefold()
        record["context"]["female"] = 1.0 if gender == "f" else 0.0
        record["compounds"].update(
            _ibs_extract_feature_values(
                row,
                excluded={"ID_on_tube", "Time point", "Flare", "Group", "Age", "BMI", "Gender", "SampleID"},
            )
        )

    nmr_path = root / "Supplementary data II source data NMR metabolomics.xlsx"
    for row in _xlsx_dict_rows(nmr_path):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("ID_on_tube"))
        if patient_id is None:
            continue
        sample_id = f"{_normalize_ibs_alias(row.get('ID_on_tube'))}.T.{_normalize_ibs_alias(row.get('Time point'))}"
        record = get_record(patient_id, sample_id, row.get("Time point"), str(row.get("Diagnosis") or ""))
        gender = str(row.get("Gender") or "").strip().casefold()
        if gender:
            record["context"]["female"] = 1.0 if gender == "f" else 0.0
        record["compounds"].update(
            _ibs_extract_feature_values(
                row,
                excluded={"Matlab_no", "ID_on_tube", "Time point", "Gender", "Gender code", "Diagnosis", "Group"},
            )
        )

    gcms_path = root / "Supplementary data III source data GC-MS biopsy.xlsx"
    for row in _xlsx_dict_rows(gcms_path):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("Patient ID"))
        if patient_id is None:
            continue
        sample_id = f"{patient_id}.T.{_normalize_ibs_alias(row.get('Visit number'))}"
        record = get_record(patient_id, sample_id, row.get("Visit number"), str(row.get("Cohort") or ""))
        record["compounds"].update(
            _ibs_extract_feature_values(
                row,
                excluded={"Cohort", "Patient ID", "Visit number", "Sample"},
            )
        )

    cytokine_biopsy = root / "Supplementary data VI Cytokines.xlsx"
    for row in _xlsx_dict_rows(cytokine_biopsy, sheet_name="biopsy"):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("Patient"))
        if patient_id is None:
            continue
        variable = _ibs_normalize_feature_name(row.get("variable", ""))
        value = _ibs_optional_float(row.get("value"))
        if not variable or value is None:
            continue
        sample_id = f"{patient_id}.T.{_normalize_ibs_alias(row.get('Timepoint'))}"
        record = get_record(patient_id, sample_id, row.get("Timepoint"), str(row.get("Cohort") or ""))
        record["compounds"][variable] = max(value, 0.0)

    for row in _xlsx_dict_rows(cytokine_biopsy, sheet_name="serum"):
        patient_id = _ibs_canonical_patient_id(alias_lookup, row.get("Patient"))
        if patient_id is None:
            continue
        variable = _ibs_normalize_feature_name(row.get("variable", ""))
        value = _ibs_optional_float(row.get("value"))
        if not variable or value is None:
            continue
        serum_context[patient_id][f"serum_{variable}"] = max(value, 0.0)

    _ibs_scale_compounds(records)

    trajectories: list[PatientTrajectory] = []
    for patient_id, sample_records in sorted(records.items()):
        observations: list[PatientObservation] = []
        for time_index, record in enumerate(
            sorted(
                sample_records.values(),
                key=lambda item: (float(item.get("time_value", 0.0)), str(item.get("sample_id", ""))),
            ),
            start=1,
        ):
            compounds = dict(record.get("compounds", {}))
            if not compounds:
                continue
            cohort = str(record.get("cohort") or "")
            flare = bool(record.get("flare"))
            symptoms = _ibs_proxy_symptoms(cohort_label=cohort, flare=flare, compounds=compounds)
            context_values = {
                **_cohort_context_flags("ibs_multi_omics"),
                **_label_provenance_flags(gi_observed=False, mh_observed=False),
                "ibs_flare": 1.0 if flare else 0.0,
                "ibs_healthy": 1.0 if "healthy" in cohort.casefold() else 0.0,
                "ibs_c": 1.0 if "ibs_c" in cohort.casefold() or "ibs-c" in cohort.casefold() else 0.0,
                "ibs_d": 1.0 if "ibs_d" in cohort.casefold() or "ibs-d" in cohort.casefold() else 0.0,
                "ibs_timepoint": float(record.get("time_value", 0.0)),
                **{key: float(value) for key, value in serum_context.get(patient_id, {}).items()},
                **{key: float(value) for key, value in dict(record.get("context", {})).items()},
            }
            observations.append(
                PatientObservation(
                    time_index=time_index,
                    food=FoodItem(
                        food_id=f"ibs_multi_omics::{patient_id}::{record['sample_id']}",
                        name=f"IBS multi-omics {record['sample_id']}",
                        compounds=compounds,
                        metadata={
                            "source": "IBS_multi_omics",
                            "sample_id": str(record["sample_id"]),
                            "cohort": cohort,
                        },
                    ),
                    symptoms=symptoms,
                    context=ContextFeatures(values=context_values),
                )
            )
        if len(observations) < min_observations:
            continue
        trajectories.append(PatientTrajectory(patient_id=f"ibs_multi_omics::{patient_id}", observations=observations))
    return trajectories


def extract_ibs_multi_omics_patient_ids(
    root_dir: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
) -> list[str]:
    root = Path(root_dir).expanduser()
    workbooks = sorted(root.glob("*.xlsx"))
    if not workbooks:
        raise FileNotFoundError(f"No IBS multi-omics .xlsx workbooks found under {root}.")

    parent: dict[str, str] = {}
    observed_aliases: set[str] = set()

    def find(alias: str) -> str:
        parent.setdefault(alias, alias)
        if parent[alias] != alias:
            parent[alias] = find(parent[alias])
        return parent[alias]

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    identifier_columns = {
        "subjectid",
        "patient",
        "patient id",
        "id_on_tube",
        "id on tube",
        "sampleid",
        "sample",
    }

    for workbook_path in workbooks:
        with zipfile.ZipFile(workbook_path) as archive:
            shared_strings = _xlsx_shared_strings(archive)
            for _sheet_name, target in _xlsx_sheet_targets(archive):
                rows = _xlsx_sheet_rows(archive, target, shared_strings)
                if not rows:
                    continue
                header = rows[0]
                for value in header:
                    aliases = _ibs_aliases(value)
                    observed_aliases.update(aliases)
                    alias_list = sorted(aliases)
                    for alias in alias_list[1:]:
                        union(alias_list[0], alias)
                normalized_header = [str(value).strip().casefold() for value in header]
                for row in rows[1:]:
                    alias_group: set[str] = set()
                    for name, value in zip(normalized_header, row, strict=False):
                        if name not in identifier_columns:
                            continue
                        aliases = _ibs_aliases(value)
                        alias_group.update(aliases)
                        observed_aliases.update(aliases)
                    alias_list = sorted(alias_group)
                    for alias in alias_list[1:]:
                        union(alias_list[0], alias)

    components: dict[str, set[str]] = defaultdict(set)
    for alias in observed_aliases:
        components[find(alias)].add(alias)

    canonical_ids = {
        canonical
        for aliases in components.values()
        if (canonical := _choose_ibs_canonical_id(aliases)) is not None
    }
    return sorted(canonical_ids)


def write_ibs_multi_omics_split_manifest(
    path: str | Path,
    *,
    root_dir: str | Path = DEFAULT_IBS_MULTI_OMICS_ROOT,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    seed: int = 0,
) -> Path:
    from .evaluation import train_test_split_by_patient

    trajectories = load_ibs_multi_omics_population_dataset(root_dir)
    train, validation, test = train_test_split_by_patient(
        trajectories,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        seed=seed,
    )
    patient_ids = sorted(trajectory.patient_id.split("::", 1)[-1] for trajectory in trajectories)
    payload = {
        "dataset_root": str(Path(root_dir).expanduser()),
        "patient_count": len(patient_ids),
        "train_ratio": train_ratio,
        "validation_ratio": validation_ratio,
        "test_ratio": max(0.0, 1.0 - train_ratio - validation_ratio),
        "seed": seed,
        "patient_ids": patient_ids,
        "train_patients": sorted(trajectory.patient_id.split("::", 1)[-1] for trajectory in train),
        "validation_patients": sorted(trajectory.patient_id.split("::", 1)[-1] for trajectory in validation),
        "test_patients": sorted(trajectory.patient_id.split("::", 1)[-1] for trajectory in test),
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage DIGEST proposal datasets into a local data directory.")
    parser.add_argument(
        "--root",
        default=str(default_data_root()),
        help="Destination root directory. Defaults to ~/data.",
    )
    parser.add_argument(
        "--slug",
        action="append",
        dest="slugs",
        help="Dataset slug to stage. Repeat for multiple datasets. Defaults to all.",
    )
    parser.add_argument(
        "--write-ibs-split-manifest",
        default=None,
        help="Optional path to write a patient-level train/validation/test manifest for the IBS multi-omics workbooks.",
    )
    parser.add_argument(
        "--ibs-root",
        default=str(DEFAULT_IBS_MULTI_OMICS_ROOT),
        help="Root directory containing the IBS multi-omics Excel workbooks.",
    )
    parser.add_argument(
        "--ibs-train-ratio",
        type=float,
        default=0.7,
        help="Train ratio for the IBS patient-level split manifest.",
    )
    parser.add_argument(
        "--ibs-validation-ratio",
        type=float,
        default=0.15,
        help="Validation ratio for the IBS patient-level split manifest.",
    )
    parser.add_argument(
        "--ibs-seed",
        type=int,
        default=0,
        help="Random seed for the IBS patient-level split manifest.",
    )
    args = parser.parse_args(argv)

    if args.write_ibs_split_manifest:
        manifest_path = write_ibs_multi_omics_split_manifest(
            args.write_ibs_split_manifest,
            root_dir=args.ibs_root,
            train_ratio=args.ibs_train_ratio,
            validation_ratio=args.ibs_validation_ratio,
            seed=args.ibs_seed,
        )
        print(f"wrote IBS split manifest: {manifest_path}")
        if not args.slugs:
            return 0

    slugs = args.slugs or [record.slug for record in PROPOSAL_DATASETS]
    results = [stage_dataset(slug, root_dir=args.root) for slug in slugs]
    for result in results:
        print(result.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
