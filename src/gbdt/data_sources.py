from __future__ import annotations

import argparse
import ast
import json
import re
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from .schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState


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
        name: 1.0 if _safe_float(row.get(column), 0.0) >= 2.0 else 0.0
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
            **rx_context,
        }
    )


def load_nhanes_population_dataset(
    root_dir: str | Path = DEFAULT_NHANES_ROOT,
    max_patients: int | None = None,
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
    foodb_items, foodb_exact, foodb_token_index, foodb_tokens_by_index = _cached_foodb_food_index(str(DEFAULT_FOODB_ROOT.expanduser()))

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage GBDT proposal datasets into a local data directory.")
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
    args = parser.parse_args(argv)

    slugs = args.slugs or [record.slug for record in PROPOSAL_DATASETS]
    results = [stage_dataset(slug, root_dir=args.root) for slug in slugs]
    for result in results:
        print(result.message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
