# GBDT

Python implementation of the Gut-Brain Diet Twin (GBDT): a patient-specific,
mechanism-aware dietary recommendation system that connects foods to compounds,
compound families, gut-brain pathways, and joint GI / mental health symptom risk.

This implementation now includes:

- explicit domain objects for foods, symptoms, context, and patient histories
- dataset-backed loaders for FoodAtlas, FooDB, NHANES, and AI4FoodDB using the local data roots, including a temporal AI4FoodDB path with FoodNExtDB meal labels
- a mechanistic knowledge graph abstraction with family and pathway priors
- a joint symptom risk model with GI/MH coupling, regularized population training, and per-patient adaptation
- a recommendation engine with counterfactual family attribution and online risk memory
- substitution suggestions and LLM prompt payload generation for recommendation delivery
- causal-analysis helpers for explicit intervention estimates and Rosenbaum-style sensitivity analysis
- a stronger evaluation module with held-out metrics, bootstrap confidence intervals, Wilcoxon-style paired tests, and ablation helpers
- lightweight proposal-aligned baseline proxies for comparison studies
- a proposal-aligned dataset catalog centered on FoodAtlas, FooDB, UK Biobank, NHANES, and AI4FoodDB

It still does not implement:

- causal discovery or full do-calculus identifiability checks
- randomized or truly interventional validation, which is not possible from this repository alone
- a production LLM client or external serving integration
- full literature-faithful reproductions of every named external competitor architecture
- microbiome, bile acid, or food-image infrastructure, which are intentionally framed as future work

## Layout

- `src/gbdt/schemas.py`: core domain data structures
- `src/gbdt/data_sources.py`: dataset catalog, staging, and local FoodAtlas/FooDB/NHANES loaders
- `src/gbdt/knowledge_graph.py`: food to family to pathway aggregation and mechanistic priors
- `src/gbdt/model.py`: joint GI/MH risk model with counterfactual family ablations and adaptation
- `src/gbdt/causal.py`: intervention wrappers and sensitivity analysis helpers
- `src/gbdt/baselines.py`: proposal-aligned baseline model proxies
- `src/gbdt/recommender.py`: recommendation ranking, memory, and explanation layer
- `src/gbdt/evaluation.py`: train/validation/test splitting, ablations, confidence intervals, and significance utilities
- `tests/`: initial unit coverage

## Quick Start

```bash
python -m pip install -e .
python -m pytest
```

Example usage:

```python
from gbdt import (
    MechanisticKnowledgeGraph,
    build_population_model,
    evaluate_model,
    load_augmented_population_dataset,
    load_foodb_food_items,
)

foods = load_foodb_food_items(limit_foods=50)
trajectories = load_augmented_population_dataset(
    max_nhanes_patients=100,
    max_ai4fooddb_patients=50,
)
kg = MechanisticKnowledgeGraph.from_foodb_compounds("~/data/foodb_2020_04_07_json")
model = build_population_model(trajectories, kg)
summary = evaluate_model(trajectories[:20], model)

print(len(foods), summary)
```

CLI:

```bash
gbdt-stage-datasets
gbdt-stage-datasets --root ~/data --slug foodon --slug ai4fooddb
```

Direct-download datasets are fetched automatically. Access-restricted datasets are
given their own subdirectory under `~/data` with a `README.txt` containing the
retrieval instructions.

`load_augmented_population_dataset()` performs cohort pooling, not patient-level
record linkage. NHANES and AI4FoodDB are harmonized into the same
`PatientTrajectory` schema using overlapping demographic, lifestyle, sleep,
activity, and symptom fields.

There are two AI4FoodDB loader modes in this repository:

1. `load_ai4fooddb_population_dataset()`: a coarse, non-temporal two-visit
   loader that represents diet as proxy exposures derived from broad lifestyle
   and intervention fields. It does not ingest DS3 / FoodNExtDB meal labels.
2. `load_ai4fooddb_temporal_population_dataset()`: a day-level loader that
   uses FoodNExtDB meal-image labels for food names, derives GI proxy targets
   from the available longitudinal streams, and uses observed daily stress as
   the mental-health label.

To train, validate, and test on temporal AI4FoodDB only, with the built-in
0.7 / 0.2 / 0.1 patient split and artifact export (`summary.json`,
`test_recommendations.json`, plots, loss logs, and model checkpoint), use:

```bash
python -m gbdt.analysis \
  --output-dir /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs 40
```

If you want pooled NHANES + temporal AI4FoodDB instead, replace
`--ai4fooddb-only` with `--include-ai4fooddb`.

## Direction

Useful next steps are:

1. strengthen FoodAtlas/FooDB entity alignment so NHANES meals map into the same chemical namespace
2. strengthen the current simple optimizer with minibatching, early stopping, and richer priors
3. replace baseline proxies with external-library reproductions where exact fidelity matters
4. connect the prompt layer to an actual LLM client and intervention logging workflow
