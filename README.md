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

## Flaredown Core Training

The preferred dataset role assignment in this repository is now:

1. pretrain on temporal AI4FoodDB to learn structured food representations
2. fine-tune on Flaredown to learn real observed trigger -> GI / MH dynamics
3. evaluate externally on IBS multi-omics to test cross-domain coupling and temporal generalization

Pretrain on temporal AI4FoodDB:

```bash
python -m gbdt.analysis \
  --output-dir /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs 40
```

Fine-tune the pretrained model on Flaredown with its built-in patient-level
0.7 / 0.15 / 0.15 split:

```bash
python -m gbdt.transfer \
  --pretrained-model /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort flaredown \
  --flaredown-root /home/ubuntu/data/FlareDown.csv \
  --split-seed 0 \
  --model-seed 0 \
  --output-dir /home/ubuntu/data/flaredown/finetuned_from_ai4fooddb \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Run the same Flaredown fine-tune across multiple model seeds while keeping the
patient split fixed:

```bash
python -m gbdt.transfer \
  --pretrained-model /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort flaredown \
  --flaredown-root /home/ubuntu/data/FlareDown.csv \
  --split-seed 0 \
  --model-seeds 0,1,2 \
  --output-dir /home/ubuntu/data/flaredown/finetuned_from_ai4fooddb_multi_seed \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

This writes one run per seed under `model_seed_<seed>/` plus an aggregate
`multi_seed_summary.json` in the suite root.

If you want the full retrain + multi-seed fine-tune + IBS evaluation pipeline
in one command, use:

```bash
./scripts/run_coupling_v2_pipeline.sh
```

The script is parameterized through environment variables such as
`ROOT_DATA_DIR`, `MODEL_SEEDS`, `USE_LLM_TRAIN`, `PRETRAIN_EPOCHS`, and
`FINETUNE_EPOCHS`.

Train and evaluate on Flaredown only from scratch if you want a non-transfer
baseline with the same observed-label cohort:

```bash
python -m gbdt.analysis \
  --output-dir /home/ubuntu/data/flaredown/full_analysis \
  --flaredown-only \
  --flaredown-root /home/ubuntu/data/FlareDown.csv \
  --epochs 40
```

## IBS External Validation

IBS remains the external clinical validation cohort. It is not treated as the
main food-supervision source because it lacks explicit per-meal food logs, but
it is useful for checking whether the learned GI <-> MH coupling transfers to an
independent longitudinal clinical regime.

Write the IBS patient-level split manifest:

```bash
python -m gbdt.data_sources \
  --write-ibs-split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --ibs-train-ratio 0.7 \
  --ibs-validation-ratio 0.15 \
  --ibs-seed 0
```

Evaluate the Flaredown-fine-tuned model on the held-out IBS test split:

```bash
python -m gbdt.transfer_eval compare \
  --model /home/ubuntu/data/flaredown/finetuned_from_ai4fooddb/best_model.json \
  --split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output /home/ubuntu/data/IBS_multi_omics/flaredown_external_compare.json
```

Aggregate repeated compare outputs into one summary:

```bash
python -m gbdt.transfer_eval aggregate-compare \
  --compare /home/ubuntu/data/IBS_multi_omics/flaredown_external_compare_model_seed_0.json \
  --compare /home/ubuntu/data/IBS_multi_omics/flaredown_external_compare_model_seed_1.json \
  --compare /home/ubuntu/data/IBS_multi_omics/flaredown_external_compare_model_seed_2.json \
  --output /home/ubuntu/data/IBS_multi_omics/flaredown_external_compare_aggregate.json
```

If you still want the older direct AI4FoodDB -> IBS transfer path for
ablation purposes, it remains available:

```bash
python -m gbdt.transfer \
  --pretrained-model /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --target-cohort ibs_multi_omics \
  --split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output-dir /home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Train the IBS-only scratch baseline on the same patient split:

```bash
python -m gbdt.transfer_eval scratch \
  --pretrained-model /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output-dir /home/ubuntu/data/IBS_multi_omics/scratch_on_ibs_split \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Audit which manifest patients were dropped by the IBS loader because they did
not yield usable trajectories:

```bash
python -m gbdt.transfer_eval audit \
  --split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output /home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/dropped_patient_audit.json
```

Bootstrap confidence intervals on the held-out IBS test set for a trained model:

```bash
python -m gbdt.transfer_eval bootstrap \
  --model /home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/best_model.json \
  --split-manifest /home/ubuntu/data/IBS_multi_omics/patient_split_manifest.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output /home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/test_bootstrap_ci.json \
  --resamples 200 \
  --seed 0
```

Run a multi-seed fine-tuned-vs-scratch suite:

```bash
python -m gbdt.transfer_eval suite \
  --pretrained-model /home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/best_model.json \
  --ibs-root /home/ubuntu/data/IBS_multi_omics \
  --output-dir /home/ubuntu/data/IBS_multi_omics/multi_seed_suite \
  --seeds 0,1,2 \
  --use-llm \
  --epochs 20 \
  --learning-rate 0.001 \
  --prior-strength 0.02
```

Key outputs:

- AI4FoodDB pretraining summary: `/home/ubuntu/data/gbdt_ai4fooddb_temporal/full_analysis_coupling_tuned/summary.json`
- Flaredown fine-tuning summary: `/home/ubuntu/data/flaredown/finetuned_from_ai4fooddb/summary.json`
- Flaredown from-scratch summary: `/home/ubuntu/data/flaredown/full_analysis/summary.json`
- IBS external comparison: `/home/ubuntu/data/IBS_multi_omics/flaredown_external_compare.json`
- IBS direct-transfer summary: `/home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/summary.json`
- IBS scratch summary: `/home/ubuntu/data/IBS_multi_omics/scratch_on_ibs_split/summary.json`
- IBS dropped-patient audit: `/home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/dropped_patient_audit.json`
- IBS bootstrap confidence intervals: `/home/ubuntu/data/IBS_multi_omics/transfer_from_ai4fooddb_temporal/test_bootstrap_ci.json`
- Multi-seed suite summary: `/home/ubuntu/data/IBS_multi_omics/multi_seed_suite/suite_summary.json`
- Per-seed fine-tuned recommendation report: `/home/ubuntu/data/IBS_multi_omics/multi_seed_suite/seed_0/finetuned/test_recommendations.json`
- Per-seed scratch recommendation report: `/home/ubuntu/data/IBS_multi_omics/multi_seed_suite/seed_0/scratch/test_recommendations.json`

If you add `--use-llm`, the recommender will still score foods with the GBDT
model first, then ask a local OpenAI-compatible endpoint to choose among the
top model-ranked candidates using the structured risky/safe family memory,
habitual-food history, and substitution options. Without `--use-llm`, final
recommendation selection remains purely model-driven.

The default local endpoint configuration targets Ollama with `qwen3:8b`:

```bash
ollama pull qwen3:8b
ollama serve
```

Optional environment variables:

- `GBDT_LLM_BASE_URL` default: `http://127.0.0.1:11434/v1`
- `GBDT_LLM_API_KEY` optional for endpoints that require auth

## Direction

Useful next steps are:

1. strengthen FoodAtlas/FooDB entity alignment so NHANES meals map into the same chemical namespace
2. strengthen the current simple optimizer with minibatching, early stopping, and richer priors
3. replace baseline proxies with external-library reproductions where exact fidelity matters
4. connect the prompt layer to an actual LLM client and intervention logging workflow
