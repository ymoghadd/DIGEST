#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-/home/ubuntu/data}"
PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/full_analysis_coupling_v2}"
FLAREDOWN_OUTPUT_DIR="${FLAREDOWN_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb_coupling_v2_multi_seed}"
IBS_OUTPUT_DIR="${IBS_OUTPUT_DIR:-$ROOT_DATA_DIR/IBS_multi_omics}"
FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
IBS_SPLIT_MANIFEST="${IBS_SPLIT_MANIFEST:-$IBS_OUTPUT_DIR/patient_split_manifest.json}"
MODEL_SEEDS="${MODEL_SEEDS:-0,1,2}"
FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
IBS_SPLIT_SEED="${IBS_SPLIT_SEED:-0}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-40}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
USE_LLM_TRAIN="${USE_LLM_TRAIN:-0}"
LLM_PREFERENCE_WEIGHT="${LLM_PREFERENCE_WEIGHT:-0.2}"

PRETRAIN_MODEL_PATH="$PRETRAIN_OUTPUT_DIR/best_model.json"
AGGREGATE_OUTPUT_PATH="${AGGREGATE_OUTPUT_PATH:-$IBS_OUTPUT_DIR/flaredown_external_compare_coupling_v2_aggregate.json}"

echo "[1/5] Pretraining temporal AI4FoodDB model"
python -m gbdt.analysis \
  --output-dir "$PRETRAIN_OUTPUT_DIR" \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --epochs "$PRETRAIN_EPOCHS"

echo "[2/5] Multi-seed Flaredown fine-tuning"
transfer_cmd=(
  python -m gbdt.transfer
  --pretrained-model "$PRETRAIN_MODEL_PATH"
  --target-cohort flaredown
  --flaredown-root "$FLAREDOWN_ROOT"
  --split-seed "$FLAREDOWN_SPLIT_SEED"
  --model-seeds "$MODEL_SEEDS"
  --output-dir "$FLAREDOWN_OUTPUT_DIR"
  --epochs "$FINETUNE_EPOCHS"
  --learning-rate "$LEARNING_RATE"
  --prior-strength "$PRIOR_STRENGTH"
)
if [[ "$USE_LLM_TRAIN" == "1" ]]; then
  transfer_cmd+=(--llm-train --llm-preference-weight "$LLM_PREFERENCE_WEIGHT")
fi
"${transfer_cmd[@]}"

echo "[3/5] Writing IBS split manifest"
python -m gbdt.data_sources \
  --write-ibs-split-manifest "$IBS_SPLIT_MANIFEST" \
  --ibs-root "$IBS_ROOT" \
  --ibs-train-ratio 0.7 \
  --ibs-validation-ratio 0.15 \
  --ibs-seed "$IBS_SPLIT_SEED"

echo "[4/5] Evaluating each Flaredown seed on IBS"
IFS=',' read -r -a seed_array <<< "$MODEL_SEEDS"
compare_args=()
for seed in "${seed_array[@]}"; do
  seed="$(echo "$seed" | xargs)"
  compare_output="$IBS_OUTPUT_DIR/flaredown_external_compare_seed_${seed}.json"
  python -m gbdt.transfer_eval compare \
    --model "$FLAREDOWN_OUTPUT_DIR/model_seed_${seed}/best_model.json" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$compare_output"
  compare_args+=(--compare "$compare_output")
done

echo "[5/5] Aggregating compare runs"
python -m gbdt.transfer_eval aggregate-compare \
  "${compare_args[@]}" \
  --output "$AGGREGATE_OUTPUT_PATH"

echo "Pipeline complete"
echo "Pretrained model: $PRETRAIN_MODEL_PATH"
echo "Fine-tune suite: $FLAREDOWN_OUTPUT_DIR"
echo "Aggregate IBS comparison: $AGGREGATE_OUTPUT_PATH"
