#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"

PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/pathway_only_pretrain}"
FLAREDOWN_OUTPUT_DIR="${FLAREDOWN_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb}"
FLAREDOWN_COMPARE_OUTPUT="${FLAREDOWN_COMPARE_OUTPUT:-$FLAREDOWN_OUTPUT_DIR/compare_flaredown.json}"

IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
IBS_OUTPUT_DIR="${IBS_OUTPUT_DIR:-$ROOT_DATA_DIR/ibs_eval_from_flaredown}"
IBS_SPLIT_MANIFEST="${IBS_SPLIT_MANIFEST:-$IBS_OUTPUT_DIR/patient_split_manifest.json}"
IBS_COMPARE_OUTPUT="${IBS_COMPARE_OUTPUT:-$IBS_OUTPUT_DIR/compare.json}"
IBS_SCRATCH_OUTPUT_DIR="${IBS_SCRATCH_OUTPUT_DIR:-$IBS_OUTPUT_DIR/scratch}"

FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"

PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-40}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
SCRATCH_EPOCHS="${SCRATCH_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
L1_CROSS_DOMAIN="${L1_CROSS_DOMAIN:-0.0005}"

FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
FLAREDOWN_MODEL_SEED="${FLAREDOWN_MODEL_SEED:-0}"
IBS_SPLIT_SEED="${IBS_SPLIT_SEED:-0}"

RUN_IBS_EXTERNAL="${RUN_IBS_EXTERNAL:-1}"
RUN_IBS_SCRATCH="${RUN_IBS_SCRATCH:-1}"

PRETRAIN_MODEL_PATH="$PRETRAIN_OUTPUT_DIR/best_model.json"
FLAREDOWN_MODEL_PATH="$FLAREDOWN_OUTPUT_DIR/best_model.json"
FLAREDOWN_SUMMARY_PATH="$FLAREDOWN_OUTPUT_DIR/summary.json"
IBS_SCRATCH_MODEL_PATH="$IBS_SCRATCH_OUTPUT_DIR/best_model.json"

mkdir -p "$IBS_OUTPUT_DIR"

echo "[1/6] Pretraining temporal AI4FoodDB model"
python -m digest.analysis \
  --output-dir "$PRETRAIN_OUTPUT_DIR" \
  --ai4fooddb-only \
  --temporal-ai4fooddb \
  --ai4fooddb-root "$AI4FOODDB_ROOT" \
  --foodnextdb-root "$FOODNEXTDB_ROOT" \
  --foodb-root "$FOODB_ROOT" \
  --foodatlas-root "$FOODATLAS_ROOT" \
  --epochs "$PRETRAIN_EPOCHS"

echo "[2/6] Fine-tuning on Flaredown"
python -m digest.transfer \
  --pretrained-model "$PRETRAIN_MODEL_PATH" \
  --target-cohort flaredown \
  --flaredown-root "$FLAREDOWN_ROOT" \
  --split-seed "$FLAREDOWN_SPLIT_SEED" \
  --model-seed "$FLAREDOWN_MODEL_SEED" \
  --output-dir "$FLAREDOWN_OUTPUT_DIR" \
  --epochs "$FINETUNE_EPOCHS" \
  --learning-rate "$LEARNING_RATE" \
  --prior-strength "$PRIOR_STRENGTH" \
  --l1-cross-domain "$L1_CROSS_DOMAIN"

echo "[3/6] Primary evaluation on held-out Flaredown"
python -m digest.transfer_eval compare-flaredown \
  --model "$FLAREDOWN_MODEL_PATH" \
  --summary "$FLAREDOWN_SUMMARY_PATH" \
  --flaredown-root "$FLAREDOWN_ROOT" \
  --output "$FLAREDOWN_COMPARE_OUTPUT"

if [[ "$RUN_IBS_EXTERNAL" != "1" ]]; then
  echo "[4/6] Skipping IBS external evaluation"
  echo "Pipeline complete"
  echo "Pretrained model: $PRETRAIN_MODEL_PATH"
  echo "Flaredown fine-tune: $FLAREDOWN_OUTPUT_DIR"
  echo "Flaredown comparison: $FLAREDOWN_COMPARE_OUTPUT"
  exit 0
fi

echo "[4/6] Writing IBS split manifest"
python -m digest.data_sources \
  --write-ibs-split-manifest "$IBS_SPLIT_MANIFEST" \
  --ibs-root "$IBS_ROOT" \
  --ibs-train-ratio 0.7 \
  --ibs-validation-ratio 0.15 \
  --ibs-seed "$IBS_SPLIT_SEED"

if [[ "$RUN_IBS_SCRATCH" == "1" ]]; then
  echo "[5/6] Training IBS scratch baseline"
  python -m digest.transfer_eval scratch \
    --pretrained-model "$PRETRAIN_MODEL_PATH" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --output-dir "$IBS_SCRATCH_OUTPUT_DIR" \
    --ibs-root "$IBS_ROOT" \
    --epochs "$SCRATCH_EPOCHS" \
    --learning-rate "$LEARNING_RATE" \
    --prior-strength "$PRIOR_STRENGTH" \
    --l1-cross-domain "$L1_CROSS_DOMAIN"

  echo "[6/6] Secondary external evaluation on IBS multi-omics"
  python -m digest.transfer_eval compare \
    --model "$FLAREDOWN_MODEL_PATH" \
    --scratch-model "$IBS_SCRATCH_MODEL_PATH" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$IBS_COMPARE_OUTPUT"
else
  echo "[5/6] Skipping IBS scratch baseline"
  echo "[6/6] Secondary external evaluation on IBS multi-omics"
  python -m digest.transfer_eval compare \
    --model "$FLAREDOWN_MODEL_PATH" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$IBS_COMPARE_OUTPUT"
fi

echo "Pipeline complete"
echo "Pretrained model: $PRETRAIN_MODEL_PATH"
echo "Flaredown fine-tune: $FLAREDOWN_OUTPUT_DIR"
echo "Flaredown comparison: $FLAREDOWN_COMPARE_OUTPUT"
echo "IBS manifest: $IBS_SPLIT_MANIFEST"
echo "IBS comparison: $IBS_COMPARE_OUTPUT"
