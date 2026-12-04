#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"

PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/pretrain_for_flaredown_and_ibs}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-$PRETRAIN_OUTPUT_DIR/best_model.json}"

FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
FLAREDOWN_OUTPUT_DIR="${FLAREDOWN_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb_primary}"
FLAREDOWN_COMPARE_OUTPUT="${FLAREDOWN_COMPARE_OUTPUT:-$FLAREDOWN_OUTPUT_DIR/compare_flaredown.json}"

IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
IBS_OUTPUT_DIR="${IBS_OUTPUT_DIR:-$ROOT_DATA_DIR/ibs_multi_omics/finetuned_from_ai4fooddb_primary}"
IBS_SPLIT_MANIFEST="${IBS_SPLIT_MANIFEST:-$IBS_OUTPUT_DIR/patient_split_manifest.json}"
IBS_COMPARE_OUTPUT="${IBS_COMPARE_OUTPUT:-$IBS_OUTPUT_DIR/compare_ibs.json}"

PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-40}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
L1_CROSS_DOMAIN="${L1_CROSS_DOMAIN:-0.0005}"

FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
FLAREDOWN_MODEL_SEED="${FLAREDOWN_MODEL_SEED:-0}"
FLAREDOWN_MIN_OBSERVATIONS="${FLAREDOWN_MIN_OBSERVATIONS:-2}"
MAX_FLAREDOWN_PATIENTS="${MAX_FLAREDOWN_PATIENTS:-}"

IBS_SPLIT_SEED="${IBS_SPLIT_SEED:-0}"
IBS_TRAIN_RATIO="${IBS_TRAIN_RATIO:-0.7}"
IBS_VALIDATION_RATIO="${IBS_VALIDATION_RATIO:-0.15}"

mkdir -p "$FLAREDOWN_OUTPUT_DIR" "$IBS_OUTPUT_DIR"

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

echo "[2/6] Fine-tuning on Flaredown with patient-level train/validation/test split"
flaredown_cmd=(
  python -m digest.transfer
  --pretrained-model "$PRETRAIN_MODEL_PATH"
  --target-cohort flaredown
  --flaredown-root "$FLAREDOWN_ROOT"
  --output-dir "$FLAREDOWN_OUTPUT_DIR"
  --split-seed "$FLAREDOWN_SPLIT_SEED"
  --model-seed "$FLAREDOWN_MODEL_SEED"
  --flaredown-min-observations "$FLAREDOWN_MIN_OBSERVATIONS"
  --epochs "$FINETUNE_EPOCHS"
  --learning-rate "$LEARNING_RATE"
  --prior-strength "$PRIOR_STRENGTH"
  --l1-cross-domain "$L1_CROSS_DOMAIN"
)
if [[ -n "$MAX_FLAREDOWN_PATIENTS" ]]; then
  flaredown_cmd+=(--max-flaredown-patients "$MAX_FLAREDOWN_PATIENTS")
fi
"${flaredown_cmd[@]}"

echo "[3/6] Evaluating held-out Flaredown test patients"
python -m digest.transfer_eval compare-flaredown \
  --model "$FLAREDOWN_OUTPUT_DIR/best_model.json" \
  --summary "$FLAREDOWN_OUTPUT_DIR/summary.json" \
  --flaredown-root "$FLAREDOWN_ROOT" \
  --output "$FLAREDOWN_COMPARE_OUTPUT"

echo "[4/6] Writing IBS multi-omics patient-level split manifest"
python -m digest.data_sources \
  --write-ibs-split-manifest "$IBS_SPLIT_MANIFEST" \
  --ibs-root "$IBS_ROOT" \
  --ibs-train-ratio "$IBS_TRAIN_RATIO" \
  --ibs-validation-ratio "$IBS_VALIDATION_RATIO" \
  --ibs-seed "$IBS_SPLIT_SEED"

echo "[5/6] Fine-tuning on IBS multi-omics with patient-level train/validation/test split"
python -m digest.transfer \
  --pretrained-model "$PRETRAIN_MODEL_PATH" \
  --target-cohort ibs_multi_omics \
  --split-manifest "$IBS_SPLIT_MANIFEST" \
  --ibs-root "$IBS_ROOT" \
  --output-dir "$IBS_OUTPUT_DIR" \
  --epochs "$FINETUNE_EPOCHS" \
  --learning-rate "$LEARNING_RATE" \
  --prior-strength "$PRIOR_STRENGTH" \
  --l1-cross-domain "$L1_CROSS_DOMAIN"

echo "[6/6] Evaluating held-out IBS test patients against built-in ablations and baselines"
python -m digest.transfer_eval compare \
  --model "$IBS_OUTPUT_DIR/best_model.json" \
  --split-manifest "$IBS_SPLIT_MANIFEST" \
  --ibs-root "$IBS_ROOT" \
  --output "$IBS_COMPARE_OUTPUT"

echo "Pipeline complete"
echo "Pretrained model: $PRETRAIN_MODEL_PATH"
echo "Flaredown best model: $FLAREDOWN_OUTPUT_DIR/best_model.json"
echo "Flaredown summary: $FLAREDOWN_OUTPUT_DIR/summary.json"
echo "Flaredown compare: $FLAREDOWN_COMPARE_OUTPUT"
echo "IBS split manifest: $IBS_SPLIT_MANIFEST"
echo "IBS best model: $IBS_OUTPUT_DIR/best_model.json"
echo "IBS summary: $IBS_OUTPUT_DIR/summary.json"
echo "IBS compare: $IBS_COMPARE_OUTPUT"
