#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"
IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DATA_DIR/ibs_multi_omics/proxy_coupling_study}"
COUPLING_VARIANTS="${COUPLING_VARIANTS:-both,gi_to_mh,mh_to_gi,none}"

RUN_PRETRAIN="${RUN_PRETRAIN:-1}"
PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/proxy_coupling_study_pretrain}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-$PRETRAIN_OUTPUT_DIR/best_model.json}"
PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-40}"

IBS_SPLIT_SEEDS="${IBS_SPLIT_SEEDS:-0,1,2}"
IBS_TRAIN_RATIO="${IBS_TRAIN_RATIO:-0.7}"
IBS_VALIDATION_RATIO="${IBS_VALIDATION_RATIO:-0.15}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
L1_CROSS_DOMAIN="${L1_CROSS_DOMAIN:-0.0005}"

COUPLING_TARGET_MODE="${COUPLING_TARGET_MODE:-lagged_direction}"
COUPLING_HORIZONS="${COUPLING_HORIZONS:-${COUPLING_HORIZON:-0,2,4,8}}"
PRETRAIN_COUPLING_HORIZON="${PRETRAIN_COUPLING_HORIZON:-2}"
COUPLING_DEADZONE="${COUPLING_DEADZONE:-0.05}"
COUPLING_DIR_SCALE="${COUPLING_DIR_SCALE:-8.0}"
COUPLING_AUX_REG_WEIGHT="${COUPLING_AUX_REG_WEIGHT:-0.0}"
ADAPTIVE_COUPLING_LOSS_WEIGHT="${ADAPTIVE_COUPLING_LOSS_WEIGHT:-0.01}"
COUPLING_BASELINE_MODE="${COUPLING_BASELINE_MODE:-current}"
SELECT_BEST_BY_COUPLING="${SELECT_BEST_BY_COUPLING:-1}"
USE_META_COUPLING_POLICY="${USE_META_COUPLING_POLICY:-0}"

ADAPT_PATIENTS="${ADAPT_PATIENTS:-1}"
DISABLE_COHORT_OFFSETS="${DISABLE_COHORT_OFFSETS:-0}"
SKIP_ABLATIONS="${SKIP_ABLATIONS:-0}"
SKIP_BASELINES="${SKIP_BASELINES:-0}"

mkdir -p "$OUTPUT_ROOT"

read_csv_array() {
  local csv_value="$1"
  local -n output_array="$2"
  local raw_items=()
  local item

  output_array=()
  IFS=',' read -r -a raw_items <<< "$csv_value"
  for item in "${raw_items[@]}"; do
    item="$(echo "$item" | xargs)"
    if [[ -n "$item" ]]; then
      output_array+=("$item")
    fi
  done
}

if [[ "$RUN_PRETRAIN" == "1" ]]; then
  echo "Pretraining temporal AI4FoodDB proxy-label model for IBS transfer"
  pretrain_cmd=(
    python -m digest.analysis
    --output-dir "$PRETRAIN_OUTPUT_DIR"
    --ai4fooddb-only
    --temporal-ai4fooddb
    --ai4fooddb-root "$AI4FOODDB_ROOT"
    --foodnextdb-root "$FOODNEXTDB_ROOT"
    --foodb-root "$FOODB_ROOT"
    --foodatlas-root "$FOODATLAS_ROOT"
    --epochs "$PRETRAIN_EPOCHS"
    --coupling on
    --cross-domain-direction both
    --coupling-target-mode "$COUPLING_TARGET_MODE"
    --coupling-horizon "$PRETRAIN_COUPLING_HORIZON"
    --coupling-deadzone "$COUPLING_DEADZONE"
    --coupling-dir-scale "$COUPLING_DIR_SCALE"
    --coupling-aux-reg-weight "$COUPLING_AUX_REG_WEIGHT"
      --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
    --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
  )
  if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
    pretrain_cmd+=(--disable-cohort-offsets)
  fi
  "${pretrain_cmd[@]}"
else
  echo "Reusing pretrained model: $PRETRAIN_MODEL_PATH"
fi

read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
read_csv_array "$COUPLING_HORIZONS" coupling_horizon_array
read_csv_array "$IBS_SPLIT_SEEDS" split_seed_array

for horizon in "${coupling_horizon_array[@]}"; do
  horizon_root="$OUTPUT_ROOT/horizon_${horizon}"
  mkdir -p "$horizon_root"
  for variant in "${coupling_variant_array[@]}"; do
    variant_root="$horizon_root/$variant"
    mkdir -p "$variant_root"
    compare_args=()

    for seed in "${split_seed_array[@]}"; do
      run_dir="$variant_root/split_seed_${seed}"
      manifest_path="$run_dir/patient_split_manifest.json"
      compare_path="$run_dir/compare_ibs.json"
      mkdir -p "$run_dir"

      echo "IBS proxy-label split seed ${seed}, horizon ${horizon}, coupling variant ${variant}: writing patient split"
      python -m digest.data_sources \
        --write-ibs-split-manifest "$manifest_path" \
        --ibs-root "$IBS_ROOT" \
        --ibs-train-ratio "$IBS_TRAIN_RATIO" \
        --ibs-validation-ratio "$IBS_VALIDATION_RATIO" \
        --ibs-seed "$seed"

      echo "IBS proxy-label split seed ${seed}, horizon ${horizon}, coupling variant ${variant}: train/validate/test from best checkpoint"
      transfer_cmd=(
        python -m digest.transfer
        --pretrained-model "$PRETRAIN_MODEL_PATH"
        --target-cohort ibs_multi_omics
        --split-manifest "$manifest_path"
        --ibs-root "$IBS_ROOT"
        --output-dir "$run_dir"
        --epochs "$FINETUNE_EPOCHS"
        --learning-rate "$LEARNING_RATE"
        --prior-strength "$PRIOR_STRENGTH"
        --l1-cross-domain "$L1_CROSS_DOMAIN"
        --cross-domain-direction "$variant"
        --coupling-target-mode "$COUPLING_TARGET_MODE"
        --coupling-horizon "$horizon"
        --coupling-deadzone "$COUPLING_DEADZONE"
        --coupling-dir-scale "$COUPLING_DIR_SCALE"
        --coupling-aux-reg-weight "$COUPLING_AUX_REG_WEIGHT"
      --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
        --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
      )
      if [[ "$variant" == "none" ]]; then
        transfer_cmd+=(--coupling off)
      else
        transfer_cmd+=(--coupling on)
      fi
      if [[ "$SELECT_BEST_BY_COUPLING" == "1" ]]; then
        transfer_cmd+=(--select-best-by-coupling)
      fi
      if [[ "$ADAPT_PATIENTS" == "1" ]]; then
        transfer_cmd+=(--adapt-patients)
      fi
      if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
        transfer_cmd+=(--disable-cohort-offsets)
      fi
      if [[ "$USE_META_COUPLING_POLICY" == "1" ]]; then
        transfer_cmd+=(--use-meta-coupling-policy)
      fi
      "${transfer_cmd[@]}"

      compare_cmd=(
        python -m digest.transfer_eval compare
        --model "$run_dir/best_model.json"
        --split-manifest "$manifest_path"
        --ibs-root "$IBS_ROOT"
        --output "$compare_path"
      )
      if [[ "$ADAPT_PATIENTS" != "1" ]]; then
        compare_cmd+=(--no-adapt-patients)
      fi
      if [[ "$SKIP_ABLATIONS" == "1" ]]; then
        compare_cmd+=(--skip-ablations)
      fi
      if [[ "$SKIP_BASELINES" == "1" ]]; then
        compare_cmd+=(--skip-baselines)
      fi
      "${compare_cmd[@]}"
      compare_args+=(--compare "$compare_path")
    done

    python -m digest.transfer_eval aggregate-compare \
      "${compare_args[@]}" \
      --output "$variant_root/aggregate_compare.json"
  done

  python -m digest.transfer_eval main-results-report \
    --dataset ibs \
    --suite-root "$horizon_root" \
    --output-json "$horizon_root/main_results_report.json" \
    --output-markdown "$horizon_root/main_results_report.md" \
    --output-csv "$horizon_root/main_results_baseline_table.csv"

  python scripts/plot_coupling_variant_results.py \
    --suite-root "$horizon_root" \
    --output-dir "$horizon_root/visualizations" \
    --source-kind ibs-aggregate \
    --variants "$COUPLING_VARIANTS"
done

python scripts/plot_horizon_comparison_results.py \
  --suite-root "$OUTPUT_ROOT" \
  --output-dir "$OUTPUT_ROOT/horizon_comparison" \
  --source-kind ibs-aggregate \
  --horizons "$COUPLING_HORIZONS" \
  --variants "$COUPLING_VARIANTS"

echo "IBS proxy coupling study complete: $OUTPUT_ROOT"
