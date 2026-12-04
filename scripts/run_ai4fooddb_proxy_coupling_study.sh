#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/proxy_coupling_study}"
COUPLING_VARIANTS="${COUPLING_VARIANTS:-both,gi_to_mh,mh_to_gi,none}"

EPOCHS="${EPOCHS:-40}"
MAX_AI4FOODDB_PATIENTS="${MAX_AI4FOODDB_PATIENTS:-}"
FOODB_COMPOUND_LIMIT="${FOODB_COMPOUND_LIMIT:-5000}"
CANDIDATE_FOOD_LIMIT="${CANDIDATE_FOOD_LIMIT:-3000}"

COUPLING_TARGET_MODE="${COUPLING_TARGET_MODE:-lagged_direction}"
COUPLING_HORIZONS="${COUPLING_HORIZONS:-${COUPLING_HORIZON:-0,2,4,8}}"
COUPLING_DEADZONE="${COUPLING_DEADZONE:-0.05}"
COUPLING_DIR_SCALE="${COUPLING_DIR_SCALE:-8.0}"
COUPLING_AUX_REG_WEIGHT="${COUPLING_AUX_REG_WEIGHT:-0.0}"
ADAPTIVE_COUPLING_LOSS_WEIGHT="${ADAPTIVE_COUPLING_LOSS_WEIGHT:-0.01}"
COUPLING_BASELINE_MODE="${COUPLING_BASELINE_MODE:-current}"
USE_META_COUPLING_POLICY="${USE_META_COUPLING_POLICY:-0}"

SKIP_OFF_POLICY="${SKIP_OFF_POLICY:-0}"
SKIP_REPORT="${SKIP_REPORT:-0}"
SKIP_PLOTS="${SKIP_PLOTS:-0}"
DISABLE_COHORT_OFFSETS="${DISABLE_COHORT_OFFSETS:-0}"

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

read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
read_csv_array "$COUPLING_HORIZONS" coupling_horizon_array

for horizon in "${coupling_horizon_array[@]}"; do
  horizon_root="$OUTPUT_ROOT/horizon_${horizon}"
  mkdir -p "$horizon_root"
  for variant in "${coupling_variant_array[@]}"; do
    training_variant="$variant"
    if [[ "$variant" == "meta" ]]; then
      training_variant="both"
    fi
    run_dir="$horizon_root/$variant"
    mkdir -p "$run_dir"
    echo "AI4FoodDB proxy-label train/validation/test: horizon ${horizon}, coupling variant ${variant}"
    cmd=(
      python -m digest.analysis
      --output-dir "$run_dir"
      --ai4fooddb-only
      --temporal-ai4fooddb
      --ai4fooddb-root "$AI4FOODDB_ROOT"
      --foodnextdb-root "$FOODNEXTDB_ROOT"
      --foodb-root "$FOODB_ROOT"
      --foodatlas-root "$FOODATLAS_ROOT"
      --epochs "$EPOCHS"
      --foodb-compound-limit "$FOODB_COMPOUND_LIMIT"
      --candidate-food-limit "$CANDIDATE_FOOD_LIMIT"
      --cross-domain-direction "$training_variant"
      --coupling-target-mode "$COUPLING_TARGET_MODE"
      --coupling-horizon "$horizon"
      --coupling-deadzone "$COUPLING_DEADZONE"
      --coupling-dir-scale "$COUPLING_DIR_SCALE"
      --coupling-aux-reg-weight "$COUPLING_AUX_REG_WEIGHT"
      --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
      --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
    )
    if [[ -n "$MAX_AI4FOODDB_PATIENTS" ]]; then
      cmd+=(--max-ai4fooddb-patients "$MAX_AI4FOODDB_PATIENTS")
    fi
    if [[ "$training_variant" == "none" ]]; then
      cmd+=(--coupling off)
    else
      cmd+=(--coupling on)
    fi
    if [[ "$SKIP_OFF_POLICY" == "1" ]]; then
      cmd+=(--skip-off-policy)
    fi
    if [[ "$SKIP_REPORT" == "1" ]]; then
      cmd+=(--skip-report)
    fi
    if [[ "$SKIP_PLOTS" == "1" ]]; then
      cmd+=(--skip-plots)
    fi
    if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
      cmd+=(--disable-cohort-offsets)
    fi
    if [[ "$USE_META_COUPLING_POLICY" == "1" && "$variant" == "meta" ]]; then
      cmd+=(--use-meta-coupling-policy)
    fi
    "${cmd[@]}"
  done

  python scripts/plot_coupling_variant_results.py \
    --suite-root "$horizon_root" \
    --output-dir "$horizon_root/visualizations" \
    --source-kind analysis \
    --variants "$COUPLING_VARIANTS"
done

python scripts/plot_horizon_comparison_results.py \
  --suite-root "$OUTPUT_ROOT" \
  --output-dir "$OUTPUT_ROOT/horizon_comparison" \
  --source-kind analysis \
  --horizons "$COUPLING_HORIZONS" \
  --variants "$COUPLING_VARIANTS"

echo "AI4FoodDB proxy coupling study complete: $OUTPUT_ROOT"
