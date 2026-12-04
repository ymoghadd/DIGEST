#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"
FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DATA_DIR/flaredown/coupling_prediction_sweep_$(date +%m_%d_%Y)_horizon2}"

COUPLING_VARIANTS="${COUPLING_VARIANTS:-none,gi_to_mh,mh_to_gi,both}"
COUPLING_HORIZONS="${COUPLING_HORIZONS:-2}"
COUPLING_DEADZONES="${COUPLING_DEADZONES:-0.0,0.025,0.05,0.1}"
COUPLING_DIR_SCALES="${COUPLING_DIR_SCALES:-4.0,8.0,12.0}"
COUPLING_AUX_REG_WEIGHTS="${COUPLING_AUX_REG_WEIGHTS:-0.0,0.01,0.05,0.1}"
ADAPTIVE_COUPLING_LOSS_WEIGHT="${ADAPTIVE_COUPLING_LOSS_WEIGHT:-0.01}"
COUPLING_TARGET_MODE="${COUPLING_TARGET_MODE:-lagged_direction}"
COUPLING_BASELINE_MODE="${COUPLING_BASELINE_MODE:-current}"

EPOCHS="${EPOCHS:-40}"
MAX_FLAREDOWN_PATIENTS="${MAX_FLAREDOWN_PATIENTS:-}"
FOODB_COMPOUND_LIMIT="${FOODB_COMPOUND_LIMIT:-5000}"
CANDIDATE_FOOD_LIMIT="${CANDIDATE_FOOD_LIMIT:-3000}"

SKIP_OFF_POLICY="${SKIP_OFF_POLICY:-1}"
SKIP_REPORT="${SKIP_REPORT:-1}"
SKIP_PLOTS="${SKIP_PLOTS:-1}"
DISABLE_COHORT_OFFSETS="${DISABLE_COHORT_OFFSETS:-0}"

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

format_float_for_path() {
  local value="$1"
  echo "$value" | sed 's/-/neg_/g; s/\./p/g'
}

read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
read_csv_array "$COUPLING_HORIZONS" coupling_horizon_array
read_csv_array "$COUPLING_DEADZONES" coupling_deadzone_array
read_csv_array "$COUPLING_DIR_SCALES" coupling_dir_scale_array
read_csv_array "$COUPLING_AUX_REG_WEIGHTS" coupling_aux_reg_weight_array

mkdir -p "$OUTPUT_ROOT"

for horizon in "${coupling_horizon_array[@]}"; do
  for deadzone in "${coupling_deadzone_array[@]}"; do
    deadzone_slug="$(format_float_for_path "$deadzone")"
    for dir_scale in "${coupling_dir_scale_array[@]}"; do
      dir_scale_slug="$(format_float_for_path "$dir_scale")"
      for aux_reg_weight in "${coupling_aux_reg_weight_array[@]}"; do
        aux_slug="$(format_float_for_path "$aux_reg_weight")"
        for variant in "${coupling_variant_array[@]}"; do
          run_dir="$OUTPUT_ROOT/horizon_${horizon}/$variant/deadzone_${deadzone_slug}/dir_scale_${dir_scale_slug}/aux_${aux_slug}"
          mkdir -p "$run_dir"
          echo "Flaredown prediction sweep: horizon=${horizon} variant=${variant} deadzone=${deadzone} dir_scale=${dir_scale} aux_reg=${aux_reg_weight}"
          cmd=(
            python -m digest.analysis
            --output-dir "$run_dir"
            --flaredown-only
            --flaredown-root "$FLAREDOWN_ROOT"
            --foodb-root "$FOODB_ROOT"
            --foodatlas-root "$FOODATLAS_ROOT"
            --epochs "$EPOCHS"
            --foodb-compound-limit "$FOODB_COMPOUND_LIMIT"
            --candidate-food-limit "$CANDIDATE_FOOD_LIMIT"
            --cross-domain-direction "$variant"
            --coupling-target-mode "$COUPLING_TARGET_MODE"
            --coupling-horizon "$horizon"
            --coupling-deadzone "$deadzone"
            --coupling-dir-scale "$dir_scale"
            --coupling-aux-reg-weight "$aux_reg_weight"
            --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
            --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
          )
          if [[ -n "$MAX_FLAREDOWN_PATIENTS" ]]; then
            cmd+=(--max-flaredown-patients "$MAX_FLAREDOWN_PATIENTS")
          fi
          if [[ "$variant" == "none" ]]; then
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
          "${cmd[@]}"
        done
      done
    done
  done
done

python scripts/export_flaredown_coupling_prediction_sweep.py \
  --sweep-root "$OUTPUT_ROOT" \
  --output-dir "$OUTPUT_ROOT/exports"

echo "Flaredown coupling prediction sweep complete: $OUTPUT_ROOT"
echo "Exports: $OUTPUT_ROOT/exports"
