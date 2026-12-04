#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"

COUPLING_TARGET_MODE="${COUPLING_TARGET_MODE:-one_step_delta}"
COUPLING_HORIZON="${COUPLING_HORIZON:-2}"
COUPLING_DEADZONE="${COUPLING_DEADZONE:-0.05}"
COUPLING_DIR_SCALE="${COUPLING_DIR_SCALE:-8.0}"
COUPLING_AUX_REG_WEIGHT="${COUPLING_AUX_REG_WEIGHT:-0.0}"
ADAPTIVE_COUPLING_LOSS_WEIGHT="${ADAPTIVE_COUPLING_LOSS_WEIGHT:-0.01}"
COUPLING_BASELINE_MODE="${COUPLING_BASELINE_MODE:-current}"
COUPLING_VARIANTS="${COUPLING_VARIANTS:-both,gi_to_mh,mh_to_gi,none}"

EXPERIMENT_SUFFIX="${EXPERIMENT_SUFFIX:-}"
if [[ -z "$EXPERIMENT_SUFFIX" ]]; then
  if [[ "$COUPLING_TARGET_MODE" == "lagged_direction" ]]; then
    EXPERIMENT_SUFFIX="lagged_direction_coupling"
  else
    EXPERIMENT_SUFFIX="baseline_coupling"
  fi
fi

PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/pretrain_for_flaredown_and_ibs_multi_seed_${EXPERIMENT_SUFFIX}}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-$PRETRAIN_OUTPUT_DIR/best_model.json}"

FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
FLAREDOWN_OUTPUT_ROOT="${FLAREDOWN_OUTPUT_ROOT:-${OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb_multi_seed_${EXPERIMENT_SUFFIX}}}"

IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
IBS_OUTPUT_ROOT="${IBS_OUTPUT_ROOT:-$ROOT_DATA_DIR/ibs_multi_omics/finetuned_from_ai4fooddb_multi_seed_${EXPERIMENT_SUFFIX}}"

PRETRAIN_EPOCHS="${PRETRAIN_EPOCHS:-40}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
L1_CROSS_DOMAIN="${L1_CROSS_DOMAIN:-0.0005}"

FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
FLAREDOWN_MODEL_SEEDS="${FLAREDOWN_MODEL_SEEDS:-0,1,2}"
FLAREDOWN_MODEL_SEED_SCALE="${FLAREDOWN_MODEL_SEED_SCALE:-1e-3}"
FLAREDOWN_MIN_OBSERVATIONS="${FLAREDOWN_MIN_OBSERVATIONS:-2}"
MAX_FLAREDOWN_PATIENTS="${MAX_FLAREDOWN_PATIENTS:-}"

IBS_SPLIT_SEEDS="${IBS_SPLIT_SEEDS:-0,1,2}"
IBS_TRAIN_RATIO="${IBS_TRAIN_RATIO:-0.7}"
IBS_VALIDATION_RATIO="${IBS_VALIDATION_RATIO:-0.15}"
START_STEP="${START_STEP:-1}"
END_STEP="${END_STEP:-6}"
FLAREDOWN_COMPARE_ADAPT_PATIENTS="${FLAREDOWN_COMPARE_ADAPT_PATIENTS:-1}"
ADAPT_PATIENTS="${ADAPT_PATIENTS:-1}"
DISABLE_COHORT_OFFSETS="${DISABLE_COHORT_OFFSETS:-0}"
SELECT_BEST_BY_COUPLING="${SELECT_BEST_BY_COUPLING:-1}"
FLAREDOWN_SCRATCH_INIT="${FLAREDOWN_SCRATCH_INIT:-0}"
IBS_SELECT_BEST_BY_COUPLING="${IBS_SELECT_BEST_BY_COUPLING:-0}"
USE_LLM_REPORT="${USE_LLM_REPORT:-${USE_LLM:-0}}"
USE_LLM_TRAIN="${USE_LLM_TRAIN:-0}"
LLM_PREFERENCE_WEIGHT="${LLM_PREFERENCE_WEIGHT:-0.2}"
LLM_TOP_K="${LLM_TOP_K:-5}"
LLM_PREFERENCE_REFRESH_EPOCHS="${LLM_PREFERENCE_REFRESH_EPOCHS:-5}"
LLM_PREFERENCE_LR_SCALE="${LLM_PREFERENCE_LR_SCALE:-1.0}"
LLM_MAX_PREFERENCE_TRANSITIONS="${LLM_MAX_PREFERENCE_TRANSITIONS:-}"

mkdir -p "$FLAREDOWN_OUTPUT_ROOT" "$IBS_OUTPUT_ROOT"

run_step() {
  local step="$1"
  [[ "$step" -ge "$START_STEP" && "$step" -le "$END_STEP" ]]
}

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

start_tqdm() {
  local desc="$1"
  local unit="$2"
  local total="$3"

  if [[ "${SCRIPT_TQDM:-1}" == "0" ]]; then
    TQDM_ACTIVE=0
    return
  fi

  TQDM_FIFO="$(mktemp -u "${TMPDIR:-/tmp}/gbdt_tqdm.XXXXXX")"
  mkfifo "$TQDM_FIFO"
  python - "$TQDM_FIFO" "$desc" "$unit" "$total" <<'PY' &
import sys
from pathlib import Path

from tqdm import tqdm

fifo_path = Path(sys.argv[1])
desc = sys.argv[2]
unit = sys.argv[3]
total = int(sys.argv[4])

with fifo_path.open("r", encoding="utf-8") as handle:
    with tqdm(total=total, desc=desc, unit=unit) as progress:
        for line in handle:
            try:
                increment = int(line.strip() or "1")
            except ValueError:
                increment = 1
            progress.update(increment)
PY
  TQDM_PID="$!"
  exec 9>"$TQDM_FIFO"
  rm -f "$TQDM_FIFO"
  TQDM_ACTIVE=1
}

tick_tqdm() {
  if [[ "${TQDM_ACTIVE:-0}" == "1" ]]; then
    printf '1\n' >&9
  fi
}

finish_tqdm() {
  if [[ "${TQDM_ACTIVE:-0}" == "1" ]]; then
    exec 9>&-
    wait "$TQDM_PID"
    TQDM_ACTIVE=0
  else
    true
  fi
}

write_flaredown_suite_summary() {
  local suite_dir="$1"
  local seed_csv="$2"

  python - "$suite_dir" "$seed_csv" "$PRETRAIN_MODEL_PATH" "$FLAREDOWN_ROOT" "$FLAREDOWN_SPLIT_SEED" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

suite_dir = Path(sys.argv[1])
model_seeds = [int(seed.strip()) for seed in sys.argv[2].split(",") if seed.strip()]
pretrained_model_path = sys.argv[3]
flaredown_root = sys.argv[4]
split_seed = int(sys.argv[5])

runs = []
for model_seed in model_seeds:
    seed_output = suite_dir / f"model_seed_{model_seed}"
    summary_path = seed_output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    test = dict(summary.get("evaluation", {}).get("test", {}))
    runs.append(
        {
            "model_seed": model_seed,
            "output_dir": str(seed_output),
            "best_model_path": str(seed_output / "best_model.json"),
            "summary_path": str(summary_path),
            "recommendation_report": str(seed_output / "test_recommendations.json"),
            "loss_plot": str(seed_output / "loss_curve.png"),
            "test": test,
        }
    )

def mean_metric(name: str) -> float | None:
    values = [float(run["test"][name]) for run in runs if name in run["test"]]
    return mean(values) if values else None

aggregate = {"n_runs": len(runs)}
for output_name, metric_name in (
    ("mean_test_mh_auc", "mh_auc"),
    ("mean_test_gi_auc", "gi_auc"),
    ("mean_test_coupling_spearman", "coupling_spearman"),
    ("mean_test_coupling_slope", "coupling_slope"),
):
    metric_mean = mean_metric(metric_name)
    if metric_mean is not None:
        aggregate[output_name] = metric_mean

payload = {
    "target_cohort": "flaredown",
    "pretrained_model_path": pretrained_model_path,
    "flaredown_root": flaredown_root,
    "split_seed": split_seed,
    "model_seeds": model_seeds,
    "aggregate": aggregate,
    "runs": runs,
}
(suite_dir / "multi_seed_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
}

if run_step 1; then
  echo "[1/6] Pretraining temporal AI4FoodDB model"
  pretrain_cmd=(
    python -m digest.analysis
    --output-dir "$PRETRAIN_OUTPUT_DIR" \
    --ai4fooddb-only \
    --temporal-ai4fooddb \
    --ai4fooddb-root "$AI4FOODDB_ROOT" \
    --foodnextdb-root "$FOODNEXTDB_ROOT" \
    --foodb-root "$FOODB_ROOT" \
    --foodatlas-root "$FOODATLAS_ROOT" \
    --epochs "$PRETRAIN_EPOCHS"
  )
  if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
    pretrain_cmd+=(--disable-cohort-offsets)
  fi
  if [[ "$USE_LLM_REPORT" == "1" ]]; then
    pretrain_cmd+=(--use-llm)
  fi
  "${pretrain_cmd[@]}"
else
  echo "[1/6] Skipping pretraining temporal AI4FoodDB model"
fi

if run_step 2; then
  echo "[2/6] Fine-tuning Flaredown multi-seed suite across directional ablations"
  read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
  read_csv_array "$FLAREDOWN_MODEL_SEEDS" flaredown_seed_array
  start_tqdm "Flaredown training runs" "run" "$((${#coupling_variant_array[@]} * ${#flaredown_seed_array[@]}))"
  for variant in "${coupling_variant_array[@]}"; do
    echo "  - Flaredown variant ${variant}: training seeds ${FLAREDOWN_MODEL_SEEDS}"
    variant_flaredown_dir="$FLAREDOWN_OUTPUT_ROOT/$variant"
    mkdir -p "$variant_flaredown_dir"
    for model_seed in "${flaredown_seed_array[@]}"; do
      seed_flaredown_dir="$variant_flaredown_dir/model_seed_${model_seed}"
      echo "    - variant ${variant}, model seed ${model_seed}: fine-tuning"
      flaredown_cmd=(
        python -m digest.transfer
        --pretrained-model "$PRETRAIN_MODEL_PATH"
        --target-cohort flaredown
        --flaredown-root "$FLAREDOWN_ROOT"
        --output-dir "$seed_flaredown_dir"
        --split-seed "$FLAREDOWN_SPLIT_SEED"
        --model-seed "$model_seed"
        --model-seed-scale "$FLAREDOWN_MODEL_SEED_SCALE"
        --flaredown-min-observations "$FLAREDOWN_MIN_OBSERVATIONS"
        --epochs "$FINETUNE_EPOCHS"
        --learning-rate "$LEARNING_RATE"
        --prior-strength "$PRIOR_STRENGTH"
        --l1-cross-domain "$L1_CROSS_DOMAIN"
        --coupling-target-mode "$COUPLING_TARGET_MODE"
        --coupling-horizon "$COUPLING_HORIZON"
        --coupling-deadzone "$COUPLING_DEADZONE"
        --coupling-dir-scale "$COUPLING_DIR_SCALE"
        --coupling-aux-reg-weight "$COUPLING_AUX_REG_WEIGHT"
      --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
        --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
        --cross-domain-direction "$variant"
      )
      if [[ -n "$MAX_FLAREDOWN_PATIENTS" ]]; then
        flaredown_cmd+=(--max-flaredown-patients "$MAX_FLAREDOWN_PATIENTS")
      fi
      if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
        flaredown_cmd+=(--disable-cohort-offsets)
      fi
      if [[ "$FLAREDOWN_SCRATCH_INIT" == "1" ]]; then
        flaredown_cmd+=(--scratch-init)
      fi
      if [[ "$SELECT_BEST_BY_COUPLING" != "1" ]]; then
        flaredown_cmd+=(--no-select-best-by-coupling)
      fi
      if [[ "$variant" == "none" ]]; then
        flaredown_cmd+=(--coupling off)
      else
        flaredown_cmd+=(--coupling on)
      fi
      if [[ "$ADAPT_PATIENTS" == "1" ]]; then
        flaredown_cmd+=(--adapt-patients)
      fi
      if [[ "$USE_LLM_REPORT" == "1" ]]; then
        flaredown_cmd+=(--use-llm)
      fi
      if [[ "$USE_LLM_TRAIN" == "1" ]]; then
        flaredown_cmd+=(
          --llm-train
          --llm-preference-weight "$LLM_PREFERENCE_WEIGHT"
          --llm-top-k "$LLM_TOP_K"
          --llm-preference-refresh-epochs "$LLM_PREFERENCE_REFRESH_EPOCHS"
          --llm-preference-lr-scale "$LLM_PREFERENCE_LR_SCALE"
        )
        if [[ -n "$LLM_MAX_PREFERENCE_TRANSITIONS" ]]; then
          flaredown_cmd+=(--llm-max-preference-transitions "$LLM_MAX_PREFERENCE_TRANSITIONS")
        fi
      fi
      "${flaredown_cmd[@]}"
      tick_tqdm
    done
    write_flaredown_suite_summary "$variant_flaredown_dir" "$FLAREDOWN_MODEL_SEEDS"
  done
  finish_tqdm
else
  echo "[2/6] Skipping Flaredown multi-seed fine-tune"
fi

if run_step 3; then
  echo "[3/6] Evaluating and aggregating held-out Flaredown comparisons across directional ablations"
  read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
  start_tqdm "Flaredown evaluation variants" "variant" "${#coupling_variant_array[@]}"
  for variant in "${coupling_variant_array[@]}"; do
    echo "  - Flaredown variant ${variant}: evaluating held-out test patients"
    variant_flaredown_dir="$FLAREDOWN_OUTPUT_ROOT/$variant"
    flaredown_compare_cmd=(
      python -m digest.transfer_eval compare-flaredown-suite
      --suite-dir "$variant_flaredown_dir"
    )
    if [[ "$FLAREDOWN_COMPARE_ADAPT_PATIENTS" == "1" && "$ADAPT_PATIENTS" == "1" ]]; then
      flaredown_compare_cmd+=(--adapt-patients)
    fi
    "${flaredown_compare_cmd[@]}"
    tick_tqdm
  done
  finish_tqdm
else
  echo "[3/6] Skipping Flaredown compare suite"
fi

if run_step 4 || run_step 5; then
  echo "[4/6] Running IBS multi-omics fine-tune/evaluate loop across split seeds and directional ablations"
  read_csv_array "$IBS_SPLIT_SEEDS" ibs_seed_array
  read_csv_array "$COUPLING_VARIANTS" coupling_variant_array
else
  ibs_seed_array=()
  coupling_variant_array=()
fi
for variant in "${coupling_variant_array[@]}"; do
  variant_ibs_root="$IBS_OUTPUT_ROOT/$variant"
  mkdir -p "$variant_ibs_root"
  ibs_compare_args=()
  start_tqdm "IBS ${variant} split seeds" "seed" "${#ibs_seed_array[@]}"
  for seed in "${ibs_seed_array[@]}"; do
    run_dir="$variant_ibs_root/split_seed_${seed}"
    manifest_path="$run_dir/patient_split_manifest.json"
    compare_path="$run_dir/compare_ibs.json"

    mkdir -p "$run_dir"

    if run_step 4; then
      echo "  - IBS variant ${variant}, split seed ${seed}: writing patient-level split manifest"
      python -m digest.data_sources \
        --write-ibs-split-manifest "$manifest_path" \
        --ibs-root "$IBS_ROOT" \
        --ibs-train-ratio "$IBS_TRAIN_RATIO" \
        --ibs-validation-ratio "$IBS_VALIDATION_RATIO" \
        --ibs-seed "$seed"

      echo "  - IBS variant ${variant}, split seed ${seed}: fine-tuning on train, validating on validation, testing on held-out patients"
      ibs_transfer_cmd=(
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
        --coupling-target-mode "$COUPLING_TARGET_MODE"
        --coupling-horizon "$COUPLING_HORIZON"
        --coupling-deadzone "$COUPLING_DEADZONE"
        --coupling-dir-scale "$COUPLING_DIR_SCALE"
        --coupling-aux-reg-weight "$COUPLING_AUX_REG_WEIGHT"
      --adaptive-coupling-loss-weight "$ADAPTIVE_COUPLING_LOSS_WEIGHT"
        --coupling-baseline-mode "$COUPLING_BASELINE_MODE"
        --cross-domain-direction "$variant"
      )
      if [[ "$variant" == "none" ]]; then
        ibs_transfer_cmd+=(--coupling off)
      else
        ibs_transfer_cmd+=(--coupling on)
      fi
      if [[ "$ADAPT_PATIENTS" == "1" ]]; then
        ibs_transfer_cmd+=(--adapt-patients)
      fi
      if [[ "$DISABLE_COHORT_OFFSETS" == "1" ]]; then
        ibs_transfer_cmd+=(--disable-cohort-offsets)
      fi
      if [[ "$IBS_SELECT_BEST_BY_COUPLING" == "1" ]]; then
        ibs_transfer_cmd+=(--select-best-by-coupling)
      fi
      if [[ "$USE_LLM_REPORT" == "1" ]]; then
        ibs_transfer_cmd+=(--use-llm)
      fi
      if [[ "$USE_LLM_TRAIN" == "1" ]]; then
        ibs_transfer_cmd+=(
          --llm-train
          --llm-preference-weight "$LLM_PREFERENCE_WEIGHT"
          --llm-top-k "$LLM_TOP_K"
          --llm-preference-refresh-epochs "$LLM_PREFERENCE_REFRESH_EPOCHS"
          --llm-preference-lr-scale "$LLM_PREFERENCE_LR_SCALE"
        )
        if [[ -n "$LLM_MAX_PREFERENCE_TRANSITIONS" ]]; then
          ibs_transfer_cmd+=(--llm-max-preference-transitions "$LLM_MAX_PREFERENCE_TRANSITIONS")
        fi
      fi
      "${ibs_transfer_cmd[@]}"
    else
      echo "  - IBS variant ${variant}, split seed ${seed}: skipping fine-tune/evaluate loop"
    fi

    if run_step 5; then
      echo "  - IBS variant ${variant}, split seed ${seed}: comparing against ablations and baselines on held-out test patients"
      ibs_compare_cmd=(
        python -m digest.transfer_eval compare
        --model "$run_dir/best_model.json"
        --split-manifest "$manifest_path"
        --ibs-root "$IBS_ROOT"
        --output "$compare_path"
      )
      if [[ "$ADAPT_PATIENTS" == "1" ]]; then
        ibs_compare_cmd+=(--adapt-patients)
      fi
      "${ibs_compare_cmd[@]}"
    else
      echo "  - IBS variant ${variant}, split seed ${seed}: skipping compare generation"
    fi

    ibs_compare_args+=(--compare "$compare_path")
    tick_tqdm
  done
  finish_tqdm

  if run_step 5; then
    echo "[5/6] Aggregating IBS held-out evaluation across split seeds for variant ${variant}"
    python -m digest.transfer_eval aggregate-compare \
      "${ibs_compare_args[@]}" \
      --output "$variant_ibs_root/aggregate_compare.json"
  else
    echo "[5/6] Skipping IBS aggregate compare for variant ${variant}"
  fi
done

if run_step 6; then
  echo "[6/6] Writing rerunnable main results reports"
  python -m digest.transfer_eval main-results-report \
    --dataset flaredown \
    --suite-root "$FLAREDOWN_OUTPUT_ROOT" \
    --output-json "$FLAREDOWN_OUTPUT_ROOT/main_results_report.json" \
    --output-markdown "$FLAREDOWN_OUTPUT_ROOT/main_results_report.md" \
    --output-csv "$FLAREDOWN_OUTPUT_ROOT/main_results_baseline_table.csv"
  python -m digest.transfer_eval main-results-report \
    --dataset ibs \
    --suite-root "$IBS_OUTPUT_ROOT" \
    --output-json "$IBS_OUTPUT_ROOT/main_results_report.json" \
    --output-markdown "$IBS_OUTPUT_ROOT/main_results_report.md" \
    --output-csv "$IBS_OUTPUT_ROOT/main_results_baseline_table.csv"
else
  echo "[6/6] Skipping rerunnable main results reports"
fi

echo "Complete"
echo "Pretrained model: $PRETRAIN_MODEL_PATH"
echo "Flaredown output root: $FLAREDOWN_OUTPUT_ROOT"
echo "IBS output root: $IBS_OUTPUT_ROOT"
