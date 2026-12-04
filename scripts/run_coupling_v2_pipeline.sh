#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
AI4FOODDB_ROOT="${AI4FOODDB_ROOT:-$ROOT_DATA_DIR/ai4fooddb}"
FOODNEXTDB_ROOT="${FOODNEXTDB_ROOT:-$ROOT_DATA_DIR/foodnextdb/FoodNExtDB}"
FOODB_ROOT="${FOODB_ROOT:-$ROOT_DATA_DIR/foodb_2020_04_07_json}"
FOODATLAS_ROOT="${FOODATLAS_ROOT:-$ROOT_DATA_DIR/foodatlas}"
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
RUN_PRETRAIN="${RUN_PRETRAIN:-1}"
RUN_COHORT_OFFSET_COMPARISON="${RUN_COHORT_OFFSET_COMPARISON:-0}"
NO_COHORT_OFFSETS_OUTPUT_DIR="${NO_COHORT_OFFSETS_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb_no_cohort_offsets_multi_seed}"
FLAREDOWN_SUITE_COMPARE_OUTPUT="${FLAREDOWN_SUITE_COMPARE_OUTPUT:-$FLAREDOWN_OUTPUT_DIR/compare_no_coupling_suite_summary.json}"
NO_COHORT_OFFSETS_FLAREDOWN_SUITE_COMPARE_OUTPUT="${NO_COHORT_OFFSETS_FLAREDOWN_SUITE_COMPARE_OUTPUT:-$NO_COHORT_OFFSETS_OUTPUT_DIR/compare_no_coupling_suite_summary.json}"
NO_COHORT_OFFSETS_AGGREGATE_OUTPUT_PATH="${NO_COHORT_OFFSETS_AGGREGATE_OUTPUT_PATH:-$IBS_OUTPUT_DIR/flaredown_external_compare_no_cohort_offsets_aggregate.json}"
COHORT_OFFSET_COMPARE_DIR="${COHORT_OFFSET_COMPARE_DIR:-$IBS_OUTPUT_DIR/cohort_offset_compare}"
COHORT_OFFSET_COMPARE_AGGREGATE_OUTPUT="${COHORT_OFFSET_COMPARE_AGGREGATE_OUTPUT:-$COHORT_OFFSET_COMPARE_DIR/cohort_offset_compare_aggregate.json}"
FLAREDOWN_COHORT_OFFSET_COMPARE_OUTPUT="${FLAREDOWN_COHORT_OFFSET_COMPARE_OUTPUT:-$COHORT_OFFSET_COMPARE_DIR/flaredown_suite_cohort_offset_compare.json}"

PRETRAIN_MODEL_PATH="$PRETRAIN_OUTPUT_DIR/best_model.json"
AGGREGATE_OUTPUT_PATH="${AGGREGATE_OUTPUT_PATH:-$IBS_OUTPUT_DIR/flaredown_external_compare_coupling_v2_aggregate.json}"

if [[ "$RUN_PRETRAIN" == "1" ]]; then
  echo "[1/5] Pretraining temporal AI4FoodDB model"
  python -m digest.analysis \
    --output-dir "$PRETRAIN_OUTPUT_DIR" \
    --ai4fooddb-only \
    --temporal-ai4fooddb \
    --ai4fooddb-root "$AI4FOODDB_ROOT" \
    --foodnextdb-root "$FOODNEXTDB_ROOT" \
    --foodb-root "$FOODB_ROOT" \
    --foodatlas-root "$FOODATLAS_ROOT" \
    --epochs "$PRETRAIN_EPOCHS"
else
  echo "[1/5] Skipping pretraining and reusing $PRETRAIN_MODEL_PATH"
fi

echo "[2/5] Multi-seed Flaredown fine-tuning"
transfer_cmd=(
  python -m digest.transfer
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
python -m digest.data_sources \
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
  python -m digest.transfer_eval compare \
    --model "$FLAREDOWN_OUTPUT_DIR/model_seed_${seed}/best_model.json" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$compare_output"
  compare_args+=(--compare "$compare_output")
done

echo "[5/5] Aggregating compare runs"
python -m digest.transfer_eval aggregate-compare \
  "${compare_args[@]}" \
  --output "$AGGREGATE_OUTPUT_PATH"

if [[ "$RUN_COHORT_OFFSET_COMPARISON" == "1" ]]; then
  echo "[extra 1/5] Aggregating baseline Flaredown suite"
  python -m digest.transfer_eval compare-flaredown-suite \
    --suite-dir "$FLAREDOWN_OUTPUT_DIR" \
    --flaredown-root "$FLAREDOWN_ROOT"

  echo "[extra 2/5] Multi-seed Flaredown fine-tuning without cohort offsets"
  no_cohort_transfer_cmd=(
    python -m digest.transfer
    --pretrained-model "$PRETRAIN_MODEL_PATH"
    --target-cohort flaredown
    --flaredown-root "$FLAREDOWN_ROOT"
    --split-seed "$FLAREDOWN_SPLIT_SEED"
    --model-seeds "$MODEL_SEEDS"
    --output-dir "$NO_COHORT_OFFSETS_OUTPUT_DIR"
    --epochs "$FINETUNE_EPOCHS"
    --learning-rate "$LEARNING_RATE"
    --prior-strength "$PRIOR_STRENGTH"
    --disable-cohort-offsets
  )
  if [[ "$USE_LLM_TRAIN" == "1" ]]; then
    no_cohort_transfer_cmd+=(--llm-train --llm-preference-weight "$LLM_PREFERENCE_WEIGHT")
  fi
  "${no_cohort_transfer_cmd[@]}"

  echo "[extra 3/5] Aggregating no-cohort-offset Flaredown suite"
  python -m digest.transfer_eval compare-flaredown-suite \
    --suite-dir "$NO_COHORT_OFFSETS_OUTPUT_DIR" \
    --flaredown-root "$FLAREDOWN_ROOT"

  echo "[extra 4/5] Evaluating no-cohort-offset Flaredown seeds on IBS"
  no_cohort_compare_args=()
  mkdir -p "$COHORT_OFFSET_COMPARE_DIR"
  for seed in "${seed_array[@]}"; do
    seed="$(echo "$seed" | xargs)"
    compare_output="$IBS_OUTPUT_DIR/flaredown_external_compare_no_cohort_offsets_seed_${seed}.json"
    python -m digest.transfer_eval compare \
      --model "$NO_COHORT_OFFSETS_OUTPUT_DIR/model_seed_${seed}/best_model.json" \
      --split-manifest "$IBS_SPLIT_MANIFEST" \
      --ibs-root "$IBS_ROOT" \
      --output "$compare_output"
    no_cohort_compare_args+=(--compare "$compare_output")
  done

  echo "[extra 5/5] Aggregating cohort-offset comparisons"
  python -m digest.transfer_eval aggregate-compare \
    "${no_cohort_compare_args[@]}" \
    --output "$NO_COHORT_OFFSETS_AGGREGATE_OUTPUT_PATH"

  python - "$COHORT_OFFSET_COMPARE_AGGREGATE_OUTPUT" "$AGGREGATE_OUTPUT_PATH" "$NO_COHORT_OFFSETS_AGGREGATE_OUTPUT_PATH" <<'PY'
import json
import sys
from pathlib import Path

output_path = Path(sys.argv[1])
with_offsets = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
without_offsets = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))

with_aggregate = with_offsets.get("aggregate", {})
without_aggregate = without_offsets.get("aggregate", {})

delta = {}
for key in (
    "proposed_test_gi_auc",
    "proposed_test_mh_auc",
    "proposed_test_coupling_spearman",
    "proposed_test_coupling_slope",
):
    left = with_aggregate.get(key)
    right = without_aggregate.get(key)
    if left is not None and right is not None:
        left_mean = left.get("mean")
        right_mean = right.get("mean")
        if left_mean is not None and right_mean is not None:
            delta[key] = left_mean - right_mean

payload = {
    "with_cohort_offsets": with_offsets,
    "without_cohort_offsets": without_offsets,
    "delta_with_minus_without": delta,
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

  python - "$FLAREDOWN_COHORT_OFFSET_COMPARE_OUTPUT" "$FLAREDOWN_OUTPUT_DIR" "$NO_COHORT_OFFSETS_OUTPUT_DIR" "$MODEL_SEEDS" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

output_path = Path(sys.argv[1])
with_suite_dir = Path(sys.argv[2])
without_suite_dir = Path(sys.argv[3])
seed_values = [item.strip() for item in sys.argv[4].split(",") if item.strip()]

def load_test_summary(suite_dir: Path, seed: str) -> dict:
    summary_path = suite_dir / f"model_seed_{seed}" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return dict(payload.get("evaluation", {}).get("test", {}))

runs = []
for seed in seed_values:
    with_test = load_test_summary(with_suite_dir, seed)
    without_test = load_test_summary(without_suite_dir, seed)
    delta = {}
    for key in (
        "gi_auc",
        "mh_auc",
        "gi_brier",
        "mh_brier",
        "mh_short_horizon_burden_mae",
        "coupling_spearman",
        "coupling_slope",
    ):
        if key in with_test and key in without_test:
            delta[key] = float(with_test[key]) - float(without_test[key])
    runs.append(
        {
            "model_seed": int(seed),
            "with_cohort_offsets_test": with_test,
            "without_cohort_offsets_test": without_test,
            "delta_with_minus_without": delta,
        }
    )

aggregate = {"n_runs": len(runs)}
for key in (
    "gi_auc",
    "mh_auc",
    "gi_brier",
    "mh_brier",
    "mh_short_horizon_burden_mae",
    "coupling_spearman",
    "coupling_slope",
):
    values = [run["delta_with_minus_without"][key] for run in runs if key in run["delta_with_minus_without"]]
    if values:
        aggregate[f"mean_delta_{key}"] = mean(values)

payload = {
    "with_cohort_offsets_suite_dir": str(with_suite_dir),
    "without_cohort_offsets_suite_dir": str(without_suite_dir),
    "aggregate": aggregate,
    "runs": runs,
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
fi

echo "Pipeline complete"
echo "Pretrained model: $PRETRAIN_MODEL_PATH"
echo "Fine-tune suite: $FLAREDOWN_OUTPUT_DIR"
echo "Aggregate IBS comparison: $AGGREGATE_OUTPUT_PATH"
if [[ "$RUN_COHORT_OFFSET_COMPARISON" == "1" ]]; then
  echo "No-cohort-offset suite: $NO_COHORT_OFFSETS_OUTPUT_DIR"
  echo "Flaredown suite compare (with offsets): $FLAREDOWN_SUITE_COMPARE_OUTPUT"
  echo "Flaredown suite compare (no offsets): $NO_COHORT_OFFSETS_FLAREDOWN_SUITE_COMPARE_OUTPUT"
  echo "Flaredown paired suite comparison: $FLAREDOWN_COHORT_OFFSET_COMPARE_OUTPUT"
  echo "No-cohort-offset IBS aggregate: $NO_COHORT_OFFSETS_AGGREGATE_OUTPUT_PATH"
  echo "Cohort-offset aggregate comparison: $COHORT_OFFSET_COMPARE_AGGREGATE_OUTPUT"
fi
