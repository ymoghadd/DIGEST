#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"

PRETRAIN_OUTPUT_DIR="${PRETRAIN_OUTPUT_DIR:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/pathway_only_pretrain}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-$PRETRAIN_OUTPUT_DIR/best_model.json}"

FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
WITH_OFFSETS_OUTPUT_DIR="${WITH_OFFSETS_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb}"
NO_OFFSETS_OUTPUT_DIR="${NO_OFFSETS_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/finetuned_from_ai4fooddb_no_cohort_offsets}"

WITH_OFFSETS_FLAREDOWN_COMPARE_OUTPUT="${WITH_OFFSETS_FLAREDOWN_COMPARE_OUTPUT:-$WITH_OFFSETS_OUTPUT_DIR/compare_flaredown.json}"
NO_OFFSETS_FLAREDOWN_COMPARE_OUTPUT="${NO_OFFSETS_FLAREDOWN_COMPARE_OUTPUT:-$NO_OFFSETS_OUTPUT_DIR/compare_flaredown.json}"

IBS_ROOT="${IBS_ROOT:-$ROOT_DATA_DIR/IBS_multi_omics}"
IBS_OUTPUT_DIR="${IBS_OUTPUT_DIR:-$ROOT_DATA_DIR/ibs_eval_from_flaredown}"
IBS_SPLIT_MANIFEST="${IBS_SPLIT_MANIFEST:-$IBS_OUTPUT_DIR/patient_split_manifest.json}"
WITH_OFFSETS_IBS_COMPARE_OUTPUT="${WITH_OFFSETS_IBS_COMPARE_OUTPUT:-$IBS_OUTPUT_DIR/compare_with_cohort_offsets.json}"
NO_OFFSETS_IBS_COMPARE_OUTPUT="${NO_OFFSETS_IBS_COMPARE_OUTPUT:-$IBS_OUTPUT_DIR/compare_no_cohort_offsets.json}"

COMPARE_DIR="${COMPARE_DIR:-$ROOT_DATA_DIR/flaredown/cohort_offsets_vs_no_offsets}"
AGGREGATE_OUTPUT="${AGGREGATE_OUTPUT:-$COMPARE_DIR/cohort_offsets_vs_no_offsets.json}"

FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
FLAREDOWN_MODEL_SEED="${FLAREDOWN_MODEL_SEED:-0}"
FLAREDOWN_MIN_OBSERVATIONS="${FLAREDOWN_MIN_OBSERVATIONS:-2}"
MAX_FLAREDOWN_PATIENTS="${MAX_FLAREDOWN_PATIENTS:-}"

FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
L1_CROSS_DOMAIN="${L1_CROSS_DOMAIN:-0.0005}"

RUN_WITH_OFFSETS_TRAIN="${RUN_WITH_OFFSETS_TRAIN:-0}"
RUN_NO_OFFSETS_TRAIN="${RUN_NO_OFFSETS_TRAIN:-1}"
RUN_FLAREDOWN_EVAL="${RUN_FLAREDOWN_EVAL:-1}"
RUN_IBS_EVAL="${RUN_IBS_EVAL:-1}"

mkdir -p "$COMPARE_DIR"

run_flaredown_transfer() {
  local output_dir="$1"
  shift
  local extra_args=("$@")
  local cmd=(
    python -m digest.transfer
    --pretrained-model "$PRETRAIN_MODEL_PATH"
    --target-cohort flaredown
    --flaredown-root "$FLAREDOWN_ROOT"
    --output-dir "$output_dir"
    --split-seed "$FLAREDOWN_SPLIT_SEED"
    --model-seed "$FLAREDOWN_MODEL_SEED"
    --flaredown-min-observations "$FLAREDOWN_MIN_OBSERVATIONS"
    --epochs "$FINETUNE_EPOCHS"
    --learning-rate "$LEARNING_RATE"
    --prior-strength "$PRIOR_STRENGTH"
    --l1-cross-domain "$L1_CROSS_DOMAIN"
  )
  if [[ -n "$MAX_FLAREDOWN_PATIENTS" ]]; then
    cmd+=(--max-flaredown-patients "$MAX_FLAREDOWN_PATIENTS")
  fi
  cmd+=("${extra_args[@]}")
  "${cmd[@]}"
}

if [[ "$RUN_WITH_OFFSETS_TRAIN" == "1" ]]; then
  echo "[1/6] Training Flaredown model with cohort offsets"
  run_flaredown_transfer "$WITH_OFFSETS_OUTPUT_DIR"
else
  echo "[1/6] Reusing with-cohort-offset model at $WITH_OFFSETS_OUTPUT_DIR"
fi

if [[ "$RUN_NO_OFFSETS_TRAIN" == "1" ]]; then
  echo "[2/6] Training Flaredown model without cohort offsets"
  run_flaredown_transfer "$NO_OFFSETS_OUTPUT_DIR" --disable-cohort-offsets
else
  echo "[2/6] Reusing no-cohort-offset model at $NO_OFFSETS_OUTPUT_DIR"
fi

if [[ "$RUN_FLAREDOWN_EVAL" == "1" ]]; then
  echo "[3/6] Evaluating held-out Flaredown for with-cohort-offset model"
  python -m digest.transfer_eval compare-flaredown \
    --model "$WITH_OFFSETS_OUTPUT_DIR/best_model.json" \
    --summary "$WITH_OFFSETS_OUTPUT_DIR/summary.json" \
    --flaredown-root "$FLAREDOWN_ROOT" \
    --output "$WITH_OFFSETS_FLAREDOWN_COMPARE_OUTPUT"

  echo "[4/6] Evaluating held-out Flaredown for no-cohort-offset model"
  python -m digest.transfer_eval compare-flaredown \
    --model "$NO_OFFSETS_OUTPUT_DIR/best_model.json" \
    --summary "$NO_OFFSETS_OUTPUT_DIR/summary.json" \
    --flaredown-root "$FLAREDOWN_ROOT" \
    --output "$NO_OFFSETS_FLAREDOWN_COMPARE_OUTPUT"
else
  echo "[3/6] Skipping Flaredown evaluation"
  echo "[4/6] Skipping Flaredown evaluation"
fi

if [[ "$RUN_IBS_EVAL" == "1" ]]; then
  if [[ ! -f "$IBS_SPLIT_MANIFEST" ]]; then
    echo "IBS split manifest not found at $IBS_SPLIT_MANIFEST" >&2
    echo "Reuse the manifest from run_primary_flaredown_secondary_ibs_pipeline.sh or write one first." >&2
    exit 1
  fi

  echo "[5/6] Evaluating IBS for with-cohort-offset model"
  python -m digest.transfer_eval compare \
    --model "$WITH_OFFSETS_OUTPUT_DIR/best_model.json" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$WITH_OFFSETS_IBS_COMPARE_OUTPUT"

  echo "[6/6] Evaluating IBS for no-cohort-offset model"
  python -m digest.transfer_eval compare \
    --model "$NO_OFFSETS_OUTPUT_DIR/best_model.json" \
    --split-manifest "$IBS_SPLIT_MANIFEST" \
    --ibs-root "$IBS_ROOT" \
    --output "$NO_OFFSETS_IBS_COMPARE_OUTPUT"
else
  echo "[5/6] Skipping IBS evaluation"
  echo "[6/6] Skipping IBS evaluation"
fi

python - "$AGGREGATE_OUTPUT" \
  "$WITH_OFFSETS_OUTPUT_DIR/summary.json" \
  "$NO_OFFSETS_OUTPUT_DIR/summary.json" \
  "$WITH_OFFSETS_FLAREDOWN_COMPARE_OUTPUT" \
  "$NO_OFFSETS_FLAREDOWN_COMPARE_OUTPUT" \
  "$WITH_OFFSETS_IBS_COMPARE_OUTPUT" \
  "$NO_OFFSETS_IBS_COMPARE_OUTPUT" <<'PY'
import json
import sys
from pathlib import Path

def load_json(path_str: str):
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

def extract_test_metrics(summary_payload):
    if not summary_payload:
        return {}
    evaluation = summary_payload.get("evaluation", {})
    test = evaluation.get("test", {})
    return {
        key: test[key]
        for key in (
            "gi_auc",
            "mh_auc",
            "gi_brier",
            "mh_brier",
            "mh_short_horizon_burden_mae",
            "coupling_spearman",
            "coupling_slope",
        )
        if key in test
    }

output_path = Path(sys.argv[1])
with_summary = load_json(sys.argv[2])
without_summary = load_json(sys.argv[3])
with_flaredown = load_json(sys.argv[4])
without_flaredown = load_json(sys.argv[5])
with_ibs = load_json(sys.argv[6])
without_ibs = load_json(sys.argv[7])

with_metrics = extract_test_metrics(with_summary)
without_metrics = extract_test_metrics(without_summary)
delta = {
    key: with_metrics[key] - without_metrics[key]
    for key in with_metrics.keys() & without_metrics.keys()
}

payload = {
    "with_cohort_offsets": {
        "summary": with_summary,
        "flaredown_compare": with_flaredown,
        "ibs_compare": with_ibs,
        "test_metrics": with_metrics,
    },
    "without_cohort_offsets": {
        "summary": without_summary,
        "flaredown_compare": without_flaredown,
        "ibs_compare": without_ibs,
        "test_metrics": without_metrics,
    },
    "delta_with_minus_without": delta,
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "Comparison complete"
echo "With offsets: $WITH_OFFSETS_OUTPUT_DIR"
echo "Without offsets: $NO_OFFSETS_OUTPUT_DIR"
echo "Aggregate comparison: $AGGREGATE_OUTPUT"
