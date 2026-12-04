#!/usr/bin/env bash
set -euo pipefail

ROOT_DATA_DIR="${ROOT_DATA_DIR:-$HOME/data}"
PRETRAIN_MODEL_PATH="${PRETRAIN_MODEL_PATH:-$ROOT_DATA_DIR/gbdt_ai4fooddb_temporal/full_analysis_coupling_v2/best_model.json}"
FLAREDOWN_ROOT="${FLAREDOWN_ROOT:-$ROOT_DATA_DIR/FlareDown.csv}"
MODEL_SEEDS="${MODEL_SEEDS:-0,1,2}"
FLAREDOWN_SPLIT_SEED="${FLAREDOWN_SPLIT_SEED:-0}"
FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRIOR_STRENGTH="${PRIOR_STRENGTH:-0.02}"
COUPLING_WEIGHT_SCALE="${COUPLING_WEIGHT_SCALE:-2.0}"
COUPLING_WARMUP_EPOCHS="${COUPLING_WARMUP_EPOCHS:-8}"
COUPLED_OUTPUT_DIR="${COUPLED_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/coupled_finetune_3seeds}"
NO_COUPLING_OUTPUT_DIR="${NO_COUPLING_OUTPUT_DIR:-$ROOT_DATA_DIR/flaredown/no_coupling_finetune_3seeds}"
PAIRED_COMPARE_DIR="${PAIRED_COMPARE_DIR:-$ROOT_DATA_DIR/flaredown/paired_compare_3seeds}"
PAIRED_AGGREGATE_OUTPUT="${PAIRED_AGGREGATE_OUTPUT:-$PAIRED_COMPARE_DIR/paired_compare_aggregate.json}"

echo "[1/4] Training coupled FlareDown suite"
python -m digest.transfer \
  --pretrained-model "$PRETRAIN_MODEL_PATH" \
  --target-cohort flaredown \
  --flaredown-root "$FLAREDOWN_ROOT" \
  --split-seed "$FLAREDOWN_SPLIT_SEED" \
  --model-seeds "$MODEL_SEEDS" \
  --output-dir "$COUPLED_OUTPUT_DIR" \
  --epochs "$FINETUNE_EPOCHS" \
  --learning-rate "$LEARNING_RATE" \
  --prior-strength "$PRIOR_STRENGTH" \
  --coupling on \
  --cross-domain-direction gi_to_mh \
  --coupling-weight-scale "$COUPLING_WEIGHT_SCALE" \
  --coupling-warmup-epochs "$COUPLING_WARMUP_EPOCHS" \
  --select-best-by-coupling

echo "[2/4] Training no-coupling FlareDown suite"
python -m digest.transfer \
  --pretrained-model "$PRETRAIN_MODEL_PATH" \
  --target-cohort flaredown \
  --flaredown-root "$FLAREDOWN_ROOT" \
  --split-seed "$FLAREDOWN_SPLIT_SEED" \
  --model-seeds "$MODEL_SEEDS" \
  --output-dir "$NO_COUPLING_OUTPUT_DIR" \
  --epochs "$FINETUNE_EPOCHS" \
  --learning-rate "$LEARNING_RATE" \
  --prior-strength "$PRIOR_STRENGTH" \
  --coupling off \
  --disable-patient-warmup \
  --coupling-weight-scale 1.0 \
  --coupling-warmup-epochs 1

echo "[3/4] Running paired coupled-vs-no-coupling comparisons"
mkdir -p "$PAIRED_COMPARE_DIR"
compare_paths=()
IFS=',' read -r -a seed_array <<< "$MODEL_SEEDS"
for seed in "${seed_array[@]}"; do
  seed="$(echo "$seed" | xargs)"
  compare_output="$PAIRED_COMPARE_DIR/paired_compare_seed_${seed}.json"
  python -m digest.transfer_eval compare-flaredown-trained \
    --coupled-model "$COUPLED_OUTPUT_DIR/model_seed_${seed}/best_model.json" \
    --no-coupling-model "$NO_COUPLING_OUTPUT_DIR/model_seed_${seed}/best_model.json" \
    --coupled-summary "$COUPLED_OUTPUT_DIR/model_seed_${seed}/summary.json" \
    --no-coupling-summary "$NO_COUPLING_OUTPUT_DIR/model_seed_${seed}/summary.json" \
    --flaredown-root "$FLAREDOWN_ROOT" \
    --output "$compare_output"
  compare_paths+=("$compare_output")
done

echo "[4/4] Writing paired aggregate summary"
python - "$PAIRED_AGGREGATE_OUTPUT" "${compare_paths[@]}" <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

output_path = Path(sys.argv[1])
compare_paths = [Path(path) for path in sys.argv[2:]]
rows = [json.loads(path.read_text(encoding="utf-8")) for path in compare_paths]

aggregate = {
    "n_runs": len(rows),
    "mean_delta_coupling_spearman": mean(row["delta_vs_no_coupling"]["coupling_spearman"] for row in rows),
    "mean_delta_coupling_slope": mean(row["delta_vs_no_coupling"]["coupling_slope"] for row in rows),
    "mean_delta_gi_auc": mean(row["delta_vs_no_coupling"]["gi_auc"] for row in rows),
    "mean_delta_mh_auc": mean(row["delta_vs_no_coupling"]["mh_auc"] for row in rows),
    "mean_delta_gi_brier": mean(row["delta_vs_no_coupling"]["gi_brier"] for row in rows),
    "mean_delta_mh_brier": mean(row["delta_vs_no_coupling"]["mh_brier"] for row in rows),
    "n_coupling_improved": sum(1 for row in rows if row["verdict"]["coupling_improved"]),
    "n_gi_not_hurt": sum(1 for row in rows if row["verdict"]["gi_prediction_not_hurt"]),
    "n_mh_not_hurt": sum(1 for row in rows if row["verdict"]["mh_prediction_not_hurt"]),
    "n_overall_pass": sum(1 for row in rows if row["verdict"]["overall_pass"]),
}

payload = {
    "paired_compare_paths": [str(path) for path in compare_paths],
    "aggregate": aggregate,
    "runs": rows,
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "Complete"
echo "Coupled suite: $COUPLED_OUTPUT_DIR"
echo "No-coupling suite: $NO_COUPLING_OUTPUT_DIR"
echo "Paired compares: $PAIRED_COMPARE_DIR"
echo "Paired aggregate: $PAIRED_AGGREGATE_OUTPUT"
