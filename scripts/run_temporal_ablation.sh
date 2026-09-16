#!/usr/bin/env bash
set -euo pipefail

# Storage-light screen for the synthetic gut-brain benchmark. Override OUTPUT
# to retain results; the default is a timestamped directory under /tmp.
OUTPUT="${OUTPUT:-/tmp/gbdt-temporal-ablation-$(date -u +%Y%m%dT%H%M%SZ)}"
PATIENTS="${PATIENTS:-100}"
OBSERVATIONS="${OBSERVATIONS:-50}"
EPOCHS="${EPOCHS:-12}"
SEEDS="${SEEDS:-0 1 2}"
RECOMMENDATION_POLICY="${RECOMMENDATION_POLICY:-coefficients}"

python scripts/run_component_ablation.py \
  --output "$OUTPUT" --dataset synthetic --scenario combined \
  --patients "$PATIENTS" --observations "$OBSERVATIONS" --epochs "$EPOCHS" \
  --recommendation-policy "$RECOMMENDATION_POLICY" \
  --seeds $SEEDS \
  --variants reference no_state no_latent_state no_lags \
    no_lags_no_state no_recurrence no_history_bundle no_temporal_bundle \
    no_history_no_recurrence no_temporal_proxy temporal_proxy_only \
    history_recurrence_only

echo "Results: $OUTPUT"
echo "Summary: $OUTPUT/summary.md"
