#!/usr/bin/env bash
# Save BUV-Net features for cross-view aggregation (projects/buv_net/).
# Usage: CHECKPOINT=<weights> bash scripts/experiments/buv_net/eval/buvnet_dump_features.sh [splits]

set -e

CONFIG="configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_dumpfeat.py"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained model weights}"
PORT="${PORT:-25558}"
FEAT_ROOT="projects/buv_net/data/feats/ours_pre_feats"

if [ $# -eq 0 ]; then
    set -- train val test holdout
fi

for SPLIT in "$@"; do
    OUT="$FEAT_ROOT/$SPLIT"
    # The internal hold-out set is stored under the name used in configs/data/*.yaml
    if [ "$SPLIT" = "holdout" ]; then OUT="$FEAT_ROOT/external_val"; fi
    echo "Saving features: $SPLIT -> $OUT"
    BUVNET_SPLIT="$SPLIT" BUVNET_FEAT_DIR="$OUT" PORT="$PORT" \
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
        bash tools/dist_test.sh "$CONFIG" "$CHECKPOINT" 1
done
