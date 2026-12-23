#!/usr/bin/env bash
# BUV-Net External Validation - Test Only
# This script evaluates the model on external validation data (test only mode)

set -e

# Configuration
CONFIG="configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_external_val_testonly.py"
GPUS=1

# Trained model weights (required)
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained model weights}"

# Output path for predictions
OUTPUT_PKL="${OUTPUT_PKL:-work_dirs/buv_net/scores_busv/test.pkl}"

echo "Running external validation (test only)..."
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT_PKL"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" bash tools/dist_test.sh \
    "$CONFIG" \
    "$CHECKPOINT" \
    $GPUS \
    --dump "$OUTPUT_PKL"

echo "External validation completed. Results saved to: $OUTPUT_PKL"
