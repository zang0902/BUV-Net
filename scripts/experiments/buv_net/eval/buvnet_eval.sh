#!/usr/bin/env bash
# BUV-Net Evaluation Script
# This script evaluates the trained BUV-Net model on the test set

set -e

# Configuration
CONFIG="configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py"
GPUS=1

# Trained model weights (required)
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained model weights}"

# Output path for predictions (optional)
OUTPUT_PKL="${OUTPUT_PKL:-work_dirs/buv_net/scores/test.pkl}"

echo "Evaluating BUV-Net..."
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT_PKL"

bash tools/dist_test.sh \
    "$CONFIG" \
    "$CHECKPOINT" \
    $GPUS \
    --dump "$OUTPUT_PKL"

echo "Evaluation completed. Results saved to: $OUTPUT_PKL"
