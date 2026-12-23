#!/usr/bin/env bash
# BUV-Net External Validation - Feature Dumping
# This script evaluates the model on external validation data and dumps features for downstream analysis

set -e

# Configuration
CONFIG="configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_external_val_testonly_dumpfeat.py"
GPUS=1
PORT="${PORT:-25557}"

# Trained model weights (required)
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the trained model weights}"

echo "Running external validation with feature dumping..."
echo "Config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Features will be saved automatically (fusion_feat_dump=True in config)"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PORT=$PORT bash tools/dist_test.sh \
    "$CONFIG" \
    "$CHECKPOINT" \
    $GPUS

echo "Feature dumping completed."
