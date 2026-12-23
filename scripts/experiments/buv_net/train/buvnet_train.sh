#!/usr/bin/env bash
# BUV-Net Training Script
# This script trains the BUV-Net model with balanced loss on keyframe data using attention mechanism

set -e

# Configuration
CONFIG="configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py"
GPUS=4
WORK_DIR="${WORK_DIR:-work_dirs/buv_net/train}"
SEED="${SEED:-32}"
PORT="${PORT:-25555}"

echo "Training BUV-Net..."
echo "Config: $CONFIG"
echo "GPUs: $GPUS"
echo "Work directory: $WORK_DIR"
echo "Random seed: $SEED"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" PORT=$PORT bash tools/dist_train.sh \
    "$CONFIG" \
    $GPUS \
    --seed "$SEED" \
    --cfg-options work_dir="$WORK_DIR"

echo "Training completed. Results saved to: $WORK_DIR"
