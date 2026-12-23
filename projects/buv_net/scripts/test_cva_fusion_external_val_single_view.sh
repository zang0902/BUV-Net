#!/bin/bash

# Test CVA Fusion model on external validation set with single view (no augmentation)
# Uses trained multi-view model weights but duplicates the single view 5 times
# This serves as a baseline for comparison with the augmented version

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python projects/buv_net/views_fusion.py \
    --mode test \
    --model cva_fusion \
    --view_type external_val_single_view \
    --lr 0.0003 \
    --batch_size 256 \
    --num_epochs 50 \
    --val_interval 1 \
    --val_metric f1 \
    --optim adamw \
    --loss_type balanced_softmax \
    --dump \
    --warmup_ratio 0.1 \
    --warmup_start_lr 0.000001 \
    --warmup_end_lr=0.0003 \
    --cosine_eta_min=0.000001 \
    --checkpoint_path "${CHECKPOINT:?Set CHECKPOINT to the trained fusion weights}"
