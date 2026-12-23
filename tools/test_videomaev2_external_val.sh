#!/bin/bash

# Script to test VideoMAE V2 model on external validation set

echo "=========================================="
echo "Testing VideoMAE V2 on external validation set"
echo "=========================================="

python tools/test.py \
    configs/recognition/videomaev2/vit-base-p16_videomaev2-vit-g-dist-k710-pre_16x4x1_kinetics-br_multicenter_fold4_external_val_testonly.py \
    work_dirs/videomaev2_vidcls_br_multicenter_fold4_vitg/best_acc_top1_epoch_4.pth \
    --work-dir work_dirs/videomaev2/external_val_results \
    --dump work_dirs/videomaev2/external_val_results/external_val_predictions.pkl

echo "=========================================="
echo "VideoMAE V2 testing completed!"
echo "Results saved in work_dirs/videomaev2/external_val_results"
echo "=========================================="
