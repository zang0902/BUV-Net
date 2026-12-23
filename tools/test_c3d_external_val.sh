#!/bin/bash

# Script to test C3D model on external validation set

echo "=========================================="
echo "Testing C3D on external validation set"
echo "=========================================="

python tools/test.py \
    configs/recognition/c3d/c3d_sports1m-pretrained_8xb30-16x1x1-45e_ucf101-rgb_fold4_external_val_testonly_v2.py \
    work_dirs_0205/c3d_fold4/best_acc_top1_epoch_10.pth \
    --work-dir work_dirs/c3d/external_val_results \
    --dump work_dirs/c3d/external_val_results/external_val_predictions.pkl

echo "=========================================="
echo "C3D testing completed!"
echo "Results saved in work_dirs/c3d/external_val_results"
echo "=========================================="
