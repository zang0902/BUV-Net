#!/bin/bash

# Script to test all 4 models on external validation set
# Models: VideoMAE, TPN, TimeSformer, C3D

WORK_DIR_BASE="work_dirs"
CONFIG_DIR="configs/recognition"

echo "=========================================="
echo "Testing 4 models on external validation set"
echo "=========================================="
echo ""

# 1. VideoMAE
echo "[1/4] Testing VideoMAE..."
python tools/test.py \
    ${CONFIG_DIR}/videomae/vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_fold4_external_val_testonly.py \
    work_dirs_0205/videomae_fold4/best_acc_top1_epoch_150.pth \
    --work-dir ${WORK_DIR_BASE}/videomae/external_val_results \
    --dump ${WORK_DIR_BASE}/videomae/external_val_results/external_val_predictions.pkl

echo ""

# 2. TPN
echo "[2/4] Testing TPN..."
python tools/test.py \
    ${CONFIG_DIR}/tpn/tpn-slowonly_imagenet-pretrained-r50_8xb8-8x8x1-150e_kinetics400-rgb_fold4_external_val_testonly.py \
    work_dirs_0205/tpn_fold4/best_acc_top1_epoch_130.pth \
    --work-dir ${WORK_DIR_BASE}/tpn/external_val_results \
    --dump ${WORK_DIR_BASE}/tpn/external_val_results/external_val_predictions.pkl

echo ""

# 3. TimeSformer
echo "[3/4] Testing TimeSformer..."
python tools/test.py \
    ${CONFIG_DIR}/timesformer/timesformer_spaceOnly_8xb8-8x32x1-15e_kinetics400-rgb_fold4_external_val_testonly.py \
    work_dirs_0205/timesformer_fold4/best_acc_top1_epoch_6.pth \
    --work-dir ${WORK_DIR_BASE}/timesformer/external_val_results \
    --dump ${WORK_DIR_BASE}/timesformer/external_val_results/external_val_predictions.pkl

echo ""

# 4. C3D
echo "[4/4] Testing C3D..."
python tools/test.py \
    ${CONFIG_DIR}/c3d/c3d_sports1m-pretrained_8xb30-16x1x1-45e_ucf101-rgb_fold4_external_val_testonly.py \
    work_dirs_0205/c3d_fold4/best_acc_top1_epoch_10.pth \
    --work-dir ${WORK_DIR_BASE}/c3d/external_val_results \
    --dump ${WORK_DIR_BASE}/c3d/external_val_results/external_val_predictions.pkl

echo ""
echo "=========================================="
echo "All models tested successfully!"
echo "Results saved in respective work_dirs"
echo "=========================================="
