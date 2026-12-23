# BUV-Net Configuration Files

This directory contains all configuration files for BUV-Net (Breast Ultrasound Video Network).

## Configuration Files

| File Name | Description |
|-----------|-------------|
| `buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py` | Base configuration using Balanced Softmax Loss and keyframe attention mechanism (used in the paper) |
| `buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_dumpfeat.py` | Saves features for cross-view aggregation |
| `buv_net-large-p14-res224_clip-kinetics710-pre_u8_kinetics400-rgb_ours.py` | Large model configuration (provided as a reference; not used in the paper) |
| `buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_external_val.py` | External validation configuration |
| `buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_external_val_testonly.py` | External validation test-only configuration |
| `buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn_external_val_testonly_dumpfeat.py` | External validation test-only configuration with feature dumping |

## Usage

### Training

```bash
# Train with default configuration
python tools/train.py \
    configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py

# Specify working directory and random seed
python tools/train.py \
    configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py \
    --cfg-options work_dir=work_dirs/buv_net/balancedloss_keyframe_attn --seed 32

# Multi-GPU distributed training
CUDA_VISIBLE_DEVICES=0,1,2,3 PORT=25555 bash tools/dist_train.sh \
    configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py \
    4 --cfg-options work_dir=work_dirs/buv_net/balancedloss_keyframe_attn --seed 32
```

### Evaluation

```bash
# Single GPU evaluation
python tools/test.py \
    configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py \
    work_dirs/buv_net/balancedloss_keyframe_attn/epoch_20.pth

# Multi-GPU distributed evaluation
CUDA_VISIBLE_DEVICES=0 bash tools/dist_test.sh \
    configs/recognition/buv_net/buv_net-base-p16-res224_clip-kinetics710-pre_8xb32-u8_kinetics700-rgb_ours_balancedloss_keyframe_attn.py \
    work_dirs/buv_net/balancedloss_keyframe_attn/epoch_20.pth \
    1 --dump work_dirs/buv_net/scores/test.pkl
```

### Using Experiment Scripts

```bash
# Training script
bash scripts/experiments/buv_net/train/buvnet_train.sh

# Evaluation script
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval.sh
```

## Model Components

### Recognizer3D_Keyframe_attn
- Location: `mmaction/models/recognizers/recognizer3d_keyframe_attn.py`
- Function: 3D recognizer with integrated keyframe attention mechanism
- Features:
  - Uses multi-head attention to fuse keyframe features
  - Supports feature export functionality

### BuvNetHead
- Location: `mmaction/models/heads/buvnet_head.py`
- Function: BUV-Net classification head for keyframe feature fusion
- Features:
  - Supports pretrained weight loading
  - Configurable dropout rate

### BalancedSoftmaxLoss
- Location: `mmaction/models/losses/BalancedSoftmaxLoss.py`
- Function: Balanced Softmax loss function for handling class imbalance
- Features:
  - Adjusts loss based on class frequencies
  - Supports custom frequency files

### VideoKeyframeDataset
- Location: `mmaction/datasets/video_keyframe_dataset.py`
- Function: Video dataset that loads keyframe features simultaneously
- Features:
  - Supports simultaneous loading of video and keyframes
  - Automatic keyframe padding handling
  - Supports multi-view data

## Data Path Configuration

Paths are built from the environment variables `BUVNET_DATA_ROOT` (default `data/buv_net`) and
`BUSV_DATA_ROOT` (default `data/busv`). The expected directory layout is described in the
[main README](../../../README.md#data-preparation).

## Class Frequency File (`freq.json`)

`BalancedSoftmaxLoss` requires the per-class sample counts of the training set.
`data/freq.json` is a JSON array whose *i*-th element is the number of training
samples of class *i* (0-indexed, matching the class labels used in the
annotation files). Example:

```json
[17605, 6575]
```

i.e. 17,605 samples of class 0 and 6,575 samples of class 1.

To generate it, count the label occurrences in your training annotation file
(for a comma-separated `train.txt` with the label in the second column):

```bash
python - "$BUVNET_DATA_ROOT/labels/train.txt" configs/recognition/buv_net/data/freq.json <<'EOF'
import json, sys
from collections import Counter
counts = Counter(int(line.split(',')[1]) for line in open(sys.argv[1]) if line.strip())
if set(counts) != {0, 1}:
    raise ValueError(f'labels must be 0 and 1, found {dict(counts)}')
json.dump([counts[0], counts[1]], open(sys.argv[2], 'w'))
EOF
```

For BUSV, use `"$BUSV_DATA_ROOT/labels/train.txt"` and `"$BUSV_DATA_ROOT/labels/train_freq.json"`.

Notes:

- The class order must match the class labels used by the dataset (class 0 first).
- Most base configs point to `configs/recognition/buv_net/data/freq.json`.
- `..._external_val.py` reads `$BUSV_DATA_ROOT/labels/train_freq.json`.
- The Stage-2 fusion training in `projects/buv_net/` uses the same format via
  the `--freq_json` argument of `views_fusion.py`.

## Notes

1. **Data Paths**: Please ensure data paths in configuration files are correct before use
2. **GPU Memory**: BUV-Net models are large, recommend using GPUs with 16GB+ VRAM
3. **Pretrained Weights**: Configuration files use Kinetics-710 pretrained weights by default
4. **Class Frequencies**: BalancedSoftmaxLoss requires correct class frequency files. Most configs point to `data/freq.json` (in this directory); `..._external_val.py` reads `$BUSV_DATA_ROOT/labels/train_freq.json`
5. **Base vs. Large**: All results reported in the paper use the **base** configuration. The `large` config is included for reference only

## Related Documentation

- [MMAction2 Documentation](https://mmaction2.readthedocs.io/)
- [UniFormerV2 Paper](https://arxiv.org/abs/2211.09552)
- [Experiment Scripts](../../../scripts/experiments/README.md)
