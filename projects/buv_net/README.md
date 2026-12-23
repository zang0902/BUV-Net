# BUV-Net Cross-View Aggregation (CVA) — Custom Implementations

This directory implements the cross-view aggregation (fusion) stage of the BUV-Net
framework. It is not part of the upstream MMAction2 codebase.

## Two-Stage Pipeline

```
Stage 1: BUV-Net (MMAction2)                        Stage 2: cross-view aggregation (this directory)
buvnet_train.sh ──► buvnet_dump_features.sh ──────► views_fusion.py --mode train | test
                    one <video>-<view>.pth per video   patient-level prediction

Baseline without Stage 2:
buvnet_train.sh ──► buvnet_eval.sh ───────────────► views_fusion.py --mode post_fusion
                    per-video scores (test.pkl)        patient-level prediction
```

1. **Stage 1**: Train BUV-Net with the configs in `configs/recognition/buv_net/`, then save the fused features
   of each video (before the classification head) with
   `scripts/experiments/buv_net/eval/buvnet_dump_features.sh`.
2. **Stage 2**: Train the cross-view aggregation model on these features. It gives one prediction per patient.

## Directory Structure

| File | Description |
|------|-------------|
| `views_fusion.py` | Main entry: train / test / post_fusion for the fusion models |
| `dataloader.py` | Dataset classes that load per-view feature `.pth` files |
| `config_utils.py` | Loads the YAML configs and fills in the dataset roots |
| `post_views_fusion.py` | Score-level (post) fusion across views / clips |
| `balanced_softmax_loss.py` | Balanced Softmax loss for class imbalance (used in Stage 2) |
| `models/fusion_layer.py` | Fusion models (cross-view attention based) and a small model registry |
| `configs/cva_fusion.yaml` | Model hyper-parameters for the CVA fusion model |
| `configs/data/*.yaml` | Data paths and view numbers per experiment setting |
| `scripts/*.sh` | Shell wrappers for training / testing / post-fusion |
| `saves/` | Training and test outputs (logs, configs, best checkpoints, prediction pkls) |
| `data/` | Model prediction score pkls used by post-fusion (video / image) |

## Key Components

### `dataloader.py` — dataset classes

| Class | Purpose |
|-------|---------|
| `MultiViewFeatureDataset` (V1) | Fixed number of views; for 2-view mode randomly picks one A/B and one D/E clip per sample |
| `MultiViewFeatureDatasetV2` | Like V1 but zero-pads missing views to a fixed count |
| `MultiViewFeatureDatasetV3` | Each case must have the configured number of feature files; a random subset of views is used and missing views are zero-padded to `max_view_num`; used for `multi_view` training/validation and external validation |
| `MultiViewFeatureDatasetV4` | Single-view external-validation videos, augmented into 5 virtual views (Gaussian noise, mixup, temporal resampling) |
| `MultiViewFeatureDatasetV4SingleView` | Single-view videos simply duplicated 5 times (ablation comparison) |
| `MultiViewFeatureDatasetV4RandomViews` | Single-view videos placed at a random view position with zero padding (simulates realistic missing views) |

Features are loaded from `feature_root`; each file is a `.pth` tensor of shape
`[N_segs, feature_dim]` (default 768) named `<video>-<view>.pth`.

### `models/fusion_layer.py` — fusion models

- `CvaFusionModel` — cross-view aggregation via multi-head cross-view attention
  (used for the paper's fusion results; selected with `model.type=CVAFusionModel`).
- `FusionModel` / `ImprovedFusionModel` — simpler pre-fusion baselines.
- `model_registry` — maps `type` strings used in `configs/*.yaml` to model classes.

### `views_fusion.py` — main entry

Run `python projects/buv_net/views_fusion.py` with:

| Argument | Description |
|----------|-------------|
| `--mode` | `train`, `test` (learnable fusion model) or `post_fusion` |
| `--model` | `cva_fusion`, `pre_fusion`, ... (must be in `model_registry`); or `avg_score`/`softmax_score`/`max_score` for post-fusion |
| `--view_type` | `full_view` (5 views), `partial_view` (2 views), `multi_view` (5 views; hold-out set with 2 views), `external_val_augmented`, `external_val_single_view`, `external_val_random_views` |
| `--loss_type` | `balanced_softmax` (requires `--freq_json`) or `cross_entropy` |
| `--optim` / `--lr` / `--num_epochs` / `--warmup_*` / `--cosine_eta_min` | Optimizer and schedule settings |
| `--checkpoint_path` | Trained fusion model weights (for `test` mode) |
| `--score_path` | Directory of prediction score `.pkl` files (for `post_fusion` mode) |

Metrics (Accuracy / Sensitivity / Specificity / F1 / Precision / AUROC) are
reported with 95% confidence intervals computed via bootstrap.

### `post_views_fusion.py` — score-level fusion

A baseline that combines the per-video scores of a model into a patient-level decision with `avg_score`,
`softmax_score` or `max_score`. It does not use the cross-view aggregation model. The input directory contains
`test.pkl` (and optionally `external_val.pkl`) written by `tools/test.py --dump`, in the order of the label file.

## Usage

Run all commands from the repository root.

```bash
# 1) Save BUV-Net features of the train, val, test and hold-out sets
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_dump_features.sh

# 2) Train the cross-view aggregation model
bash projects/buv_net/scripts/train_cva_fusion_multi_views.sh

# 3) Evaluate it on the test set and the hold-out set
CHECKPOINT=projects/buv_net/saves/cva_fusion_multi_view/YYYYMMDD-HHMMSS/cva_fusion_multi_view_best.pth \
    bash projects/buv_net/scripts/test_cva_fusion_multi_views.sh

# Baseline: score-level fusion of the predictions from buvnet_eval.sh
SCORE_DIR=work_dirs/buv_net/scores bash projects/buv_net/scripts/post_fusion.sh
```

For center-stratified evaluation, set `BUVNET_DATA_ROOT` to a directory whose label files are split by center and
repeat Stages 1 and 2 for each fold. Empty `projects/buv_net/data/feats/` between folds.

For BUSV, save the features with `buvnet_eval_external_val_dumpfeat.sh` and evaluate with
`test_cva_fusion_external_val_augmented.sh` (or `_single_view.sh`, `_random_views.sh`).

## Configs

- `configs/cva_fusion.yaml` — CVA fusion model hyper-parameters
  (`in_dim=768`, `hidden_dim=1024`, `out_dim=512`, `num_heads=4`).
- `configs/data/*.yaml` — data paths, label paths, and view numbers:

| View type | `view_num` | Notes |
|-----------|-----------|-------|
| `full_view.yaml` | 5 | internal train/val/test |
| `partial_view.yaml` | 2 | internal train/val, hold-out test |
| `multi_view.yaml` | 5 (train/val/test), 2 (hold-out) | default for CVA fusion experiments |
| `external_val_augmented.yaml` | 1 → 5 | single-view external val + augmentation |
| `external_val_single_view.yaml` | 1 → 5 | single-view external val, duplicated |
| `external_val_random_views.yaml` | 1 → 5 | single-view external val + zero padding |

## Notes

1. **Data paths**: Label paths use `BUVNET_DATA_ROOT` and `BUSV_DATA_ROOT` (see the main README).
   Feature paths (`*_data_path`) are relative to the repository root; edit them if your features are elsewhere.
2. **Dumped features**: The `.pth` features produced by Stage 1 must be
   accessible at the `*_data_path` configured in the chosen `configs/data/*.yaml`
   (e.g. `projects/buv_net/data/feats/ours_pre_feats/<split>/` or the dump
   directory directly).
3. **`freq.json`**: The class frequency file for `balanced_softmax` loss
   (`configs/recognition/buv_net/data/freq.json`) must contain the per-class
   sample counts of the training set.
4. **Reproducibility**: `torch.manual_seed(3487)` is set in `views_fusion.py`. Views are sampled with Python's `random` module,
   which is not seeded, so results vary slightly between runs.

## Related Documentation

- Main BUV-Net training / evaluation pipeline:
  [../../configs/recognition/buv_net/README.md](../../configs/recognition/buv_net/README.md)
- Feature export script:
  [../../scripts/experiments/buv_net/eval/buvnet_dump_features.sh](../../scripts/experiments/buv_net/eval/buvnet_dump_features.sh)
- Experiment scripts overview: [../../scripts/experiments/README.md](../../scripts/experiments/README.md)
