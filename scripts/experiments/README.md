# Experiment Scripts

This directory contains all experiment-related training and evaluation scripts for BUV-Net.

## Directory Structure

```
experiments/
├── README.md
└── buv_net/           # BUV-Net experiment scripts
    ├── train/          # Training scripts
    └── eval/           # Evaluation scripts
```

## Training Scripts

| Script Name | Description |
|-------------|-------------|
| `buvnet_train.sh` | Main training script for BUV-Net with balanced loss and keyframe attention |

## Evaluation Scripts

| Script Name | Description |
|-------------|-------------|
| `buvnet_eval.sh` | Standard evaluation on test set |
| `buvnet_dump_features.sh` | Saves features of the internal splits, the input of cross-view aggregation |
| `buvnet_eval_external_val_testonly.sh` | External validation evaluation (test-only mode) |
| `buvnet_eval_external_val_dumpfeat.sh` | External validation with feature dumping — saves the features of BUSV |

## Usage

Run all scripts from the repository root. The evaluation scripts require `CHECKPOINT`.

```bash
# Training
bash scripts/experiments/buv_net/train/buvnet_train.sh

# Evaluation on the test set
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval.sh

# External validation
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval_external_val_testonly.sh

# External validation with feature dumping
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval_external_val_dumpfeat.sh
```

## Configuration

### Training Script (`buvnet_train.sh`)

Key parameters:
- `CONFIG`: Path to the training configuration file
- `GPUS`: Number of GPUs to use
- `WORK_DIR`: Output directory for training checkpoints
- `SEED`: Random seed for reproducibility
- `PORT`: Port number for distributed training

### Evaluation Scripts

Key parameters:
- `CONFIG`: Path to the evaluation configuration file
- `GPUS`: Number of GPUs to use
- `CHECKPOINT`: Path to the trained model checkpoint
- `OUTPUT_PKL`: Output path for evaluation results (optional)

## Notes

1. **GPU Settings**: Update `CUDA_VISIBLE_DEVICES` before running scripts based on available GPUs
2. **Port Settings**: Different `PORT` values are required for multiple GPU training to avoid conflicts
3. **Work Directory**: Update `WORK_DIR` path in training script based on your setup
4. **Checkpoint Path**: Update `CHECKPOINT` path in evaluation scripts to point to your trained model
5. **Output Path**: Specify `OUTPUT_PKL` for saving evaluation results

## Feature Export → Cross-View Aggregation

`buvnet_dump_features.sh` saves the features of the train, val, test and hold-out sets to
`projects/buv_net/data/feats/ours_pre_feats/`, where the cross-view aggregation module reads them
(see [projects/buv_net/README.md](../../projects/buv_net/README.md)). `buvnet_eval_external_val_dumpfeat.sh`
does the same for BUSV.

## Related Documentation

- [BUV-Net Configuration Docs](../../configs/recognition/buv_net/)
- [MMAction2 Documentation](https://mmaction2.readthedocs.io/)
