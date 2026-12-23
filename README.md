# BUV-Net

Official implementation of "Video-based deep learning for breast cancer diagnosis using ultrasound in female patients across multiple centers".

BUV-Net classifies breast lesions as benign or malignant from ultrasound videos. It combines a video branch with a
keyframe-guided branch, and aggregates the video clips of a patient (views A–E) into one patient-level prediction.

## Overview

![Overview of the dataset, scanning protocol and BUV-Net](assets/overview.png)

**a**, Dataset composition and class distribution. **b**, Multi-center data distribution. **c**, Dual-branch framework.
**d**, Scanning protocol: transverse (A and D) and longitudinal (B and E) directions, with standard clinical,
motion-controlled and multi-directional scanning. **e**, Cross-view aggregation module.

## Usage

The code is based on [MMAction2 v1.2.0](https://github.com/open-mmlab/mmaction2).

### Installation

The experiments in the paper used Python 3.9 and PyTorch 2.0.1.

```shell
conda create --name buvnet python=3.9 -y
conda activate buvnet
pip install torch==2.0.1 torchvision==0.15.2   # choose the build that matches your CUDA version
pip install "numpy<2" openmim
mim install "mmengine>=0.7.1,<1.0.0" "mmcv>=2.0.0,<2.2.0"

git clone https://github.com/zang0902/BUV-Net.git
cd BUV-Net
pip install -v -e .
pip install -r projects/buv_net/requirements.txt   # cross-view aggregation
```

### Data preparation

Dataset locations are set with two environment variables:

| Variable | Dataset | Default |
|---|---|---|
| `BUVNET_DATA_ROOT` | Multi-center dataset | `data/buv_net` |
| `BUSV_DATA_ROOT` | External BUSV dataset | `data/busv` |

```shell
export BUVNET_DATA_ROOT=/your/path/buv_net
export BUSV_DATA_ROOT=/your/path/busv
```

```
$BUVNET_DATA_ROOT/
├── videos/              # <case>-<view>.avi, view = A, B, C, D or E
├── keyframes/           # <case>-<view>.npy, keyframe features of the video with the same name
└── labels/
    ├── train.txt        # one "<file name>,<label>" per line; 0 = benign, 1 = malignant
    ├── val.txt
    ├── test.txt
    └── holdout.txt      # internal hold-out set used in the reader study
$BUSV_DATA_ROOT/         # same layout; one video per case, labels/test.txt
```

Each `.npy` file is a `float32` array of shape `[number of keyframes, 1, 768]`, with at most 32 keyframes.

This repository takes pre-extracted keyframe features as input. The reinforcement learning-based keyframe extraction
module is covered by a granted Chinese invention patent (ZL 2023 1 0462281.1; CN116486304B), and its code is not included.

### Training and evaluation

Run all commands from the repository root.

```shell
# 1. Train BUV-Net (4 GPUs by default)
WORK_DIR=work_dirs/buv_net/train bash scripts/experiments/buv_net/train/buvnet_train.sh

# 2. Evaluate on the test set
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval.sh

# 3. Zero-shot evaluation on BUSV
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_eval_external_val_testonly.sh

# 4. Cross-view aggregation: save features, train, evaluate
CHECKPOINT=work_dirs/buv_net/train/epoch_20.pth bash scripts/experiments/buv_net/eval/buvnet_dump_features.sh
bash projects/buv_net/scripts/train_cva_fusion_multi_views.sh
CHECKPOINT=projects/buv_net/saves/cva_fusion_multi_view/YYYYMMDD-HHMMSS/cva_fusion_multi_view_best.pth \
    bash projects/buv_net/scripts/test_cva_fusion_multi_views.sh
```

See [projects/buv_net/README.md](projects/buv_net/README.md) for details.

### Main files

| Path | Content |
|---|---|
| `configs/recognition/buv_net/` | Model configurations ([README](configs/recognition/buv_net/README.md)) |
| `mmaction/models/recognizers/recognizer3d_keyframe_attn.py` | Dual-branch model: video features + keyframe features |
| `mmaction/models/heads/buvnet_head.py` | Classification head |
| `mmaction/models/losses/BalancedSoftmaxLoss.py` | Balanced Softmax Loss |
| `mmaction/datasets/video_keyframe_dataset.py` | Dataset that loads videos and keyframe features |
| `projects/buv_net/` | Cross-view aggregation module |
| `scripts/experiments/buv_net/` | Training and evaluation scripts |

## Reader study

![Reader study design](assets/readerstudy.png)

<details>
<summary>Case examples (videos, about 45 MB)</summary>

### Radiologists corrected their diagnosis with AI assistance

The second-round diagnosis was incorrect and was corrected in the third round, with AI assistance.

**Example 1 (ground truth: malignant)**

| A: transverse, standard clinical scanning | B: longitudinal, standard clinical scanning |
|:---:|:---:|
| ![Example 1, view A](assets/e1-a.gif) | ![Example 1, view B](assets/e1-b.gif) |

**Example 2 (ground truth: benign)**

| A: transverse, standard clinical scanning | B: longitudinal, standard clinical scanning |
|:---:|:---:|
| ![Example 2, view A](assets/e2-a.gif) | ![Example 2, view B](assets/e2-b.gif) |

### Radiologists did not adopt the correct AI prediction

The AI prediction was correct, but the radiologists kept their second-round diagnosis in the third round.

**Example 3 (ground truth: benign)**

| D: transverse, motion-controlled scanning | E: longitudinal, motion-controlled scanning |
|:---:|:---:|
| ![Example 3, view D](assets/e3-d.gif) | ![Example 3, view E](assets/e3-e.gif) |

**Example 4 (ground truth: malignant)**

| A: transverse, standard clinical scanning | B: longitudinal, standard clinical scanning |
|:---:|:---:|
| ![Example 4, view A](assets/e4-a.gif) | ![Example 4, view B](assets/e4-b.gif) |

</details>

## License

This project is released under the [GNU General Public License v3.0](LICENSE).

The code from MMAction2 remains under the [Apache License 2.0](LICENSES/Apache-2.0.txt).
See [NOTICE](NOTICE) for the files covered by each license.

## Citation

The paper has not been published yet. The full reference will be added on publication.

```BibTeX
@unpublished{buvnet,
    title={Video-based deep learning for breast cancer diagnosis using ultrasound in female patients across multiple centers},
    author={Huang, Ruobing and Wu, Jiayi and Tang, Guoxue and Zeng, Jiajun and others},
    note={Manuscript under review}
}
```

## Acknowledgements

This project is built on [MMAction2](https://github.com/open-mmlab/mmaction2). The Balanced Softmax Loss is adapted from
[BalancedMetaSoftmax](https://github.com/jiawei-ren/BalancedMetaSoftmax). We thank the contributors of both projects.
