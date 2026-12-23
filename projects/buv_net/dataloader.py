# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os
import random
import warnings


def check_feature_coverage(labels, feature_names, feature_root):
    """Warn if annotated cases have no feature file, as they would be left out."""
    missing = sorted(set(labels) - set(feature_names))
    if missing:
        warnings.warn(f'{len(missing)} of {len(labels)} annotated cases have no features in {feature_root}')


## V1: Fixed-view dataset (consistent number of views for training and testing)
class MultiViewFeatureDataset(Dataset):
    def __init__(self, feature_root, label_path, view_num, feature_dim=768, num_classes=2, split='train'):
        self.feature_root = feature_root
        assert split in ['train', 'val', 'test'], "split must be in ['train', 'val', 'test']"
        self.split = split
        self.label_path = label_path
        self.view_num = view_num
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Data preprocessing
        feature_paths = {}
        video_list = []
        labels = {}

        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0][:-2]
                labels[video_name] = int(label)

        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0][:-2]
                if video_name not in feature_paths:
                    feature_paths[video_name] = []
                    video_list.append(video_name)
                feature_paths[video_name].append(os.path.join(self.feature_root, file_name))

        self.feature_paths = feature_paths
        check_feature_coverage(labels, feature_paths, feature_root)
        # Train information stored in dictionary, then create training list in order
        self.video_list = []
        self.label_list = []

        # Error checking
        for video_name in feature_paths:
            if len(feature_paths[video_name]) != self.view_num and self.view_num != 2 and len(feature_paths[video_name]) != 5:
                raise ValueError('{} view num is not equal to {}'.format(video_name, self.view_num))

            self.video_list.append(video_name)
            self.label_list.append(labels[video_name])

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, index):
        video_name = self.video_list[index]
        feature_paths = self.feature_paths[video_name]
        features = []

        if self.view_num == 2 and (self.split == 'train' or self.split == 'val'):
             # Group paths by suffix (assuming file name format "video_name-A.pth")
            groups = {'A': [], 'B': [], 'D': [], 'E': []}
            for path in feature_paths:
                filename = os.path.basename(path)
                suffix = filename.split('.')[0].split('-')[-1]
                if suffix in groups:
                    groups[suffix].append(path)

            # Randomly select one path from A/B
            ab_candidates = groups['A'] + groups['B']
            if not ab_candidates:
                raise ValueError(f"Video {video_name} lacks A/B paths")
            selected_ab = random.choice(ab_candidates)

            # Randomly select one path from D/E
            de_candidates = groups['D'] + groups['E']
            if not de_candidates:
                raise ValueError(f"Video {video_name} lacks D/E paths")
            selected_de = random.choice(de_candidates)
            # Combine selected paths and load features
            selected_paths = [selected_ab, selected_de]
            feature_paths = selected_paths

        for path in feature_paths:
            feature = torch.load(path)
            assert feature.shape[1] == self.feature_dim, "feature dim is not equal to {}".format(self.feature_dim)
            features.append(feature)
        features = torch.stack(features, dim=0)
        label = self.label_list[index]

        return features, label, video_name

## V2: Dataset with dynamic view numbers (can have missing views)
class MultiViewFeatureDatasetV2(Dataset):
    def __init__(self, feature_root, label_path, view_num, feature_dim=768, num_classes=2, split='train'):
        self.feature_root = feature_root
        assert split in ['train', 'val', 'test'], "split must be in ['train', 'val', 'test']"
        self.split = split
        self.label_path = label_path
        self.view_num = view_num
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Data preprocessing
        feature_paths = {}
        video_list = []
        labels = {}

        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0][:-2]
                labels[video_name] = int(label)

        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0][:-2]
                if video_name not in feature_paths:
                    feature_paths[video_name] = []
                    video_list.append(video_name)
                feature_paths[video_name].append(os.path.join(self.feature_root, file_name))

        self.feature_paths = feature_paths
        check_feature_coverage(labels, feature_paths, feature_root)
        # Train information stored in dictionary, then create training list in order
        self.video_list = []
        self.label_list = []

        # Error checking
        for video_name in feature_paths:
            if len(feature_paths[video_name]) != self.view_num and self.view_num != 2 and len(feature_paths[video_name]) != 5:
                raise ValueError('{} view num is not equal to {}'.format(video_name, self.view_num))

            self.video_list.append(video_name)
            self.label_list.append(labels[video_name])

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, index):
        video_name = self.video_list[index]
        feature_paths = self.feature_paths[video_name]
        features = []

        if self.view_num == 2 and (self.split == 'train' or self.split == 'val'):
             # Group paths by suffix (assuming file name format "video_name-A.pth")
            groups = {'A': [], 'B': [], 'D': [], 'E': []}
            for path in feature_paths:
                filename = os.path.basename(path)
                suffix = filename.split('.')[0].split('-')[-1]
                if suffix in groups:
                    groups[suffix].append(path)

            # Randomly select one path from A/B
            ab_candidates = groups['A'] + groups['B']
            if not ab_candidates:
                raise ValueError(f"Video {video_name} lacks A/B paths")
            selected_ab = random.choice(ab_candidates)

            # Randomly select one path from D/E
            de_candidates = groups['D'] + groups['E']
            if not de_candidates:
                raise ValueError(f"Video {video_name} lacks D/E paths")
            selected_de = random.choice(de_candidates)
            # Combine selected paths and load features
            selected_paths = [selected_ab, selected_de]
            feature_paths = selected_paths

        for path in feature_paths:
            feature = torch.load(path)
            assert feature.shape[1] == self.feature_dim, "feature dim is not equal to {}".format(self.feature_dim)
            features.append(feature)

        if self.view_num == 2 and (self.split == 'train' or self.split == 'val'):
            for i in range(3):
                features.append(torch.zeros_like(features[0]))

        features = torch.stack(features, dim=0)
        label = self.label_list[index]

        return features, label, video_name

## V3: Dataset with dynamic view numbers (can have missing views); also supports both testing and external validation
class MultiViewFeatureDatasetV3(Dataset):
    def __init__(self, feature_root, label_path, view_num, feature_dim=768, num_classes=2, split='train', max_view_num=5):
        self.feature_root = feature_root
        assert split in ['train', 'val', 'test', 'external_val'], 'split must be train, val, test or external_val'
        self.split = split
        self.label_path = label_path
        self.view_num = view_num
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_view_num = max_view_num

        # Data preprocessing
        feature_paths = {}
        video_list = []
        labels = {}

        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0][:-2]
                labels[video_name] = int(label)

        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0][:-2]
                if video_name not in feature_paths:
                    feature_paths[video_name] = []
                    video_list.append(video_name)
                feature_paths[video_name].append(os.path.join(self.feature_root, file_name))
                
        self.feature_paths = feature_paths
        check_feature_coverage(labels, feature_paths, feature_root)
        # Train information stored in dictionary, then create training list in order
        self.video_list = []
        self.label_list = []

        # Error checking
        for video_name in feature_paths:
            if len(feature_paths[video_name]) != self.view_num:
                raise ValueError('{} view num is not equal to {}'.format(video_name, self.view_num))
            
            self.video_list.append(video_name)
            self.label_list.append(labels[video_name])

    def __len__(self):
        return len(self.video_list)
    
    def __getitem__(self, index):
        video_name = self.video_list[index]
        paths = self.feature_paths[video_name]
        
        # Randomly select views and shuffle order
        if self.view_num == self.max_view_num:
            # n = random.randint(2, self.max_view_num)

            # v1 sampling: random quantity
            # # Parameter: p is probability of taking max_view_num-1
            # p = 0.2  # Customizable

            # # Randomly select whether to take max_view_num-1 or max_view_num
            # if random.random() < p:
            #     n = random.randint(2, self.max_view_num)
            # else:
            #     n = random.randint(4, self.max_view_num)

            # v2 sampling: fixed quantity
            p = 0.3
            n = 2 if random.random() < p else self.max_view_num

            selected_paths = random.sample(paths, n)
            random.shuffle(selected_paths)
        else:  # Only external_val does not need this operation
            selected_paths = paths
        
        features = []
        for path in selected_paths:
            feature = torch.load(path)  # Assume feature shape is [N_segs, D]
            assert feature.shape[1] == self.feature_dim
            features.append(feature)
        
        # Pad to fixed number of views
        while len(features) < self.max_view_num:
            features.append(torch.zeros_like(features[0]))  # Pad with zero vector
        
        features = torch.stack(features, dim=0)  # [N_views, N_segs, D]

        return features, self.label_list[index], video_name


## V4: Single-view dataset generates 5 virtual views via data augmentation (for external validation set)
class MultiViewFeatureDatasetV4(Dataset):
    """Single-view dataset with augmentation to generate 5 virtual views.

    Designed for external validation set where each video has only one view.
    Uses data augmentation to simulate multi-view scenario.

    Args:
        feature_root: Path to feature files (.pth files)
        label_path: Path to label file (.txt format: video_name,label)
        feature_dim: Feature dimension (default: 768)
        num_classes: Number of classes (default: 2)
        noise_std: Standard deviation for Gaussian noise (default: 0.01)
        mixup_lambda: Lambda for Mixup augmentation (default: 0.5)
    """

    def __init__(self, feature_root, label_path, feature_dim=768,
                 num_classes=2, noise_std=0.01, mixup_lambda=0.5):
        self.feature_root = feature_root
        self.label_path = label_path
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.noise_std = noise_std
        self.mixup_lambda = mixup_lambda
        self.max_view_num = 5

        # Validate parameters
        assert noise_std > 0, f"noise_std must be positive, got {noise_std}"
        assert 0 <= mixup_lambda <= 1, \
            f"mixup_lambda must be in [0, 1], got {mixup_lambda}"

        # Check feature_root exists
        if not os.path.exists(feature_root):
            raise ValueError(f"feature_root does not exist: {feature_root}")

        # Parse labels
        # Note: Unlike V1-V3, V4 does not use [:-2] because external validation
        # features have no view suffix (e.g., "video.pth" not "video-A.pth")
        self.labels = {}
        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0]
                self.labels[video_name] = int(label)

        # Build video list
        self.video_list = []
        self.feature_paths = {}
        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0]
                self.video_list.append(video_name)
                self.feature_paths[video_name] = os.path.join(
                    self.feature_root, file_name
                )

        check_feature_coverage(self.labels, self.video_list, feature_root)

        # Validate all videos have labels
        for video_name in self.video_list:
            if video_name not in self.labels:
                raise ValueError(f"No label found for video: {video_name}")

        print(f"Loaded {len(self.video_list)} videos from {feature_root}")

    def __len__(self):
        return len(self.video_list)

    def _temporal_resample(self, features):
        """Resample features along temporal dimension with replacement.

        Args:
            features: Tensor of shape [N_segs, D]

        Returns:
            Resampled features of same shape [N_segs, D]
        """
        n_segs = features.shape[0]
        # Random sampling with replacement
        indices = torch.multinomial(
            torch.ones(n_segs),
            num_samples=n_segs,
            replacement=True
        )
        return features[indices]

    def __getitem__(self, index):
        """Get augmented multi-view features for a single video.

        Returns:
            features: Tensor of shape [5, N_segs, feature_dim]
            label: int
            video_name: str
        """
        video_name = self.video_list[index]
        feature_path = self.feature_paths[video_name]

        # Load original feature [N_segs, D]
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        
        view1 = torch.load(feature_path)
        assert view1.shape[1] == self.feature_dim, \
            f"Feature dim mismatch: {view1.shape[1]} vs {self.feature_dim}"

        # View 2: Original + Gaussian noise
        noise = torch.randn_like(view1) * self.noise_std
        view2 = view1 + noise

        # View 3: Mixup of View1 and View2
        view3 = self.mixup_lambda * view1 + (1 - self.mixup_lambda) * view2

        # View 4: Temporal resampling of View1
        view4 = self._temporal_resample(view1)

        # View 5: Temporal resampling of View2
        view5 = self._temporal_resample(view2)

        # Stack all views [5, N_segs, D]
        features = torch.stack([view1, view2, view3, view4, view5], dim=0)

        label = self.labels[video_name]

        return features, label, video_name


## V5: Single-view dataset without augmentation, duplicates original features 5 times (for comparison experiments)
class MultiViewFeatureDatasetV4SingleView(Dataset):
    """Single-view dataset without augmentation - duplicate original feature 5 times.
    
    Designed for ablation study to compare with augmented version.
    Simply duplicates the original single view 5 times to match model input shape.
    
    Args:
        feature_root: Path to feature files (.pth files)
        label_path: Path to label file (.txt format: video_name,label)
        feature_dim: Feature dimension (default: 768)
        num_classes: Number of classes (default: 2)
    """

    def __init__(self, feature_root, label_path, feature_dim=768, num_classes=2):
        self.feature_root = feature_root
        self.label_path = label_path
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_view_num = 5

        # Check feature_root exists
        if not os.path.exists(feature_root):
            raise ValueError(f"feature_root does not exist: {feature_root}")

        # Parse labels
        self.labels = {}
        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0]
                self.labels[video_name] = int(label)

        # Build video list
        self.video_list = []
        self.feature_paths = {}
        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0]
                self.video_list.append(video_name)
                self.feature_paths[video_name] = os.path.join(
                    self.feature_root, file_name
                )

        check_feature_coverage(self.labels, self.video_list, feature_root)

        # Validate all videos have labels
        for video_name in self.video_list:
            if video_name not in self.labels:
                raise ValueError(f"No label found for video: {video_name}")

        print(f"Loaded {len(self.video_list)} videos from {feature_root}")

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, index):
        """Get single-view features duplicated 5 times.
        
        Returns:
            features: Tensor of shape [5, N_segs, feature_dim] (5 identical views)
            label: int
            video_name: str
        """
        video_name = self.video_list[index]
        feature_path = self.feature_paths[video_name]

        # Load original feature [N_segs, D]
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        
        view1 = torch.load(feature_path)
        assert view1.shape[1] == self.feature_dim, \
            f"Feature dim mismatch: {view1.shape[1]} vs {self.feature_dim}"

        # Duplicate the same view 5 times
        features = torch.stack([view1, view1, view1, view1, view1], dim=0)
        
        label = self.labels[video_name]

        return features, label, video_name


## V6: Single-view dataset simulates multi-view scenario - random view input, zeros for missing views
class MultiViewFeatureDatasetV4RandomViews(Dataset):
    """Single-view dataset simulating multi-view scenario with random view selection.
    
    Similar to MultiViewFeatureDatasetV3 behavior but for single-view external validation.
    - Randomly samples 1 view from available views (for external val, only 1 available)
    - Pads remaining views with zeros to reach max_view_num
    - This simulates realistic multi-view scenario where some views might be missing
    
    Args:
        feature_root: Path to feature files (.pth files)
        label_path: Path to label file (.txt format: video_name,label)
        feature_dim: Feature dimension (default: 768)
        num_classes: Number of classes (default: 2)
        max_view_num: Maximum number of views (default: 5)
    """

    def __init__(self, feature_root, label_path, feature_dim=768, num_classes=2, max_view_num=5):
        self.feature_root = feature_root
        self.label_path = label_path
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.max_view_num = max_view_num

        # Check feature_root exists
        if not os.path.exists(feature_root):
            raise ValueError(f"feature_root does not exist: {feature_root}")

        # Parse labels
        self.labels = {}
        with open(label_path, 'r') as f:
            for line in f.readlines():
                file_name, label = line.strip().split(',')
                video_name = file_name.split('.')[0]
                self.labels[video_name] = int(label)

        # Build video list
        self.video_list = []
        self.feature_paths = {}
        for file_name in os.listdir(self.feature_root):
            if file_name.endswith('.pth'):
                video_name = file_name.split('.')[0]
                self.video_list.append(video_name)
                self.feature_paths[video_name] = os.path.join(
                    self.feature_root, file_name
                )

        check_feature_coverage(self.labels, self.video_list, feature_root)

        # Validate all videos have labels
        for video_name in self.video_list:
            if video_name not in self.labels:
                raise ValueError(f"No label found for video: {video_name}")

        print(f"Loaded {len(self.video_list)} videos from {feature_root}")

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, index):
        """Get features with random view selection and zero padding.
        
        For single-view videos:
        - Select the available view (randomly choose position among 5)
        - Fill remaining 4 positions with zeros
        
        Returns:
            features: Tensor of shape [max_view_num, N_segs, feature_dim]
            label: int
            video_name: str
        """
        video_name = self.video_list[index]
        feature_path = self.feature_paths[video_name]

        # Load original feature [N_segs, D]
        if not os.path.exists(feature_path):
            raise FileNotFoundError(f"Feature file not found: {feature_path}")
        
        original_view = torch.load(feature_path)
        assert original_view.shape[1] == self.feature_dim, \
            f"Feature dim mismatch: {original_view.shape[1]} vs {self.feature_dim}"

        # For single-view external validation:
        # Randomly select position for the available view
        view_position = random.randint(0, self.max_view_num - 1)
        
        # Create list of views with zeros
        views = []
        for i in range(self.max_view_num):
            if i == view_position:
                views.append(original_view)
            else:
                # Zero tensor with same shape
                views.append(torch.zeros_like(original_view))
        
        # Stack all views [max_view_num, N_segs, D]
        features = torch.stack(views, dim=0)
        
        label = self.labels[video_name]

        return features, label, video_name


if __name__ == '__main__':
    #### Video model
    SPLIT = 'train'
    DATA_ROOT = os.environ.get('BUVNET_DATA_ROOT', 'data/buv_net')
    VIEW_NUM = 2  # Video model; For image model, it should also be 2

    if VIEW_NUM == 2 and SPLIT == 'test':
        label = os.path.join(DATA_ROOT, 'labels/holdout.txt')
        feature_path = 'projects/buv_net/data/feats/ours_pre_feats/external_val'
    else:
        label = os.path.join(DATA_ROOT, f'labels/{SPLIT}.txt')
        feature_path = f'projects/buv_net/data/feats/ours_pre_feats/{SPLIT}'

    train_dataset = MultiViewFeatureDataset(feature_path, label, view_num=VIEW_NUM, split=SPLIT)
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=2)

    for i, (features, label, _) in enumerate(train_loader):
        print(features.shape, label.shape)
        break
    