# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
import os
import yaml
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torch import nn, optim
from torch.nn import functional as F
from torchmetrics import Accuracy, Precision, Recall, F1Score, Specificity, AUROC
from tqdm import tqdm, trange
import argparse
import time
import tabulate
import json
import logging
import pickle

# Models defined
from dataloader import MultiViewFeatureDataset, MultiViewFeatureDatasetV3, MultiViewFeatureDatasetV4, MultiViewFeatureDatasetV4SingleView, MultiViewFeatureDatasetV4RandomViews
from models import *  # If in the same package
from balanced_softmax_loss import BalancedSoftmaxLoss
from config_utils import load_config
from post_views_fusion import post_fusion

torch.manual_seed(3487)


def compute_metric_with_ci(predictions, labels, metric_func, n_bootstrap=1000, ci=0.95):
    """Compute metric with 95% confidence interval using bootstrap.
    
    Args:
        predictions: Predicted labels or probabilities (numpy array or torch.Tensor)
        labels: True labels (numpy array or torch.Tensor)
        metric_func: Function to compute metric (should take predictions, labels as torch.Tensor)
        n_bootstrap: Number of bootstrap samples
        ci: Confidence interval (default 0.95 for 95% CI)
    
    Returns:
        metric_value: Mean metric value
        ci_lower: Lower bound of CI
        ci_upper: Upper bound of CI
    """
    # Convert to numpy if tensors
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    n_samples = len(labels)
    if 'AUROC' in type(metric_func).__name__ and len(np.unique(labels)) < 2:
        logging.warning('AUROC is undefined: only one class is present')
        return float('nan'), float('nan'), float('nan')
    
    bootstrap_scores = []
    rng = np.random.RandomState(42)  # For reproducibility
    
    for _ in range(n_bootstrap):
        # Bootstrap sample with replacement
        indices = rng.randint(0, n_samples, n_samples)
        pred_sample = predictions[indices]
        label_sample = labels[indices]
        
        # Skip if only one class present in sample
        if len(np.unique(label_sample)) < 2:
            continue
            
        try:
            # Convert to tensors for torchmetrics
            pred_tensor = torch.from_numpy(pred_sample)
            label_tensor = torch.from_numpy(label_sample)
            score = metric_func(pred_tensor, label_tensor)
            bootstrap_scores.append(score.item())
        except ValueError:
            continue
    
    # Convert to tensors for final metric calculation
    predictions_tensor = torch.from_numpy(predictions)
    labels_tensor = torch.from_numpy(labels)
    
    logging.info(f'{type(metric_func).__name__}: {len(bootstrap_scores)} of {n_bootstrap} bootstrap samples are valid')
    if len(bootstrap_scores) < 10:
        logging.warning('95% CI not available: too few valid bootstrap samples')
        metric_value = metric_func(predictions_tensor, labels_tensor).item()
        return metric_value, float('nan'), float('nan')
    
    metric_value = metric_func(predictions_tensor, labels_tensor).item()
    alpha = (1 - ci) / 2
    ci_lower = np.percentile(bootstrap_scores, alpha * 100)
    ci_upper = np.percentile(bootstrap_scores, (1 - alpha) * 100)
    
    return metric_value, ci_lower, ci_upper


class WarmupScheduler:
    def __init__(self, optimizer, warmup_steps, warmup_start_lr, warmup_end_lr):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr
        self.warmup_end_lr = warmup_end_lr
        self.current_step = 0

    def step(self):
        if self.current_step < self.warmup_steps:
            lr = self.warmup_start_lr + (self.warmup_end_lr - self.warmup_start_lr) * self.current_step / self.warmup_steps
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        self.current_step += 1

def train(args: argparse.Namespace):
    configs = {}

    configs.update(load_config(f'projects/buv_net/configs/data/{args.view_type}.yaml'))

    configs.update(load_config(f'projects/buv_net/configs/{args.model}.yaml'))
    configs['model']['num_classes'] = configs['data']['num_classes']

    # Initialize model, loss function, and optimizer
    # Use build_from_cfg to create model
    model = build_from_cfg(configs['model'], model_registry).cuda()
    
    if args.loss_type == 'balanced_softmax':
        with open(args.freq_json, 'r') as f:
            freq_list = json.load(f)
        criterion = BalancedSoftmaxLoss(freq_list)
    elif args.loss_type == 'cross_entropy':
        criterion = nn.CrossEntropyLoss()  # Original, as comparison

    if args.optim == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    elif args.optim == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    elif args.optim == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    # Initialize dataset and data loader
    if args.view_type == 'multi_view':
        train_dataset = MultiViewFeatureDatasetV3(configs['data']['train_data_path'],
                                            configs['data']['train_label_path'], 
                                            view_num=configs['data']['view_num'], 
                                            feature_dim=configs['model']['in_dim'], 
                                            num_classes=configs['data']['num_classes'],
                                            split='train')
        val_dataset = MultiViewFeatureDatasetV3(configs['data']['val_data_path'],
                                            configs['data']['val_label_path'], 
                                            view_num=configs['data']['view_num'], 
                                            feature_dim=configs['model']['in_dim'], 
                                            num_classes=configs['data']['num_classes'],
                                            split='val')
    else:
        train_dataset = MultiViewFeatureDataset(configs['data']['train_data_path'],
                                                configs['data']['train_label_path'], 
                                                view_num=configs['data']['view_num'], 
                                                feature_dim=configs['model']['in_dim'], 
                                                num_classes=configs['data']['num_classes'],
                                                split='train')
        val_dataset = MultiViewFeatureDataset(configs['data']['val_data_path'],
                                            configs['data']['val_label_path'], 
                                            view_num=configs['data']['view_num'], 
                                            feature_dim=configs['model']['in_dim'], 
                                            num_classes=configs['data']['num_classes'],
                                            split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    total_steps = args.num_epochs * len(train_loader)  # Calculate total steps

    # Calculate warmup_steps based on warmup_ratio
    if args.warmup_ratio > 0:
        warmup_steps = int(total_steps * args.warmup_ratio)
    else:
        warmup_steps = args.warmup_steps

    # Initialize warmup scheduler
    warmup_scheduler = WarmupScheduler(
        optimizer,
        warmup_steps=warmup_steps,
        warmup_start_lr=args.warmup_start_lr,
        warmup_end_lr=args.warmup_end_lr
    )

    # Initialize cosine annealing scheduler (unchanged)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=args.cosine_eta_min
    )
    
    # Initialize evaluation metrics
    if configs['data']['num_classes'] == 2:  # Binary classification logic
        accuracy = Accuracy(task='binary')
        precision = Precision(task='binary')
        specificity = Specificity(task='binary')
        recall = Recall(task='binary')
        f1_score = F1Score(task='binary')
        auroc = AUROC(task='binary')
    else:  # Multiclass logic
        accuracy = Accuracy(task='multiclass', num_classes=configs['data']['num_classes'])
        precision = Precision(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        specificity = Specificity(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        recall = Recall(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        f1_score = F1Score(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        auroc = AUROC(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')

    # Training work directory for this run
    timestamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    work_dir = f'projects/buv_net/saves/{args.model}_{args.view_type}/{timestamp}'
    os.makedirs(work_dir, exist_ok=True)
    # Save configurations and hyperparameters
    with open(os.path.join(work_dir, 'configs.yaml'), 'w') as f:
        yaml.dump(configs, f)

    # Initialize logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=os.path.join(work_dir, 'training.log'),  # Log file save path
        filemode='w'
    )

    # Also output to console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    # Log configurations and hyperparameters
    logging.info(f"Training configurations: {configs}")
    logging.info(f"Arguments: {args}")
    logging.info(f"Working directory: {work_dir}")
    logging.info(f"Training started...")
    logging.info(f"*******************************************************")

    # Training and validation loop
    best_metric = float('-inf')
    best_epoch = 0
    for epoch in range(args.num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels, _ in train_loader:
            optimizer.zero_grad()
            inputs = inputs.cuda()
            labels = labels.cuda()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            # Update warmup scheduler
            if warmup_scheduler.current_step < warmup_steps:
                warmup_scheduler.step()
            else:
                cosine_scheduler.step()

        train_loss /= len(train_loader)

        current_lr = optimizer.param_groups[0]['lr']
        logging.info(f'Epoch {epoch+1}/{args.num_epochs}, Train Loss: {train_loss:.4f}, Current Learning Rate: {current_lr:.2e}')

        # Validate every validation_interval epochs
        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_labels = []
            all_probs = []

            with torch.no_grad():
                for inputs, labels, _ in val_loader:
                    inputs = inputs.cuda()
                    labels = labels.cuda()
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    probs = torch.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())

            val_loss /= len(val_loader)

            # Compute evaluation metrics
            all_preds = torch.from_numpy(np.array(all_preds))
            all_labels = torch.from_numpy(np.array(all_labels))
            all_probs = torch.from_numpy(np.array(all_probs))
            acc = accuracy(all_preds, all_labels)
            sen = recall(all_preds, all_labels)
            spe = specificity(all_preds, all_labels)
            pre = precision(all_preds, all_labels)
            f1 = f1_score(all_preds, all_labels)
            auroc_score = auroc(all_probs[:, 1], all_labels)

            metrics = {
                'acc': acc,
                'sen': sen,
                'spe': spe,
                'pre': pre,
                'f1': f1,
                'auroc': auroc_score
            }
            metric = metrics[args.val_metric]

            if configs['data']['num_classes'] == 2:
                auroc_score = auroc(all_probs[:, 1], all_labels)
            else:
                auroc_score = auroc(all_probs, all_labels)
            

            table_str = tabulate.tabulate([[f'Epoch {epoch+1}/{args.num_epochs}', acc, sen, spe, f1, pre, val_loss, auroc_score]],
                                          headers=['Metrics', 'Acc', 'Sen', 'Spe', 'F1', 'Precision', 'Validation loss', 'AUROC'], tablefmt='grid')
            # Convert table to string and log
            logging.info(f'Validation Results:\n{table_str}')

            if metric > best_metric:
                logging.info(f'New Best {args.val_metric}: {f1:.4f} (Previous: {best_metric:.4f} at epoch {best_epoch})')
                best_metric = metric
                best_epoch = epoch + 1
                torch.save(model.state_dict(), os.path.join(work_dir, f'{args.model}_{args.view_type}_best.pth'))
                # Add log when saving best model
                logging.info(f'Saving best model at epoch {epoch+1} ({args.val_metric}: {best_metric:.4f})')
        else:
            current_lr = optimizer.param_groups[0]['lr']
            logging.info(f'Epoch {epoch+1}/{args.num_epochs}, Train Loss: {train_loss:.4f}, Current Learning Rate: {current_lr:.2e}')

    logging.info(f"Training finished. Best {args.val_metric}: {best_metric:.4f} at epoch {best_epoch}")

def test(args: argparse.Namespace):
    # 1. Initialize logging
    train_work_dir_name = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint_path)))
    test_work_dir = f'projects/buv_net/saves/{args.model}_{args.view_type}_test/{train_work_dir_name}'
    os.makedirs(test_work_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        filename=os.path.join(test_work_dir, 'test.log'),
        filemode='w'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
    logging.info(f"Testing started. Working directory: {test_work_dir}")

    # 2. Load configuration file
    configs = {}
    configs.update(load_config(f'projects/buv_net/configs/data/{args.view_type}.yaml'))
    configs.update(load_config(f'projects/buv_net/configs/{args.model}.yaml'))
    configs['model']['num_classes'] = configs['data']['num_classes']

    # 3. Initialize model from config and load weights
    model = build_from_cfg(configs['model'], model_registry).cuda()

    # Load pretrained model weights
    model.load_state_dict(torch.load(args.checkpoint_path))
    model.eval()
    logging.info(f"Loaded model from {args.checkpoint_path}")

    # 4. Initialize dataset and data loader
    if args.view_type == 'multi_view':
        test_dataset = MultiViewFeatureDatasetV3(
            configs['data']['test_data_path'],
            configs['data']['test_label_path'],
            view_num=configs['data']['view_num'],
            feature_dim=configs['model']['in_dim'],
            num_classes=configs['data']['num_classes'],
            split='test'
        )
        external_val_dataset = None
        if configs['data'].get('external_val_data_path'):
            external_val_dataset = MultiViewFeatureDatasetV3(
                configs['data']['external_val_data_path'],
                configs['data']['external_val_label_path'],
                view_num=configs['data']['external_val_view_num'],
                feature_dim=configs['model']['in_dim'],
                num_classes=configs['data']['num_classes'],
                split='external_val'
            )
    elif args.view_type == 'external_val_augmented':
        # Use augmented dataset for external validation with single-view videos
        test_dataset = None  # No test set for this mode
        external_val_dataset = MultiViewFeatureDatasetV4(
            configs['data']['external_val_data_path'],
            configs['data']['external_val_label_path'],
            feature_dim=configs['model']['in_dim'],
            num_classes=configs['data']['num_classes']
        )
    elif args.view_type == 'external_val_single_view':
        # Use single-view dataset without augmentation (duplicate original view 5 times)
        test_dataset = None  # No test set for this mode
        external_val_dataset = MultiViewFeatureDatasetV4SingleView(
            configs['data']['external_val_data_path'],
            configs['data']['external_val_label_path'],
            feature_dim=configs['model']['in_dim'],
            num_classes=configs['data']['num_classes']
        )
    elif args.view_type == 'external_val_random_views':
        # Use random view selection with zero padding (simulates multi-view scenario)
        test_dataset = None  # No test set for this mode
        external_val_dataset = MultiViewFeatureDatasetV4RandomViews(
            configs['data']['external_val_data_path'],
            configs['data']['external_val_label_path'],
            feature_dim=configs['model']['in_dim'],
            num_classes=configs['data']['num_classes'],
            max_view_num=configs['data'].get('max_view_num', 5)
        )
    else:
        test_dataset = MultiViewFeatureDataset(
            configs['data']['test_data_path'],
            configs['data']['test_label_path'],
            view_num=configs['data']['view_num'],
            feature_dim=configs['model']['in_dim'],
            num_classes=configs['data']['num_classes'],
            split='test'
        )
        external_val_dataset = None
        if configs['data'].get('external_val_data_path'):
            external_val_dataset = MultiViewFeatureDataset(
                configs['data']['external_val_data_path'],
                configs['data']['external_val_label_path'],
                view_num=configs['data']['external_val_view_num'],
                feature_dim=configs['model']['in_dim'],
                num_classes=configs['data']['num_classes'],
                split='test'
            )
    
    # 5. Initialize evaluation metrics
    if configs['data']['num_classes'] == 2:  # Binary classification logic
        accuracy = Accuracy(task='binary')
        precision = Precision(task='binary')
        specificity = Specificity(task='binary')
        recall = Recall(task='binary')
        f1_score = F1Score(task='binary')
        auroc = AUROC(task='binary')
    else:  # Multiclass logic
        accuracy = Accuracy(task='multiclass', num_classes=configs['data']['num_classes'])
        precision = Precision(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        specificity = Specificity(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        recall = Recall(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        f1_score = F1Score(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')
        auroc = AUROC(task='multiclass', num_classes=configs['data']['num_classes'], average='macro')

    external_split = {
        'external_val_augmented': 'Ext. Val. (Augmented)',
        'external_val_single_view': 'Ext. Val. (Single View)',
        'external_val_random_views': 'Ext. Val. (Random Views)',
    }.get(args.view_type, 'Ext. Val.')
    loaders_and_splits = [
        (DataLoader(dataset, batch_size=args.batch_size), split)
        for dataset, split in [(test_dataset, 'Test'), (external_val_dataset, external_split)]
        if dataset is not None
    ]

    for loader, split in loaders_and_splits:
        # 6. Test loop
        all_preds = []
        all_labels = []
        all_probs = []  # New: Store probability values
        video_list = []

        with torch.no_grad():
            for inputs, labels, video_names in loader:
                inputs = inputs.cuda()
                labels = labels.cuda()
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                probs = F.softmax(outputs, dim=1)  # Convert to probability

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())  # Store probability
                video_list.extend(video_names)

        # 7. Compute evaluation metrics
        all_preds = torch.from_numpy(np.array(all_preds))
        all_labels = torch.from_numpy(np.array(all_labels))
        all_probs = torch.from_numpy(np.array(all_probs))


        # Log prediction scores
        if args.dump:
            scores = {}
            for i in range(len(video_list)):
                scores[video_list[i]] = {
                    'pred_score': all_probs[i][1],
                    'pred_label': all_preds[i],
                    'true_label': all_labels[i],
                }
            with open(os.path.join(test_work_dir, f'{split}_preds.pkl'), 'wb') as f:
                pickle.dump(scores, f)
                logging.info(f'Dumped {split} preds to {test_work_dir}')

        # Calculate metrics with 95% CI
        acc_val, acc_lower, acc_upper = compute_metric_with_ci(all_preds.numpy(), all_labels.numpy(), accuracy)
        sen_val, sen_lower, sen_upper = compute_metric_with_ci(all_preds.numpy(), all_labels.numpy(), recall)
        spe_val, spe_lower, spe_upper = compute_metric_with_ci(all_preds.numpy(), all_labels.numpy(), specificity)
        pre_val, pre_lower, pre_upper = compute_metric_with_ci(all_preds.numpy(), all_labels.numpy(), precision)
        f1_val, f1_lower, f1_upper = compute_metric_with_ci(all_preds.numpy(), all_labels.numpy(), f1_score)
        
        if configs['data']['num_classes'] == 2:
            auroc_val, auroc_lower, auroc_upper = compute_metric_with_ci(all_probs[:, 1].numpy(), all_labels.numpy(), auroc)
        else:
            auroc_val, auroc_lower, auroc_upper = compute_metric_with_ci(all_probs.numpy(), all_labels.numpy(), auroc)
        
        # Format metrics as "value(lower-upper)" format
        acc_str = f"{acc_val:.4f}({acc_lower:.4f}-{acc_upper:.4f})"
        sen_str = f"{sen_val:.4f}({sen_lower:.4f}-{sen_upper:.4f})"
        spe_str = f"{spe_val:.4f}({spe_lower:.4f}-{spe_upper:.4f})"
        pre_str = f"{pre_val:.4f}({pre_lower:.4f}-{pre_upper:.4f})"
        f1_str = f"{f1_val:.4f}({f1_lower:.4f}-{f1_upper:.4f})"
        auroc_str = f"{auroc_val:.4f}({auroc_lower:.4f}-{auroc_upper:.4f})"

        # 8. Format and log results
        table_str = tabulate.tabulate(
            [[f'{split} results', acc_str, sen_str, spe_str, f1_str, pre_str, auroc_str]],
            headers=['Eval metrics', 'Accuracy', 'Sensitivity', 'Specificity', 'F1-Score', 'Precision', 'AUROC'],
            tablefmt='grid'
        )
        logging.info(f'Final {split} Results:\n{table_str}')
        
        # Also record numeric metrics for further analysis
        metrics_dict = {
            'accuracy': {'value': acc_val, 'ci_lower': acc_lower, 'ci_upper': acc_upper},
            'sensitivity': {'value': sen_val, 'ci_lower': sen_lower, 'ci_upper': sen_upper},
            'specificity': {'value': spe_val, 'ci_lower': spe_lower, 'ci_upper': spe_upper},
            'precision': {'value': pre_val, 'ci_lower': pre_lower, 'ci_upper': pre_upper},
            'f1_score': {'value': f1_val, 'ci_lower': f1_lower, 'ci_upper': f1_upper},
            'auroc': {'value': auroc_val, 'ci_lower': auroc_lower, 'ci_upper': auroc_upper}
        }

        # 9. Save test configurations and parameters
        with open(os.path.join(test_work_dir, f'{split}_config.yaml'), 'w') as f:
            yaml.dump({
                'args': vars(args),
                'configs': configs,
                'metrics_with_ci': metrics_dict
            }, f)
        logging.info(f"{split} configuration saved to {test_work_dir}/{split}_config.yaml")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', help='train, test (for learnable fusion model) and post_fusion')
    parser.add_argument('--model', type=str, default='cva_fusion', help='model name')
    parser.add_argument('--view_type', type=str, default='full_view', help='full_view or partial_view')
    parser.add_argument('--optim', type=str, default='adam', help='optimizer')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--val_interval', type=int, default=10, help='validation interval')
    parser.add_argument('--warmup_ratio', type=float, default=0, help='warmup ratio')
    parser.add_argument('--warmup_steps', type=int, default=0, help='number of warmup steps')
    parser.add_argument('--warmup_start_lr', type=float, default=1e-6, help='warmup start learning rate')
    parser.add_argument('--warmup_end_lr', type=float, default=0.001, help='warmup end learning rate')
    parser.add_argument('--cosine_eta_min', type=float, default=1e-6, help='cosine annealing minimum learning rate')
    parser.add_argument('--loss_type', type=str, default='cross_entropy', help='loss type')
    parser.add_argument('--freq_json', type=str, default='configs/recognition/buv_net/data/freq.json', help='frequency json path for balanced softmax loss')
    parser.add_argument('--checkpoint_path', type=str, default='', 
                    help='Path to the trained model checkpoint (e.g., best.pth)')
    parser.add_argument('--score_path', type=str, default='', help="Path to the model's prediction score files (.pkl) used for post-fusion")
    parser.add_argument('--iv', type=str, default='video', help='Indicator of the model type of input classification score files: video or image')
    parser.add_argument('--val_metric', type=str, default='acc', help='Validation metric')
    parser.add_argument('--dump', action='store_true', help='Dump the results to a file')
    args = parser.parse_args()
    
    if args.mode == 'train':
        train(args)
    elif args.mode == 'test':
        test(args)  
    elif args.mode == 'post_fusion':
        post_fusion(args)
    else:
        raise ValueError 