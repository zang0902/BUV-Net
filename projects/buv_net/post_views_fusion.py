# Copyright (c) 2026 The BUV-Net Authors.
# Licensed under the GNU General Public License v3.0. See LICENSE and NOTICE.
import torch
import pickle as pkl
import os
from torchmetrics import Accuracy, Precision, Recall, F1Score, Specificity, AUROC
from config_utils import load_config
from tabulate import tabulate


LABEL_KEYS = {'test.pkl': 'test_label_path', 'external_val.pkl': 'external_val_label_path'}


def load_scores(score_dir, file_name, label_path):
    """Load per-video predictions and check them against the label file."""
    with open(os.path.join(score_dir, file_name), 'rb') as f:
        scores = pkl.load(f)
    with open(label_path) as f:
        records = [line.strip().split(',') for line in f if line.strip()]
    if len(scores) != len(records):
        raise ValueError(f'{file_name} has {len(scores)} predictions, but {label_path} lists {len(records)} videos')
    for i, (score, (video, label)) in enumerate(zip(scores, records)):
        pred_score = torch.as_tensor(score['pred_score'])
        if pred_score.shape != (2,) or not torch.isfinite(pred_score).all():
            raise ValueError(f'{file_name}, record {i}: expected two finite class scores')
        if os.path.basename(score['filename']) != os.path.basename(video) or int(score['gt_label']) != int(label):
            raise ValueError(f'{file_name}, record {i}: does not match {video} in {label_path}')
    return scores


def post_fusion_video(args):
    score_files = [name for name in LABEL_KEYS if os.path.exists(os.path.join(args.score_path, name))]
    if not score_files:
        raise FileNotFoundError(f'No {" or ".join(LABEL_KEYS)} in {args.score_path}')
    configs = {}

    args.view_type = 'multi_view'
    # Load data configuration
    configs.update(load_config(f'projects/buv_net/configs/data/{args.view_type}.yaml'))

    for file_name in score_files:
        label_path = configs['data'][LABEL_KEYS[file_name]]
        score_list = load_scores(args.score_path, file_name, label_path)
        
        video_names = []
        patient_labels = {}
        # Load video names and labels
        with open(label_path) as f:
            lines = [line for line in f if line.strip()]
            for line in lines:
                video_name, label = line.strip().split(',')
                video_names.append(video_name)
                patient_name = video_name[:-6]
                patient_labels[patient_name] = int(label)
            
            patient_scores = {}  # Patient-level prediction scores
            patient_preds = {}  # Patient-level prediction results (labels)
            patient_probs = {}  # Patient-level prediction probabilities
            for video_name, score_detail in zip(video_names, score_list):
                patient_name = video_name[:-6]
                if patient_name not in patient_scores:
                    patient_scores[patient_name] = []
                patient_scores[patient_name].append(score_detail['pred_score'])

        # Process multi-view prediction results according to strategy
        all_labels = []
        all_probs = []
        all_preds = []
        for patient_name in patient_scores:
            if args.model == 'avg_score':  # Use args.model to specify fusion method
                pred_score = torch.mean(torch.stack(patient_scores[patient_name]), dim=0)
            elif args.model == 'softmax_score':
                pred_score = torch.stack(patient_scores[patient_name]).sum(dim=0)
            elif args.model == 'max_score':
                values, _ = torch.max(torch.stack(patient_scores[patient_name]), dim=0)
                pred_score = values  # Only take the tensor with maximum value
            prob = torch.softmax(pred_score, dim=0)
            pred = torch.argmax(prob, dim=0)

            all_labels.append(patient_labels[patient_name])
            all_preds.append(pred)
            all_probs.append(prob)

        # Evaluation
        accuracy = Accuracy(task='binary')
        sensitivity = Recall(task='binary')
        specificity = Specificity(task='binary')
        precision = Precision(task='binary')
        f1score = F1Score(task='binary')
        auroc = AUROC(task='binary')

        acc = accuracy(torch.tensor(all_preds), torch.tensor(all_labels))
        sen = sensitivity(torch.tensor(all_preds), torch.tensor(all_labels))
        spe = specificity(torch.tensor(all_preds), torch.tensor(all_labels))
        pre = precision(torch.tensor(all_preds), torch.tensor(all_labels))
        f1 = f1score(torch.tensor(all_preds), torch.tensor(all_labels))
        auroc_score = auroc(torch.stack(all_probs)[:, 1], torch.tensor(all_labels))

        # Format as percentage (2 decimal places)
        formatted_acc = f"{acc:.2%}"
        formatted_sen = f"{sen:.2%}"
        formatted_spe = f"{spe:.2%}"
        formatted_pre = f"{pre:.2%}"
        formatted_f1 = f"{f1:.2%}"
        formatted_auroc = f"{auroc_score:.2%}"

        # Build table data row
        row = [
            f'{file_name[:-4]}',
            formatted_acc,
            formatted_sen,
            formatted_spe,
            formatted_f1,
            formatted_pre,
            formatted_auroc
        ]

        # Generate table
        table_str = tabulate(
            [row],
            headers=['Metrics', 'Acc', 'Sen', 'Spe', 'F1', 'Precision', 'AUROC'],
            tablefmt='grid'
        )
        print(table_str)

def post_fusion_image(args):
    score_files = os.listdir(args.score_path)
    configs = {}

    args.view_type = 'multi_view'
    # Load data configuration
    configs.update(load_config(f'projects/buv_net/configs/data/{args.view_type}.yaml'))

    for file_name in score_files:
        score_path = os.path.join(args.score_path, file_name)
        # Load model classification predictions
        score_list = pkl.load(open(score_path, 'rb'))


        
        video_names = []
        patient_labels = {}
        # Load video names and labels
        with open(configs['data']['test_label_path']) as f:
            lines = f.readlines()
            for line in lines:
                video_name, label = line.strip().split(',')
                video_names.append(video_name)
                patient_name = video_name[:-6]
                patient_labels[patient_name] = int(label)

            patient_scores = {}  # Patient-level prediction scores
            patient_preds = {}  # Patient-level prediction results (labels)
            patient_probs = {}  # Patient-level prediction probabilities
            for video_name, score_detail in zip(video_names, score_list):
                patient_name = video_name[:-6]
                if patient_name not in patient_scores:
                    patient_scores[patient_name] = []
                patient_scores[patient_name].append(score_detail['pred_score'])

        # Process multi-view prediction results according to strategy
        all_labels = []
        all_probs = []
        all_preds = []
        for patient_name in patient_scores:
            if args.model == 'avg_score':  # Use args.model to specify fusion method
                pred_score = torch.mean(torch.stack(patient_scores[patient_name]), dim=0)
            elif args.model == 'softmax_score':
                pred_score = torch.stack(patient_scores[patient_name]).sum(dim=0)
            elif args.model == 'max_score':
                values, _ = torch.max(torch.stack(patient_scores[patient_name]), dim=0)
                pred_score = values  # Only take the tensor with maximum value
            prob = torch.softmax(pred_score, dim=0)
            pred = torch.argmax(prob, dim=0)

            all_labels.append(patient_labels[patient_name])
            all_preds.append(pred)
            all_probs.append(prob)

        # Evaluation
        accuracy = Accuracy(task='binary')
        sensitivity = Recall(task='binary')
        specificity = Specificity(task='binary')
        precision = Precision(task='binary')
        f1score = F1Score(task='binary')
        auroc = AUROC(task='binary')

        acc = accuracy(torch.tensor(all_preds), torch.tensor(all_labels))
        sen = sensitivity(torch.tensor(all_preds), torch.tensor(all_labels))
        spe = specificity(torch.tensor(all_preds), torch.tensor(all_labels))
        pre = precision(torch.tensor(all_preds), torch.tensor(all_labels))
        f1 = f1score(torch.tensor(all_preds), torch.tensor(all_labels))
        auroc_score = auroc(torch.stack(all_probs)[:, 1], torch.tensor(all_labels))

        # Format as percentage (2 decimal places)
        formatted_acc = f"{acc:.2%}"
        formatted_sen = f"{sen:.2%}"
        formatted_spe = f"{spe:.2%}"
        formatted_pre = f"{pre:.2%}"
        formatted_f1 = f"{f1:.2%}"
        formatted_auroc = f"{auroc_score:.2%}"

        # Build table data row
        row = [
            f'{file_name[:-4]}',
            formatted_acc,
            formatted_sen,
            formatted_spe,
            formatted_f1,
            formatted_pre,
            formatted_auroc
        ]

        # Generate table
        table_str = tabulate(
            [row],
            headers=['Metrics', 'Acc', 'Sen', 'Spe', 'F1', 'Precision', 'AUROC'],
            tablefmt='grid'
        )
        print(table_str)

def post_fusion(args):
    """
    Fusing the prediction scores from the different views.
    """

    if args.model not in ['avg_score', 'softmax_score', 'max_score']:
        raise ValueError('model must be avg_score, softmax_score, max_score')
    
    if args.iv == 'video':
        post_fusion_video(args)
    else:
        raise NotImplementedError

