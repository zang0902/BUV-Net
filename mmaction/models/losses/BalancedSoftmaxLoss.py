# Copyright (c) OpenMMLab. All rights reserved.
# BUV Net Experimental Code - Balanced Softmax Loss
# Adapted from the official Balanced Meta-Softmax repository:
# https://github.com/jiawei-ren/BalancedMetaSoftmax
import torch
import torch.nn.functional as F
from torch.nn.modules.loss import _Loss
import json

from mmaction.registry import MODELS
from .base import BaseWeightedLoss

@MODELS.register_module()
class BalancedSoftmaxLoss(BaseWeightedLoss):
    """Balanced Softmax Loss.

    This loss computes the Balanced Softmax Loss between `logits` and the ground truth `labels`.
    It takes into account the number of samples per class to balance the loss.

    Args:
        freq_path (str): The path to the frequency JSON file.
        reduction (str): Specifies the reduction to apply to the output:
            'none' | 'mean' | 'sum'. 'none': no reduction will be applied,
            'mean': the sum of the output will be divided by the number of
            elements in the output, 'sum': the output will be summed. Default: 'mean'.
        loss_weight (float): Factor scalar multiplied on the loss. Default: 1.0.
    """

    def __init__(self, freq_path, reduction='mean', loss_weight=1.0):
        super().__init__(loss_weight=loss_weight)
        with open(freq_path, 'r') as fd:
            freq = json.load(fd)
        self.sample_per_class = torch.tensor(freq)
        self.reduction = reduction

    def _forward(self, logits, labels, **kwargs):
        """Forward function.

        Args:
            logits (torch.Tensor): The class logits.
            labels (torch.Tensor): The ground truth labels.
            kwargs: Any keyword argument to be used to calculate
                balanced softmax loss.

        Returns:
            torch.Tensor: The returned balanced softmax loss.
        """
        spc = self.sample_per_class.type_as(logits)
        spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
        logits = logits + spc.log()
        loss = F.cross_entropy(input=logits, target=labels, reduction=self.reduction)
        return loss

def create_loss(freq_path):
    print('Loading Balanced Softmax Loss.')
    return BalancedSoftmaxLoss(freq_path)
