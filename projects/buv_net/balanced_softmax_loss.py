import torch
import torch.nn as nn
import torch.nn.functional as F
import json

# Adapted from the official Balanced Meta-Softmax repository:
# https://github.com/jiawei-ren/BalancedMetaSoftmax

class BalancedSoftmaxLoss(nn.Module):
    def __init__(self, sample_per_clss: list, reduction='mean', loss_weight=1.0):
        """
        Args:
            sample_per_clss (list): List of samples per class, e.g., [100, 200, ...]
            reduction (str): Loss reduction method ('mean' or 'sum'). Default: 'mean'.
            loss_weight (float): Loss weight coefficient. Default: 1.0.
        """
        super(BalancedSoftmaxLoss, self).__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.sample_per_class = torch.tensor(sample_per_clss).float()

    def forward(self, logits, labels):
        """
        Args:
            logits (Tensor): Model output logits with shape (batch_size, num_classes).
            labels (Tensor): Ground truth labels with shape (batch_size,).

        Returns:
            Tensor: Computed balanced loss.
        """
        # Expand log of samples per class to match logits shape
        spc = self.sample_per_class.type_as(logits)
        spc_expanded = spc.unsqueeze(0).expand(logits.shape[0], -1)
        adjusted_logits = logits + spc_expanded.log()

        # Compute cross-entropy loss
        loss = F.cross_entropy(
            input=adjusted_logits,
            target=labels,
            reduction=self.reduction
        )

        return loss * self.loss_weight  # Apply weight coefficient