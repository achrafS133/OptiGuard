"""
Loss Functions for Medical Image Classification
================================================

Includes Focal Loss for handling class imbalance and
multi-task loss aggregation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    Focal Loss down-weights easy examples and focuses training on hard examples.
    This is crucial for medical imaging where severe cases are rare.
    
    Reference:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
        
    Args:
        alpha: Weighting factor for each class (optional)
        gamma: Focusing parameter (typically 2.0)
        reduction: 'mean', 'sum', or 'none'
        
    Example:
        >>> criterion = FocalLoss(gamma=2.0)
        >>> logits = torch.randn(32, 5)  # 5-class DR
        >>> targets = torch.randint(0, 5, (32,))
        >>> loss = criterion(logits, targets)
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Logits of shape (N, C)
            targets: Ground truth labels of shape (N,)
            
        Returns:
            Focal loss value
        """
        # Compute cross-entropy (with optional label smoothing)
        ce_loss = F.cross_entropy(
            inputs, 
            targets, 
            reduction='none',
            label_smoothing=self.label_smoothing
        )
        
        # Get probabilities for the correct class
        p_t = torch.exp(-ce_loss)
        
        # Apply focal modulation
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        # Reduce
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy with label smoothing for regularization.
    
    Helps prevent overconfident predictions which is important
    for clinical decision support.
    """
    
    def __init__(self, smoothing: float = 0.1, reduction: str = "mean"):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        n_classes = inputs.size(-1)
        
        # Create smoothed labels
        with torch.no_grad():
            smooth_labels = torch.full_like(inputs, self.smoothing / (n_classes - 1))
            smooth_labels.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)
        
        # Compute log probabilities
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Compute loss
        loss = -(smooth_labels * log_probs).sum(dim=-1)
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for handling severe class imbalance.
    
    Applies different focusing factors to positive and negative samples,
    which can be useful when false negatives are more costly than false positives
    (e.g., missing a severe DR case is worse than a false alarm).
    
    Reference:
        Ben-Baruch et al., "Asymmetric Loss For Multi-Label Classification", ICCV 2021
    """
    
    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        # Convert to binary format if needed
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(-1)).float()
        
        # Compute probabilities
        probs = torch.sigmoid(inputs)
        
        # Positive and negative terms
        pos_term = targets_one_hot * torch.log(probs.clamp(min=1e-8))
        neg_term = (1 - targets_one_hot) * torch.log((1 - probs).clamp(min=1e-8))
        
        # Apply asymmetric clipping to negatives
        probs_clipped = (probs + self.clip).clamp(max=1)
        neg_term_clipped = (1 - targets_one_hot) * torch.log(
            (1 - probs_clipped).clamp(min=1e-8)
        )
        
        # Apply focusing
        pos_weight = (1 - probs) ** self.gamma_pos
        neg_weight = probs ** self.gamma_neg
        
        loss = -(pos_weight * pos_term + neg_weight * neg_term_clipped)
        
        return loss.sum(dim=-1).mean()


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss aggregation for joint training.
    
    Combines losses from DR, Glaucoma, and Cataract classification
    with learnable or fixed task weights.
    
    Example:
        >>> criterion = MultiTaskLoss(
        ...     task_weights={'dr': 0.5, 'glaucoma': 0.3, 'cataract': 0.2}
        ... )
        >>> outputs = model(images)
        >>> loss, task_losses = criterion(outputs, labels)
    """
    
    def __init__(
        self,
        task_weights: Optional[Dict[str, float]] = None,
        task_loss_types: Optional[Dict[str, str]] = None,
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        learn_weights: bool = False,
        focal_gamma: float = 2.0,
        active_tasks: Optional[List[str]] = None,
    ):
        """
        Args:
            task_weights: Fixed weights for each task
            task_loss_types: Loss type per task ('focal', 'ce', 'bce')
            class_weights: Per-class weights for each task
            learn_weights: If True, learn task weights using uncertainty
            focal_gamma: Gamma parameter for focal loss
        """
        super().__init__()
        
        self.task_weights = task_weights or {
            "dr": 0.5,
            "glaucoma": 0.3,
            "cataract": 0.2,
        }
        
        self.task_loss_types = task_loss_types or {
            "dr": "focal",
            "glaucoma": "bce",
            "cataract": "ce",
        }
        
        self.class_weights = class_weights or {}
        self.focal_gamma = focal_gamma
        self.active_tasks = active_tasks or list(self.task_weights.keys())
        self.active_tasks = [t for t in self.active_tasks if t in self.task_weights]
        weight_total = sum(self.task_weights[t] for t in self.active_tasks)
        if weight_total <= 0 and self.active_tasks:
            even = 1.0 / len(self.active_tasks)
            self.normalized_weights = {t: even for t in self.active_tasks}
        else:
            self.normalized_weights = {
                t: self.task_weights[t] / weight_total for t in self.active_tasks
            } if self.active_tasks else {}

        # Initialize loss functions
        self.loss_fns = nn.ModuleDict()

        for task, loss_type in self.task_loss_types.items():
            if loss_type == "focal":
                self.loss_fns[task] = FocalLoss(
                    alpha=self.class_weights.get(task),
                    gamma=focal_gamma,
                )
            elif loss_type == "bce":
                self.loss_fns[task] = nn.BCEWithLogitsLoss()
            else:  # ce
                self.loss_fns[task] = nn.CrossEntropyLoss(
                    weight=self.class_weights.get(task)
                )
        
        # Learnable weights (uncertainty-based)
        if learn_weights:
            self.log_vars = nn.ParameterDict({
                task: nn.Parameter(torch.zeros(1))
                for task in self.task_weights.keys()
            })
        else:
            self.log_vars = None
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> tuple:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs dict with task logits
            targets: Ground truth labels dict
            
        Returns:
            total_loss: Weighted sum of task losses
            task_losses: Dict with individual task losses
        """
        task_losses = {}
        total_loss = torch.tensor(0.0, device=next(iter(outputs.values())).device)
        active_count = 0

        for task in self.active_tasks:
            if task not in outputs or task not in targets:
                continue
            
            logits = outputs[task]
            labels = targets[task]
            
            # Handle BCE for glaucoma (binary)
            if self.task_loss_types[task] == "bce":
                logits = logits[:, 1] if logits.dim() > 1 and logits.size(-1) == 2 else logits.squeeze()
                labels = labels.float()
            
            # Compute task loss
            loss = self.loss_fns[task](logits, labels)
            task_losses[task] = loss
            
            # Weight the loss
            if self.log_vars is not None:
                # Uncertainty-based weighting: precision = exp(-log_var)
                precision = torch.exp(-self.log_vars[task])
                weighted_loss = precision * loss + self.log_vars[task]
            else:
                weight = self.normalized_weights.get(task, 0.0)
                weighted_loss = weight * loss

            total_loss = total_loss + weighted_loss
            active_count += 1

        if active_count == 0:
            raise ValueError("No active tasks contributed to the loss for this batch.")

        return total_loss, task_losses


class OrdinalRegressionLoss(nn.Module):
    """
    Ordinal Regression Loss for DR grading.
    
    DR severity is ordinal (0 < 1 < 2 < 3 < 4), so this loss
    enforces consistency in the prediction ordering.
    
    Reference:
        Niu et al., "Ordinal Regression with Multiple Output CNN...", CVPR 2016
    """
    
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
    
    def forward(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor
    ) -> torch.Tensor:
        # Create ordinal targets: for class k, targets are [1]*k + [0]*(K-k-1)
        batch_size = targets.size(0)
        
        # Create cumulative targets
        ordinal_targets = torch.zeros(batch_size, self.num_classes - 1, device=targets.device)
        for i in range(self.num_classes - 1):
            ordinal_targets[:, i] = (targets > i).float()
        
        # Use BCE loss for each threshold
        loss = F.binary_cross_entropy_with_logits(inputs, ordinal_targets)
        
        return loss
