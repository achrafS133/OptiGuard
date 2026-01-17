"""
Model Architectures for OphthalmoGuard AI
==========================================

Multi-task deep learning models for simultaneous detection of
Diabetic Retinopathy, Glaucoma, and Cataracts from fundus images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, Optional, List, Tuple


class AttentionPooling(nn.Module):
    """
    Attention-based pooling layer for focusing on relevant image regions.
    
    Instead of global average pooling, this learns which spatial regions
    are most important for classification (e.g., macula, optic disc).
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 256):
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Conv2d(in_features, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1),
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Feature map of shape (B, C, H, W)
            
        Returns:
            pooled: Pooled features of shape (B, C)
            attention_weights: Spatial attention map of shape (B, 1, H, W)
        """
        # Compute attention weights
        attention_weights = self.attention(x)
        attention_weights = F.softmax(
            attention_weights.view(x.size(0), -1), dim=-1
        ).view_as(attention_weights)
        
        # Apply attention and pool
        weighted = x * attention_weights
        pooled = weighted.sum(dim=(2, 3))
        
        return pooled, attention_weights


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet backbone with configurable output.
    
    Supports gradual unfreezing for transfer learning.
    """
    
    def __init__(
        self,
        model_name: str = "efficientnet_b4",
        pretrained: bool = True,
        drop_rate: float = 0.3,
    ):
        super().__init__()
        
        # Load pretrained model
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            drop_rate=drop_rate,
        )
        
        self.num_features = self.backbone.num_features
        
        # Track frozen layers for gradual unfreezing
        self._frozen_blocks = set()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from backbone."""
        return self.backbone(x)
    
    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Get intermediate feature maps (before global pooling)."""
        # Use forward_features to get spatial features
        return self.backbone.forward_features(x)
    
    def freeze_blocks(self, num_blocks: int = -1):
        """
        Freeze initial blocks of the backbone.
        
        Args:
            num_blocks: Number of blocks to freeze. -1 freezes all.
        """
        if num_blocks == -1:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self._frozen_blocks = {"all"}
        else:
            # EfficientNet has numbered blocks
            for name, param in self.backbone.named_parameters():
                block_num = self._get_block_num(name)
                if block_num is not None and block_num < num_blocks:
                    param.requires_grad = False
                    self._frozen_blocks.add(block_num)
    
    def unfreeze_blocks(self, num_blocks: int = 1):
        """
        Unfreeze the last N blocks (gradual unfreezing).
        
        Args:
            num_blocks: Number of blocks to unfreeze from the end
        """
        for name, param in self.backbone.named_parameters():
            block_num = self._get_block_num(name)
            if block_num is not None:
                total_blocks = 7  # EfficientNet B4 has 7 blocks
                if block_num >= total_blocks - num_blocks:
                    param.requires_grad = True
                    self._frozen_blocks.discard(block_num)
    
    @staticmethod
    def _get_block_num(param_name: str) -> Optional[int]:
        """Extract block number from parameter name."""
        import re
        match = re.search(r'blocks\.(\d+)', param_name)
        if match:
            return int(match.group(1))
        return None


class ClassificationHead(nn.Module):
    """
    Task-specific classification head with optional auxiliary outputs.
    """
    
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class OphthalmoGuardModel(nn.Module):
    """
    Multi-task model for eye disease classification.
    
    Architecture:
        1. EfficientNet-B4 backbone (pretrained on ImageNet)
        2. Attention pooling layer
        3. Task-specific classification heads:
           - Diabetic Retinopathy: 5-class (0-4 severity)
           - Glaucoma: Binary classification
           - Cataract: 4-class grading
    
    Example:
        >>> model = OphthalmoGuardModel()
        >>> x = torch.randn(4, 3, 448, 448)
        >>> outputs = model(x)
        >>> print(outputs['dr'].shape)  # (4, 5)
        >>> print(outputs['glaucoma'].shape)  # (4, 2)
    """
    
    def __init__(
        self,
        backbone_name: str = "efficientnet_b4",
        pretrained: bool = True,
        num_classes: Dict[str, int] = None,
        dropout: float = 0.3,
        use_attention_pooling: bool = True,
    ):
        super().__init__()
        
        # Default class numbers
        if num_classes is None:
            num_classes = {
                "dr": 5,        # No DR, Mild, Moderate, Severe, Proliferative
                "glaucoma": 2,  # Normal, Glaucoma
                "cataract": 4,  # None, Mild, Moderate, Severe
            }
        
        self.num_classes = num_classes
        self.use_attention_pooling = use_attention_pooling
        
        # Backbone
        self.backbone = EfficientNetBackbone(
            model_name=backbone_name,
            pretrained=pretrained,
            drop_rate=dropout,
        )
        
        feature_dim = self.backbone.num_features
        
        # Attention pooling (optional)
        if use_attention_pooling:
            self.attention_pool = AttentionPooling(feature_dim)
        else:
            self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Task-specific heads
        self.heads = nn.ModuleDict({
            task: ClassificationHead(
                in_features=feature_dim,
                num_classes=n_classes,
                dropout=dropout,
            )
            for task, n_classes in num_classes.items()
        })
        
        # Store attention maps for explainability
        self.last_attention = None
        self.last_features = None
        
    def forward(
        self, 
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input images of shape (B, 3, H, W)
            return_features: If True, also return intermediate features
            
        Returns:
            Dictionary with task logits and optionally features
        """
        # Extract features
        features = self.backbone.get_feature_maps(x)
        self.last_features = features
        
        # Pool features
        if self.use_attention_pooling:
            pooled, attention = self.attention_pool(features)
            self.last_attention = attention
        else:
            pooled = self.global_pool(features).flatten(1)
        
        # Task-specific predictions
        outputs = {
            task: head(pooled)
            for task, head in self.heads.items()
        }
        
        if return_features:
            outputs["features"] = pooled
            if self.use_attention_pooling:
                outputs["attention"] = attention
        
        return outputs
    
    def get_predictions(
        self, 
        x: torch.Tensor
    ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Get class predictions and confidence scores.
        
        Returns:
            Dictionary with (predicted_class, confidence) for each task
        """
        outputs = self.forward(x)
        
        predictions = {}
        for task, logits in outputs.items():
            if task in ["features", "attention"]:
                continue
                
            probs = F.softmax(logits, dim=-1)
            confidence, pred_class = probs.max(dim=-1)
            predictions[task] = (pred_class, confidence)
        
        return predictions
    
    def freeze_backbone(self):
        """Freeze the entire backbone for initial training."""
        self.backbone.freeze_blocks(-1)
    
    def unfreeze_backbone(self, num_blocks: int = 2):
        """Gradually unfreeze backbone blocks."""
        self.backbone.unfreeze_blocks(num_blocks)


class VisionTransformerBackbone(nn.Module):
    """
    Vision Transformer backbone as an alternative to EfficientNet.
    
    Provides better global context understanding but requires more data.
    """
    
    def __init__(
        self,
        model_name: str = "vit_base_patch16_384",
        pretrained: bool = True,
        drop_rate: float = 0.1,
    ):
        super().__init__()
        
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            drop_rate=drop_rate,
        )
        
        self.num_features = self.backbone.num_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EnsembleModel(nn.Module):
    """
    Ensemble of EfficientNet and Vision Transformer.
    
    Combines CNN's local feature extraction with ViT's global attention.
    """
    
    def __init__(
        self,
        efficientnet_name: str = "efficientnet_b4",
        vit_name: str = "vit_base_patch16_384",
        num_classes: Dict[str, int] = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        if num_classes is None:
            num_classes = {"dr": 5, "glaucoma": 2, "cataract": 4}
        
        # Backbones
        self.efficientnet = EfficientNetBackbone(efficientnet_name, pretrained=True)
        self.vit = VisionTransformerBackbone(vit_name, pretrained=True)
        
        # Fusion
        combined_features = self.efficientnet.num_features + self.vit.num_features
        
        self.fusion = nn.Sequential(
            nn.Linear(combined_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # Heads
        self.heads = nn.ModuleDict({
            task: nn.Linear(512, n_classes)
            for task, n_classes in num_classes.items()
        })
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Extract features from both backbones
        eff_features = self.efficientnet(x)
        vit_features = self.vit(x)
        
        # Concatenate and fuse
        combined = torch.cat([eff_features, vit_features], dim=-1)
        fused = self.fusion(combined)
        
        # Task predictions
        outputs = {
            task: head(fused)
            for task, head in self.heads.items()
        }
        
        return outputs
