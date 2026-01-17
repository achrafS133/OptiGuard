"""
Data Augmentation for Medical Imaging
======================================

Implements safe augmentation strategies that preserve
anatomical validity while improving model generalization.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional, Dict, Any
import cv2


def get_train_transforms(
    image_size: int = 448,
    config: Optional[Dict[str, Any]] = None
) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Augmentations are carefully selected to:
    1. Preserve anatomical validity (no extreme distortions)
    2. Simulate real-world imaging variations
    3. Improve generalization across different fundus cameras
    
    Args:
        image_size: Target image size
        config: Optional augmentation configuration
        
    Returns:
        Albumentations Compose transform
    """
    config = config or {}
    
    return A.Compose([
        # === Geometric Augmentations ===
        # These simulate different eye orientations and camera positions
        
        A.HorizontalFlip(p=config.get("horizontal_flip", 0.5)),
        A.VerticalFlip(p=config.get("vertical_flip", 0.5)),
        A.RandomRotate90(p=0.5),
        
        A.ShiftScaleRotate(
            shift_limit=config.get("shift_limit", 0.1),
            scale_limit=config.get("scale_limit", 0.15),
            rotate_limit=config.get("rotate_limit", 180),
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.7
        ),
        
        # === Photometric Augmentations ===
        # Simulate different lighting conditions and camera settings
        
        A.RandomBrightnessContrast(
            brightness_limit=config.get("brightness_limit", 0.2),
            contrast_limit=config.get("contrast_limit", 0.2),
            p=0.5
        ),
        
        A.HueSaturationValue(
            hue_shift_limit=10,  # Keep small to preserve lesion colors
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.3
        ),
        
        # === Noise & Blur ===
        # Simulate real-world image quality variations
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3), p=1.0),
        ], p=config.get("gaussian_noise", 0.3)),
        
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=3, p=1.0),
        ], p=0.2),
        
        # === Regularization ===
        # Dropout-style augmentation for robustness
        
        A.CoarseDropout(
            max_holes=config.get("coarse_dropout", {}).get("max_holes", 8),
            max_height=config.get("coarse_dropout", {}).get("max_height", 32),
            max_width=config.get("coarse_dropout", {}).get("max_width", 32),
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=config.get("coarse_dropout", {}).get("probability", 0.3)
        ),
        
        # === Final Processing ===
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 448) -> A.Compose:
    """
    Get validation/test augmentation pipeline.
    
    Only applies deterministic preprocessing without random augmentations.
    
    Args:
        image_size: Target image size
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ])


def get_tta_transforms(image_size: int = 448) -> list:
    """
    Get Test-Time Augmentation (TTA) transforms.
    
    Returns multiple transforms for TTA ensemble prediction.
    
    Args:
        image_size: Target image size
        
    Returns:
        List of Albumentations Compose transforms
    """
    base_normalize = [
        A.Resize(image_size, image_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2(),
    ]
    
    tta_variants = [
        # Original
        A.Compose(base_normalize),
        
        # Horizontal flip
        A.Compose([A.HorizontalFlip(p=1.0)] + base_normalize),
        
        # Vertical flip
        A.Compose([A.VerticalFlip(p=1.0)] + base_normalize),
        
        # 90 degree rotation
        A.Compose([A.Rotate(limit=(90, 90), p=1.0)] + base_normalize),
        
        # 180 degree rotation
        A.Compose([A.Rotate(limit=(180, 180), p=1.0)] + base_normalize),
        
        # 270 degree rotation
        A.Compose([A.Rotate(limit=(270, 270), p=1.0)] + base_normalize),
    ]
    
    return tta_variants


class MixUp:
    """
    MixUp augmentation for medical imaging.
    
    Blends two images and their labels to create a new sample.
    Helps with class imbalance and improves generalization.
    """
    
    def __init__(self, alpha: float = 0.4):
        """
        Args:
            alpha: Beta distribution parameter for mixing ratio
        """
        self.alpha = alpha
    
    def __call__(
        self, 
        image1, 
        image2, 
        label1, 
        label2
    ):
        """
        Apply MixUp to a pair of images and labels.
        
        Returns:
            Mixed image and interpolated labels
        """
        import numpy as np
        
        # Sample mixing ratio from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Mix images
        mixed_image = lam * image1 + (1 - lam) * image2
        
        # For classification, return both labels with weights
        # The loss function should handle soft labels
        return mixed_image, (label1, label2, lam)


class CutMix:
    """
    CutMix augmentation for medical imaging.
    
    Cuts a patch from one image and pastes it onto another.
    More aggressive than MixUp, may require careful tuning for medical images.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Beta distribution parameter for mixing ratio
        """
        self.alpha = alpha
    
    def __call__(
        self, 
        image1, 
        image2, 
        label1, 
        label2
    ):
        """
        Apply CutMix to a pair of images.
        
        Returns:
            Mixed image and interpolated labels
        """
        import numpy as np
        
        lam = np.random.beta(self.alpha, self.alpha)
        
        _, H, W = image1.shape
        
        # Get random box coordinates
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        # Create mixed image
        mixed_image = image1.clone()
        mixed_image[:, bby1:bby2, bbx1:bbx2] = image2[:, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual box area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        return mixed_image, (label1, label2, lam)
