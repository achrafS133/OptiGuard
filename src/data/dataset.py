"""
Fundus Image Dataset
====================

PyTorch Dataset implementation for multi-disease fundus classification.
Supports both single-label and multi-task learning scenarios.
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable
import cv2
from PIL import Image

from src.data.preprocessing import FundusPreprocessor, PreprocessingConfig
from src.data.augmentation import get_train_transforms, get_val_transforms


class FundusDataset(Dataset):
    """
    Multi-task fundus image dataset for eye disease classification.
    
    Supports simultaneous classification of:
    - Diabetic Retinopathy (5-class)
    - Glaucoma (binary)
    - Cataract (4-class)
    
    Example:
        >>> dataset = FundusDataset(
        ...     data_dir="data/processed/train",
        ...     labels_file="labels.csv",
        ...     transform=get_train_transforms()
        ... )
        >>> image, labels = dataset[0]
        >>> print(labels)  # {'dr': 2, 'glaucoma': 0, 'cataract': 1}
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        labels_file: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None,
        preprocessor: Optional[FundusPreprocessor] = None,
        task: str = "multi",  # "dr", "glaucoma", "cataract", or "multi"
        return_path: bool = False,
    ):
        """
        Args:
            data_dir: Directory containing fundus images
            labels_file: CSV file with columns: image_id, dr_grade, glaucoma, cataract
            transform: Albumentations transform pipeline
            preprocessor: FundusPreprocessor instance for CLAHE etc.
            task: Which task(s) to return labels for
            return_path: If True, also return image path
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.preprocessor = preprocessor or FundusPreprocessor()
        self.task = task
        self.return_path = return_path
        
        # Load labels
        if labels_file:
            self.labels_df = pd.read_csv(labels_file)
            self.image_files = [
                self.data_dir / f"{img_id}.png" 
                for img_id in self.labels_df["image_id"]
            ]
        else:
            # If no labels file, auto-discover images
            self.image_files = list(self.data_dir.glob("*.png")) + \
                               list(self.data_dir.glob("*.jpg")) + \
                               list(self.data_dir.glob("*.jpeg"))
            self.labels_df = None
        
        # Validate files exist
        self.image_files = [f for f in self.image_files if f.exists()]
        
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {self.data_dir}")
        
        print(f"Loaded {len(self.image_files)} images from {self.data_dir}")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, int]]:
        """
        Get a single sample.
        
        Returns:
            image: Tensor of shape (C, H, W)
            labels: Dictionary with task labels
        """
        image_path = self.image_files[idx]
        
        # Load and preprocess image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply preprocessing (CLAHE, etc.)
        image = self.preprocessor.process(image)
        
        # Apply augmentations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        # Get labels
        labels = self._get_labels(idx)
        
        if self.return_path:
            return image, labels, str(image_path)
        
        return image, labels
    
    def _get_labels(self, idx: int) -> Dict[str, int]:
        """Extract labels for the given index."""
        if self.labels_df is None:
            # Return dummy labels for inference
            return {"dr": -1, "glaucoma": -1, "cataract": -1}
        
        row = self.labels_df.iloc[idx]
        
        labels = {}
        
        if self.task in ["dr", "multi"]:
            labels["dr"] = int(row.get("dr_grade", row.get("diagnosis", 0)))
        
        if self.task in ["glaucoma", "multi"]:
            labels["glaucoma"] = int(row.get("glaucoma", 0))
        
        if self.task in ["cataract", "multi"]:
            labels["cataract"] = int(row.get("cataract", 0))
        
        return labels
    
    def get_class_weights(self, task: str = "dr") -> torch.Tensor:
        """
        Calculate class weights for handling imbalanced data.
        
        Args:
            task: Which task to calculate weights for
            
        Returns:
            Tensor of class weights
        """
        if self.labels_df is None:
            raise ValueError("Cannot calculate weights without labels")
        
        column_map = {
            "dr": "dr_grade",
            "glaucoma": "glaucoma",
            "cataract": "cataract"
        }
        
        col = column_map.get(task, "dr_grade")
        if col not in self.labels_df.columns:
            col = "diagnosis"  # Fallback for APTOS format
        
        class_counts = self.labels_df[col].value_counts().sort_index()
        
        # Inverse frequency weighting
        weights = 1.0 / class_counts.values
        weights = weights / weights.sum() * len(weights)
        
        return torch.tensor(weights, dtype=torch.float32)
    
    def get_sampler_weights(self, task: str = "dr") -> np.ndarray:
        """
        Get per-sample weights for WeightedRandomSampler.
        
        Args:
            task: Which task to weight by
            
        Returns:
            Array of sample weights
        """
        class_weights = self.get_class_weights(task)
        
        column_map = {
            "dr": "dr_grade",
            "glaucoma": "glaucoma",
            "cataract": "cataract"
        }
        
        col = column_map.get(task, "dr_grade")
        if col not in self.labels_df.columns:
            col = "diagnosis"
        
        sample_weights = np.array([
            class_weights[label].item() 
            for label in self.labels_df[col]
        ])
        
        return sample_weights


def create_dataloaders(
    train_dir: Union[str, Path],
    val_dir: Union[str, Path],
    train_labels: Union[str, Path],
    val_labels: Union[str, Path],
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 448,
    use_weighted_sampler: bool = True,
    augmentation_config: Optional[Dict] = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        train_dir: Training images directory
        val_dir: Validation images directory
        train_labels: Training labels CSV
        val_labels: Validation labels CSV
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Target image size
        use_weighted_sampler: Use weighted sampler for class balance
        augmentation_config: Optional augmentation configuration
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create transforms
    train_transform = get_train_transforms(image_size, augmentation_config)
    val_transform = get_val_transforms(image_size)
    
    # Create datasets
    train_dataset = FundusDataset(
        data_dir=train_dir,
        labels_file=train_labels,
        transform=train_transform,
        task="multi"
    )
    
    val_dataset = FundusDataset(
        data_dir=val_dir,
        labels_file=val_labels,
        transform=val_transform,
        task="multi"
    )
    
    # Create sampler for class imbalance
    sampler = None
    if use_weighted_sampler:
        sample_weights = train_dataset.get_sampler_weights("dr")
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def collate_multi_task(batch):
    """
    Custom collate function for multi-task learning.
    
    Handles dictionary labels by stacking them separately.
    """
    images = torch.stack([item[0] for item in batch])
    
    labels = {
        "dr": torch.tensor([item[1]["dr"] for item in batch]),
        "glaucoma": torch.tensor([item[1]["glaucoma"] for item in batch]),
        "cataract": torch.tensor([item[1]["cataract"] for item in batch]),
    }
    
    return images, labels
