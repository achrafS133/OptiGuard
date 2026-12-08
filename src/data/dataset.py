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
from src.data.task_labels import detect_labeled_tasks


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
        active_tasks: Optional[List[str]] = None,
        max_load_side: Optional[int] = None,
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
        self.max_load_side = max_load_side

        # Load labels
        if labels_file:
            labels_path = Path(labels_file)
            self.labels_df = pd.read_csv(labels_path)
            self.active_tasks = active_tasks or detect_labeled_tasks(labels_path)
            self.image_files = [
                self.data_dir / f"{img_id}.png"
                for img_id in self.labels_df["image_id"]
            ]
        else:
            self.labels_df = None
            self.active_tasks = active_tasks or (["dr"] if task == "multi" else [task])
            self.image_files = (
                list(self.data_dir.glob("*.png"))
                + list(self.data_dir.glob("*.jpg"))
                + list(self.data_dir.glob("*.jpeg"))
            )
        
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

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.max_load_side:
            height, width = image.shape[:2]
            longest = max(height, width)
            if longest > self.max_load_side:
                scale = self.max_load_side / longest
                image = cv2.resize(
                    image,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )

        image = self.preprocessor.process(image)

        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]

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

        if "dr" in self.active_tasks and self.task in ["dr", "multi"]:
            labels["dr"] = int(row.get("dr_grade", row.get("diagnosis", 0)))

        if "glaucoma" in self.active_tasks and self.task in ["glaucoma", "multi"]:
            labels["glaucoma"] = int(row["glaucoma"])

        if "cataract" in self.active_tasks and self.task in ["cataract", "multi"]:
            labels["cataract"] = int(row["cataract"])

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
    batch_size: int = 4,
    num_workers: int = 0,
    image_size: int = 224,
    preprocess_image_size: Optional[int] = None,
    crop_size: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    use_weighted_sampler: bool = True,
    augmentation_config: Optional[Dict] = None,
    active_tasks: Optional[List[str]] = None,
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
    target_size = crop_size or image_size
    prep_size = preprocess_image_size or target_size
    preprocessor = FundusPreprocessor(
        PreprocessingConfig(
            image_size=prep_size,
            crop_size=target_size,
        )
    )
    use_pin_memory = bool(pin_memory) if pin_memory is not None else torch.cuda.is_available()
    enable_pin_memory = use_pin_memory and torch.cuda.is_available()

    train_transform = get_train_transforms(target_size, augmentation_config)
    val_transform = get_val_transforms(target_size)

    train_dataset = FundusDataset(
        data_dir=train_dir,
        labels_file=train_labels,
        transform=train_transform,
        preprocessor=preprocessor,
        task="multi",
        active_tasks=active_tasks,
        max_load_side=max(prep_size, target_size),
    )

    val_dataset = FundusDataset(
        data_dir=val_dir,
        labels_file=val_labels,
        transform=val_transform,
        preprocessor=preprocessor,
        task="multi",
        active_tasks=active_tasks,
        max_load_side=max(prep_size, target_size),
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
    
    loader_common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": enable_pin_memory,
        "collate_fn": collate_multi_task,
    }
    if num_workers > 0:
        loader_common["persistent_workers"] = False
        loader_common["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        **loader_common,
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_common,
    )

    return train_loader, val_loader


def collate_multi_task(batch):
    """
    Custom collate function for multi-task learning.

    Handles dictionary labels by stacking only tasks present in the batch.
    """
    images = torch.stack([item[0] for item in batch], dim=0).contiguous()
    label_keys = batch[0][1].keys()
    labels = {
        key: torch.tensor([item[1][key] for item in batch], dtype=torch.long)
        for key in label_keys
    }
    return images, labels
