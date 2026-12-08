"""
Fundus Image Preprocessing Pipeline
====================================

Implements CLAHE enhancement, normalization, and quality checks
for fundus photography images.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Union
from dataclasses import dataclass


@dataclass
class PreprocessingConfig:
    """Configuration for fundus preprocessing."""
    image_size: int = 512
    crop_size: int = 448
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


class FundusPreprocessor:
    """
    Medical-grade preprocessing pipeline for fundus images.
    
    Implements Ben Graham's Kaggle-winning preprocessing technique
    with CLAHE enhancement for improved vessel visibility.
    
    Example:
        >>> preprocessor = FundusPreprocessor()
        >>> image = preprocessor.process("path/to/fundus.jpg")
        >>> print(image.shape)  # (448, 448, 3)
    """
    
    def __init__(self, config: Optional[PreprocessingConfig] = None):
        self.config = config or PreprocessingConfig()
        
        # Initialize CLAHE
        pass
    
    def process(
        self, 
        image: Union[str, Path, np.ndarray],
        return_original: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Apply full preprocessing pipeline to a fundus image.
        
        Args:
            image: Path to image or numpy array (BGR or RGB)
            return_original: If True, also return the original cropped image
            
        Returns:
            Preprocessed image as numpy array (H, W, C) in RGB format
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise ValueError(f"Could not load image: {image}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image.copy()
        
        original = img.copy() if return_original else None
        
        # Step 1: Crop black borders (circular fundus mask)
        img = self._crop_black_borders(img)
        
        # Step 2: Resize to target size
        img = cv2.resize(img, (self.config.image_size, self.config.image_size))
        
        # Step 3: Center crop
        if self.config.crop_size < self.config.image_size:
            img = self._center_crop(img, self.config.crop_size)
        
        # Step 4: Apply CLAHE enhancement
        if self.config.apply_clahe:
            img = self._apply_clahe(img)
        
        if return_original:
            original = cv2.resize(original, (self.config.crop_size, self.config.crop_size))
            return img, original
        
        return img
    
    def _crop_black_borders(self, image: np.ndarray) -> np.ndarray:
        """
        Remove black borders around the circular fundus region.
        
        Uses thresholding to find the fundus boundary and crops
        to the bounding rectangle.
        """
        # Convert to grayscale for thresholding
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Threshold to find non-black regions
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return image
        
        # Get largest contour (the fundus)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add small padding
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)
        
        # Crop to bounding rectangle
        cropped = image[y:y+h, x:x+w]
        
        # Make square by padding the shorter dimension
        if cropped.shape[0] != cropped.shape[1]:
            size = max(cropped.shape[0], cropped.shape[1])
            squared = np.zeros((size, size, 3), dtype=np.uint8)
            
            y_offset = (size - cropped.shape[0]) // 2
            x_offset = (size - cropped.shape[1]) // 2
            
            squared[
                y_offset:y_offset+cropped.shape[0],
                x_offset:x_offset+cropped.shape[1]
            ] = cropped
            
            return squared
        
        return cropped
    
    def _center_crop(self, image: np.ndarray, crop_size: int) -> np.ndarray:
        """Center crop image to specified size."""
        h, w = image.shape[:2]
        
        start_y = (h - crop_size) // 2
        start_x = (w - crop_size) // 2
        
        return image[start_y:start_y+crop_size, start_x:start_x+crop_size]
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization.
        
        CLAHE is applied to the L channel in LAB color space
        to enhance contrast while preserving color information.
        This significantly improves visibility of:
        - Blood vessels
        - Microaneurysms
        - Hemorrhages
        - Optic disc boundaries
        """
        # Create CLAHE object locally (to avoid pickling issues)
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_tile_grid_size
        )
        
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return enhanced
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to ImageNet statistics.
        
        Args:
            image: RGB image as numpy array (0-255 range)
            
        Returns:
            Normalized image as float32 array
        """
        # Convert to float and scale to [0, 1]
        img = image.astype(np.float32) / 255.0
        
        # Apply normalization
        mean = np.array(self.config.normalize_mean, dtype=np.float32)
        std = np.array(self.config.normalize_std, dtype=np.float32)
        
        img = (img - mean) / std
        
        return img
    
    def check_quality(self, image: np.ndarray) -> dict:
        """
        Assess image quality for screening suitability.
        
        Returns:
            Dictionary with quality metrics and overall score
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Brightness check
        brightness = np.mean(gray) / 255.0
        brightness_ok = 0.2 < brightness < 0.8
        
        # Contrast check (standard deviation)
        contrast = np.std(gray) / 255.0
        contrast_ok = contrast > 0.1
        
        # Blur detection (Laplacian variance)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = laplacian.var()
        blur_ok = blur_score > 100
        
        # Overall quality score (0-1)
        quality_score = (
            0.3 * (1.0 if brightness_ok else 0.5) +
            0.3 * (1.0 if contrast_ok else 0.5) +
            0.4 * min(1.0, blur_score / 500)
        )
        
        return {
            "brightness": brightness,
            "brightness_ok": brightness_ok,
            "contrast": contrast,
            "contrast_ok": contrast_ok,
            "blur_score": blur_score,
            "blur_ok": blur_ok,
            "quality_score": quality_score,
            "is_acceptable": quality_score > 0.5
        }


def ben_graham_preprocessing(
    image: np.ndarray,
    sigmaX: int = 10
) -> np.ndarray:
    """
    Ben Graham's Kaggle competition preprocessing.
    
    This technique subtracts local average color to normalize
    for different lighting conditions across fundus cameras.
    
    Args:
        image: RGB fundus image
        sigmaX: Gaussian blur sigma for local averaging
        
    Returns:
        Preprocessed image
    """
    # Apply Gaussian blur to get local average
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX)
    
    # Subtract local average and add middle gray
    processed = cv2.addWeighted(image, 4, blur, -4, 128)
    
    return processed
