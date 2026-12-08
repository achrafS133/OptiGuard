"""
Explainability Module for OphthalmoGuard AI
============================================

Implements Grad-CAM and other XAI techniques for generating
visual explanations of model predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

try:
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, LayerCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    GRAD_CAM_AVAILABLE = True
except ImportError:
    GRAD_CAM_AVAILABLE = False
    print("Warning: pytorch-grad-cam not installed. Explainability features limited.")


@dataclass
class ExplanationResult:
    """Container for explainability results."""
    heatmap: np.ndarray                    # Grad-CAM overlay image
    attention_regions: List[Dict]          # Detected attention regions
    confidence: float                      # Model confidence score
    predicted_class: int                   # Predicted class index
    class_name: str                        # Human-readable class name
    clinical_notes: str                    # Auto-generated clinical notes
    raw_cam: np.ndarray                    # Raw CAM values (for further processing)


class ExplainabilityEngine:
    """
    Generate visual explanations for OphthalmoGuard predictions.
    
    Uses Grad-CAM to highlight regions that influenced the model's decision,
    helping clinicians understand and trust AI recommendations.
    
    Example:
        >>> engine = ExplainabilityEngine(model)
        >>> result = engine.explain(image, task="dr")
        >>> cv2.imwrite("explanation.png", result.heatmap)
    """
    
    # Class names for each task
    CLASS_NAMES = {
        "dr": [
            "No DR",
            "Mild NPDR",
            "Moderate NPDR",
            "Severe NPDR",
            "Proliferative DR"
        ],
        "glaucoma": ["Normal", "Glaucoma"],
        "cataract": ["None", "Mild", "Moderate", "Severe"],
    }
    
    # Clinical interpretation templates
    CLINICAL_TEMPLATES = {
        "dr": {
            0: "No signs of diabetic retinopathy detected. Retinal vasculature appears normal.",
            1: "Mild non-proliferative DR. Minor microaneurysms detected in {regions}.",
            2: "Moderate non-proliferative DR. Multiple microaneurysms and hemorrhages in {regions}. Recommend specialist review within 3-6 months.",
            3: "Severe non-proliferative DR. Extensive hemorrhages and venous beading in {regions}. Urgent specialist referral recommended.",
            4: "Proliferative DR detected. Neovascularization observed in {regions}. Immediate specialist intervention required.",
        },
        "glaucoma": {
            0: "Optic disc and cup-to-disc ratio appear within normal limits.",
            1: "Signs consistent with glaucoma. Elevated attention around optic disc margins in {regions}. Recommend IOP measurement and visual field testing.",
        },
        "cataract": {
            0: "No significant lens opacity detected.",
            1: "Mild cataract indication. Minor lens changes may affect image quality.",
            2: "Moderate cataract. Consider ophthalmology referral for assessment.",
            3: "Significant cataract detected. May require surgical evaluation.",
        },
    }
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        class_names: Optional[Dict[str, List[str]]] = None,
    ):
        """
        Initialize explainability engine.
        
        Args:
            model: OphthalmoGuardModel instance
            target_layer: Name of layer to visualize. If None, auto-detects.
            device: Device for computation
        """
        self.model = model.to(device).eval()
        self.device = device
        if class_names:
            self.CLASS_NAMES = class_names
        
        # Auto-detect target layer if not specified
        if target_layer is None:
            target_layer = self._find_target_layer()
        
        self.target_layer = self._get_layer(target_layer)
        
        # Initialize Grad-CAM
        if GRAD_CAM_AVAILABLE:
            self.grad_cam = GradCAM(
                model=model,
                target_layers=[self.target_layer],
            )
            self.grad_cam_plus = GradCAMPlusPlus(
                model=model,
                target_layers=[self.target_layer],
            )
    
    def _find_target_layer(self) -> str:
        """Auto-detect the best layer for Grad-CAM visualization."""
        # For EfficientNet, target the last conv block
        if hasattr(self.model, 'backbone'):
            if hasattr(self.model.backbone, 'backbone'):
                # EfficientNet in timm
                return "backbone.backbone.conv_head"
        
        # Fallback: look for common layer names
        for name, module in self.model.named_modules():
            if 'conv_head' in name or 'layer4' in name:
                return name
        
        raise ValueError("Could not auto-detect target layer for Grad-CAM")
    
    def _get_layer(self, layer_name: str) -> nn.Module:
        """Get layer module by name."""
        parts = layer_name.split('.')
        module = self.model
        
        for part in parts:
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        
        return module
    
    @torch.no_grad()
    def explain(
        self,
        image: Union[torch.Tensor, np.ndarray],
        task: str = "dr",
        target_class: Optional[int] = None,
        use_gradcam_plus: bool = False,
    ) -> ExplanationResult:
        """
        Generate explanation for a single image.
        
        Args:
            image: Input image (C, H, W) tensor or (H, W, C) numpy array
            task: Which task to explain ("dr", "glaucoma", "cataract")
            target_class: Class to explain. If None, uses predicted class.
            use_gradcam_plus: Use Grad-CAM++ instead of Grad-CAM
            
        Returns:
            ExplanationResult with heatmap and clinical notes
        """
        if not GRAD_CAM_AVAILABLE:
            raise RuntimeError("pytorch-grad-cam not installed")
        
        # Prepare input
        if isinstance(image, np.ndarray):
            # Assume (H, W, C) format, normalize
            rgb_image = image.copy()
            if image.max() > 1.0:
                rgb_image = rgb_image / 255.0
            
            # Convert to tensor
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()
            image_tensor = image_tensor.unsqueeze(0)
        else:
            image_tensor = image.unsqueeze(0) if image.dim() == 3 else image
            # Denormalize for visualization
            rgb_image = self._denormalize(image_tensor[0])
        
        image_tensor = image_tensor.to(self.device)
        
        # Get prediction
        outputs = self.model(image_tensor)
        task_output = outputs[task]
        
        if task == "glaucoma" and task_output.dim() > 1 and task_output.size(-1) == 1:
            prob_pos = torch.sigmoid(task_output.view(-1))[0]
            pred_class = int((prob_pos > 0.5).item())
            confidence = float(prob_pos if pred_class == 1 else 1.0 - prob_pos)
        else:
            probs = F.softmax(task_output, dim=-1)
            pred_class = probs.argmax(dim=-1).item()
            confidence = probs[0, pred_class].item()
        
        # Use predicted class if target not specified
        if target_class is None:
            target_class = pred_class
        
        # Generate Grad-CAM
        cam_method = self.grad_cam_plus if use_gradcam_plus else self.grad_cam
        
        # Create custom target for multi-task model
        targets = [TaskSpecificTarget(task, target_class)]
        
        grayscale_cam = cam_method(
            input_tensor=image_tensor,
            targets=targets,
        )
        
        # Get single image CAM
        raw_cam = grayscale_cam[0]
        
        # Create visualization
        heatmap = show_cam_on_image(rgb_image, raw_cam, use_rgb=True)
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Extract attention regions
        attention_regions = self._extract_attention_regions(raw_cam)
        
        # Generate clinical notes
        class_name = self.CLASS_NAMES[task][target_class]
        clinical_notes = self._generate_clinical_notes(
            task, target_class, attention_regions, confidence
        )
        
        return ExplanationResult(
            heatmap=heatmap,
            attention_regions=attention_regions,
            confidence=confidence,
            predicted_class=target_class,
            class_name=class_name,
            clinical_notes=clinical_notes,
            raw_cam=raw_cam,
        )
    
    def _denormalize(self, tensor: torch.Tensor) -> np.ndarray:
        """Denormalize tensor to RGB image."""
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        
        tensor = tensor.cpu()
        tensor = tensor * std + mean
        tensor = tensor.clamp(0, 1)
        
        return tensor.permute(1, 2, 0).numpy()
    
    def _extract_attention_regions(
        self,
        cam: np.ndarray,
        threshold: float = 0.5,
    ) -> List[Dict]:
        """
        Extract high-attention regions from CAM.
        
        Returns list of regions with their locations and intensity.
        """
        regions = []
        
        # Threshold the CAM
        binary = (cam > threshold).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        h, w = cam.shape
        
        for i, contour in enumerate(contours):
            if cv2.contourArea(contour) < 100:  # Skip tiny regions
                continue
            
            x, y, cw, ch = cv2.boundingRect(contour)
            
            # Determine anatomical region (rough estimation)
            cx, cy = x + cw // 2, y + ch // 2
            
            if cx < w // 3:
                horizontal = "nasal" if cy < h // 2 else "inferior-nasal"
            elif cx > 2 * w // 3:
                horizontal = "temporal" if cy < h // 2 else "inferior-temporal"
            else:
                horizontal = "central"
            
            if cy < h // 3:
                vertical = "superior"
            elif cy > 2 * h // 3:
                vertical = "inferior"
            else:
                vertical = "central"
            
            region_name = f"{vertical}-{horizontal}" if vertical != horizontal else horizontal
            
            # Calculate mean attention in region
            mask = np.zeros_like(cam)
            cv2.drawContours(mask, [contour], 0, 1, -1)
            mean_attention = (cam * mask).sum() / mask.sum()
            
            regions.append({
                "id": i + 1,
                "name": region_name,
                "bounds": {"x": int(x), "y": int(y), "width": int(cw), "height": int(ch)},
                "attention_score": float(mean_attention),
                "area_percentage": float(cv2.contourArea(contour) / (h * w) * 100),
            })
        
        # Sort by attention score
        regions.sort(key=lambda r: r["attention_score"], reverse=True)
        
        return regions
    
    def _generate_clinical_notes(
        self,
        task: str,
        predicted_class: int,
        attention_regions: List[Dict],
        confidence: float,
    ) -> str:
        """Generate clinical interpretation based on prediction and attention."""
        # Get base template
        template = self.CLINICAL_TEMPLATES.get(task, {}).get(predicted_class, "")
        
        # Format region names
        if attention_regions:
            region_names = [r["name"] for r in attention_regions[:3]]  # Top 3 regions
            regions_str = ", ".join(region_names)
        else:
            regions_str = "diffuse areas"
        
        notes = template.format(regions=regions_str)
        
        # Add confidence note
        if confidence < 0.7:
            notes += f"\n\n⚠️ Note: Model confidence is {confidence:.1%}. Manual review recommended."
        elif confidence > 0.95:
            notes += f"\n\nConfidence: {confidence:.1%} (High)"
        else:
            notes += f"\n\nConfidence: {confidence:.1%}"
        
        return notes
    
    def batch_explain(
        self,
        images: torch.Tensor,
        task: str = "dr",
    ) -> List[ExplanationResult]:
        """Generate explanations for a batch of images."""
        results = []
        
        for i in range(images.size(0)):
            result = self.explain(images[i], task=task)
            results.append(result)
        
        return results
    
    def save_explanation(
        self,
        result: ExplanationResult,
        output_path: Union[str, Path],
        include_original: bool = True,
        original_image: Optional[np.ndarray] = None,
    ):
        """
        Save explanation visualization to file.
        
        Creates a side-by-side comparison of original and explained image
        with clinical notes overlay.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if include_original and original_image is not None:
            # Create side-by-side visualization
            h, w = result.heatmap.shape[:2]
            
            # Resize original to match
            original_resized = cv2.resize(original_image, (w, h))
            
            # Combine images
            combined = np.hstack([original_resized, result.heatmap])
            
            # Add text overlay
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(combined, "Original", (10, 30), font, 1, (255, 255, 255), 2)
            cv2.putText(combined, f"Grad-CAM: {result.class_name}", (w + 10, 30), font, 1, (255, 255, 255), 2)
            cv2.putText(combined, f"Confidence: {result.confidence:.1%}", (w + 10, 60), font, 0.7, (255, 255, 255), 2)
            
            cv2.imwrite(str(output_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(str(output_path), cv2.cvtColor(result.heatmap, cv2.COLOR_RGB2BGR))


class TaskSpecificTarget:
    """
    Custom target for Grad-CAM with multi-task models.
    
    Allows targeting a specific task head for visualization.
    """
    
    def __init__(self, task: str, class_idx: int):
        self.task = task
        self.class_idx = class_idx
    
    def __call__(self, model_output):
        if isinstance(model_output, dict):
            # Multi-task output
            task_output = model_output[self.task]
        else:
            task_output = model_output
        
        if task_output.dim() == 1:
            return task_output[self.class_idx]
        else:
            return task_output[:, self.class_idx]


def create_attention_overlay(
    image: np.ndarray,
    attention_map: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create attention overlay visualization.
    
    Args:
        image: Original RGB image
        attention_map: Attention weights (H, W)
        colormap: OpenCV colormap
        alpha: Blending factor
        
    Returns:
        Blended visualization
    """
    # Normalize attention map
    attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
    
    # Resize to image size
    attention_map = cv2.resize(attention_map, (image.shape[1], image.shape[0]))
    
    # Apply colormap
    heatmap = cv2.applyColorMap(
        (attention_map * 255).astype(np.uint8),
        colormap
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Blend
    overlay = (alpha * heatmap + (1 - alpha) * image).astype(np.uint8)
    
    return overlay
