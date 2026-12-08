"""
Pydantic Schemas for OphthalmoGuard API
=======================================

Request and response models for the prediction API.
"""

from pydantic import BaseModel, ConfigDict, Field
from typing import Dict, List, Optional
from enum import Enum
from datetime import datetime


class TaskEnum(str, Enum):
    """Available prediction tasks."""
    DR = "dr"
    GLAUCOMA = "glaucoma"
    CATARACT = "cataract"
    ALL = "all"


class DRGrade(int, Enum):
    """Diabetic Retinopathy severity grades."""
    NO_DR = 0
    MILD = 1
    MODERATE = 2
    SEVERE = 3
    PROLIFERATIVE = 4


class GlaucomaStatus(int, Enum):
    """Glaucoma classification."""
    NORMAL = 0
    GLAUCOMA = 1


class CataractGrade(int, Enum):
    """Cataract severity grades."""
    NONE = 0
    MILD = 1
    MODERATE = 2
    SEVERE = 3


class AttentionRegion(BaseModel):
    """Region of attention from Grad-CAM analysis."""
    id: int = Field(..., description="Region identifier")
    name: str = Field(..., description="Anatomical region name")
    bounds: Dict[str, int] = Field(..., description="Bounding box coordinates")
    attention_score: float = Field(..., ge=0, le=1, description="Attention intensity")
    area_percentage: float = Field(..., description="Percentage of image area")


class SafetyFlag(BaseModel):
    """Clinical safety warning."""
    type: str = Field(..., description="Warning type code")
    message: str = Field(..., description="Human-readable warning message")
    severity: str = Field(..., description="Warning severity: info, warning, error, critical")


class TaskPrediction(BaseModel):
    """Prediction result for a single task."""
    task: str = Field(..., description="Task name (dr, glaucoma, cataract)")
    predicted_class: int = Field(..., description="Predicted class index")
    class_name: str = Field(..., description="Human-readable class name")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    probabilities: List[float] = Field(..., description="Class probabilities")


class PredictionRequest(BaseModel):
    """Request body for prediction endpoint."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "include_explanation": True,
                "tasks": ["all"],
                "patient_id": "P12345",
            }
        }
    )

    include_explanation: bool = Field(
        default=True,
        description="Generate Grad-CAM explanation"
    )
    tasks: List[TaskEnum] = Field(
        default=[TaskEnum.ALL],
        description="Which tasks to run"
    )
    patient_id: Optional[str] = Field(
        default=None,
        description="Optional patient identifier for tracking",
    )


class PredictionResponse(BaseModel):
    """Response from prediction endpoint."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "request_id": "req_abc123",
                "timestamp": "2026-01-17T16:00:00Z",
                "image_quality_score": 0.92,
                "predictions": {
                    "dr": {
                        "task": "dr",
                        "predicted_class": 2,
                        "class_name": "Moderate NPDR",
                        "confidence": 0.87,
                        "probabilities": [0.05, 0.03, 0.87, 0.03, 0.02],
                    }
                },
                "attention_regions": [
                    {
                        "id": 1,
                        "name": "superior-temporal",
                        "bounds": {"x": 200, "y": 100, "width": 80, "height": 60},
                        "attention_score": 0.85,
                        "area_percentage": 2.3,
                    }
                ],
                "clinical_notes": "Moderate non-proliferative DR detected...",
                "safety_flags": [],
                "recommended_action": "specialist_referral_3_months",
            }
        }
    )

    request_id: str = Field(..., description="Unique request identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Image info
    image_quality_score: float = Field(..., ge=0, le=1, description="Image quality assessment")
    
    # Predictions
    predictions: Dict[str, TaskPrediction] = Field(..., description="Predictions by task")
    
    # Explainability
    attention_regions: Optional[List[AttentionRegion]] = Field(
        default=None,
        description="High-attention regions from Grad-CAM"
    )
    clinical_notes: Optional[str] = Field(
        default=None,
        description="AI-generated clinical interpretation"
    )
    explanation_image_url: Optional[str] = Field(
        default=None,
        description="URL to Grad-CAM visualization"
    )
    
    # Safety
    safety_flags: List[SafetyFlag] = Field(
        default_factory=list,
        description="Clinical safety warnings"
    )
    recommended_action: str = Field(
        default="routine_screening",
        description="Recommended clinical action",
    )
    trained_tasks: List[str] = Field(
        default_factory=list,
        description="Tasks that were actually trained in the loaded checkpoint",
    )
    checkpoint_loaded: bool = Field(
        default=False,
        description="Whether fine-tuned checkpoint weights were loaded",
    )
    disclaimer: str = Field(
        default=(
            "Research and decision-support prototype only — not a medical device. "
            "Do not use as the sole basis for diagnosis or treatment."
        ),
        description="Non-clinical use disclaimer",
    )


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str = Field(default="healthy")
    model_loaded: bool = Field(default=True)
    checkpoint_loaded: bool = Field(default=False)
    trained_tasks: List[str] = Field(default_factory=lambda: ["dr"])
    version: str = Field(default="0.3.0")
    gpu_available: bool = Field(default=False)


class BatchPredictionRequest(BaseModel):
    """Request for batch prediction."""
    image_urls: List[str] = Field(..., description="URLs of images to process")
    include_explanation: bool = Field(default=False)
    tasks: List[TaskEnum] = Field(default=[TaskEnum.DR])


class BatchPredictionResponse(BaseModel):
    """Response for batch prediction."""
    request_id: str
    total_images: int
    processed: int
    failed: int
    results: List[PredictionResponse]
    errors: List[Dict[str, str]]
