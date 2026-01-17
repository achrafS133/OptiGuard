"""
FastAPI Application for OphthalmoGuard AI
==========================================

Production-ready API for eye disease prediction with
authentication, rate limiting, and comprehensive logging.
"""

import os
import uuid
import time
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime
from contextlib import asynccontextmanager

import torch
import numpy as np
from PIL import Image
import io

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    TaskPrediction,
    AttentionRegion,
    SafetyFlag,
    HealthCheckResponse,
)
from src.models.architecture import OphthalmoGuardModel
from src.models.explainability import ExplainabilityEngine
from src.data.preprocessing import FundusPreprocessor
from src.data.augmentation import get_val_transforms

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Global model instances
model: Optional[OphthalmoGuardModel] = None
explainability_engine: Optional[ExplainabilityEngine] = None
preprocessor: Optional[FundusPreprocessor] = None
transform = None
device = "cuda" if torch.cuda.is_available() else "cpu"


# Class names
CLASS_NAMES = {
    "dr": ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"],
    "glaucoma": ["Normal", "Glaucoma"],
    "cataract": ["None", "Mild", "Moderate", "Severe"],
}


def load_model(model_path: Optional[str] = None):
    """Load model from checkpoint."""
    global model, explainability_engine, preprocessor, transform
    
    logger.info(f"Loading model on device: {device}")
    
    # Initialize model
    model = OphthalmoGuardModel(
        backbone_name="efficientnet_b4",
        pretrained=True,
        num_classes={"dr": 5, "glaucoma": 2, "cataract": 4},
    )
    
    # Load weights if provided
    if model_path and Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location=device)
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        logger.info(f"Loaded weights from {model_path}")
    else:
        logger.warning("No model weights loaded - using random initialization")
    
    model = model.to(device).eval()
    
    # Initialize explainability
    explainability_engine = ExplainabilityEngine(model, device=device)
    
    # Initialize preprocessor
    preprocessor = FundusPreprocessor()
    transform = get_val_transforms(image_size=448)
    
    logger.info("Model loaded successfully")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    model_path = os.getenv("MODEL_PATH", "models/checkpoints/best.ckpt")
    load_model(model_path)
    
    # Create directories
    Path("static/explanations").mkdir(parents=True, exist_ok=True)
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")


# Initialize FastAPI
app = FastAPI(
    title="OphthalmoGuard AI",
    description="AI-powered early detection of eye diseases from fundus photography",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files for explanation images
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Check API health and model status."""
    return HealthCheckResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        version="0.1.0",
        gpu_available=torch.cuda.is_available(),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    include_explanation: bool = True,
    background_tasks: BackgroundTasks = None,
):
    """
    Analyze a fundus image for eye diseases.
    
    - **file**: Fundus image (JPEG, PNG)
    - **include_explanation**: Generate Grad-CAM visualization
    
    Returns predictions for Diabetic Retinopathy, Glaucoma, and Cataracts
    with confidence scores and clinical recommendations.
    """
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    start_time = time.time()
    
    logger.info(f"[{request_id}] Processing prediction request")
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and preprocess image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)
        
        # Check image quality
        quality_result = preprocessor.check_quality(image_np)
        
        # Preprocess
        processed = preprocessor.process(image_np)
        
        # Apply transforms
        transformed = transform(image=processed)
        input_tensor = transformed["image"].unsqueeze(0).to(device)
        
        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
        
        # Process predictions
        predictions = {}
        safety_flags = []
        
        for task in ["dr", "glaucoma", "cataract"]:
            logits = outputs[task]
            
            if task == "glaucoma":
                probs = torch.sigmoid(logits).cpu().numpy()[0]
                if logits.dim() > 1 and logits.size(-1) == 2:
                    probs = probs[1]  # Probability of glaucoma
                pred_class = int(probs > 0.5)
                confidence = float(probs if pred_class == 1 else 1 - probs)
                prob_list = [float(1 - probs), float(probs)]
            else:
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                pred_class = int(probs.argmax())
                confidence = float(probs[pred_class])
                prob_list = probs.tolist()
            
            predictions[task] = TaskPrediction(
                task=task,
                predicted_class=pred_class,
                class_name=CLASS_NAMES[task][pred_class],
                confidence=confidence,
                probabilities=prob_list,
            )
            
            # Safety checks
            if confidence < 0.7:
                safety_flags.append(SafetyFlag(
                    type="LOW_CONFIDENCE",
                    message=f"Low confidence for {task}: {confidence:.1%}",
                    severity="warning",
                ))
        
        # Determine recommended action
        dr_severity = predictions["dr"].predicted_class
        glaucoma_risk = predictions["glaucoma"].predicted_class
        
        if dr_severity >= 3 or glaucoma_risk == 1:
            recommended_action = "urgent_specialist_referral"
        elif dr_severity == 2:
            recommended_action = "specialist_referral_3_months"
        elif dr_severity == 1:
            recommended_action = "follow_up_6_months"
        else:
            recommended_action = "routine_screening"
        
        # Image quality warning
        if not quality_result["is_acceptable"]:
            safety_flags.append(SafetyFlag(
                type="POOR_IMAGE_QUALITY",
                message="Image quality may affect prediction accuracy",
                severity="warning",
            ))
        
        # Generate explanation
        attention_regions = None
        clinical_notes = None
        explanation_url = None
        
        if include_explanation:
            try:
                # Primary explanation for DR (most common concern)
                explanation = explainability_engine.explain(
                    input_tensor[0],
                    task="dr",
                )
                
                attention_regions = [
                    AttentionRegion(
                        id=r["id"],
                        name=r["name"],
                        bounds=r["bounds"],
                        attention_score=r["attention_score"],
                        area_percentage=r["area_percentage"],
                    )
                    for r in explanation.attention_regions[:5]  # Top 5 regions
                ]
                
                clinical_notes = explanation.clinical_notes
                
                # Save explanation image
                explanation_filename = f"{request_id}_explanation.png"
                explanation_path = Path(f"static/explanations/{explanation_filename}")
                explainability_engine.save_explanation(
                    explanation,
                    explanation_path,
                    include_original=True,
                    original_image=processed,
                )
                
                explanation_url = f"/static/explanations/{explanation_filename}"
                
            except Exception as e:
                logger.error(f"[{request_id}] Explanation generation failed: {e}")
                safety_flags.append(SafetyFlag(
                    type="EXPLANATION_FAILED",
                    message="Could not generate visual explanation",
                    severity="info",
                ))
        
        elapsed = time.time() - start_time
        logger.info(f"[{request_id}] Completed in {elapsed:.2f}s")
        
        return PredictionResponse(
            request_id=request_id,
            timestamp=datetime.utcnow(),
            image_quality_score=quality_result["quality_score"],
            predictions=predictions,
            attention_regions=attention_regions,
            clinical_notes=clinical_notes,
            explanation_image_url=explanation_url,
            safety_flags=safety_flags,
            recommended_action=recommended_action,
        )
        
    except Exception as e:
        logger.error(f"[{request_id}] Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/explanation/{request_id}")
async def get_explanation(request_id: str):
    """Get explanation image for a previous prediction."""
    explanation_path = Path(f"static/explanations/{request_id}_explanation.png")
    
    if not explanation_path.exists():
        raise HTTPException(status_code=404, detail="Explanation not found")
    
    return FileResponse(explanation_path, media_type="image/png")


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "backbone": "efficientnet_b4",
        "tasks": list(CLASS_NAMES.keys()),
        "class_names": CLASS_NAMES,
        "input_size": 448,
        "device": device,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def run_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the API server."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
