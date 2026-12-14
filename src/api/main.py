"""
FastAPI application for OptiGuard AI
=====================================

Production-oriented API for fundus screening with structured logging,
CORS configuration, and Grad-CAM explainability.
"""

import io
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src import __version__ as APP_VERSION  # noqa: N812
from src.api.schemas import (
    AttentionRegion,
    HealthCheckResponse,
    PredictionResponse,
    SafetyFlag,
    TaskPrediction,
)
from src.data.augmentation import get_val_transforms
from src.data.preprocessing import FundusPreprocessor, PreprocessingConfig
from src.models.architecture import OphthalmoGuardModel
from src.models.explainability import ExplainabilityEngine
from src.utils.config_loader import inference_settings, load_yaml_config
from src.utils.inference import decode_task_prediction, task_class_names
from src.utils.logging import setup_logging

setup_logging(
    level=os.getenv("LOG_LEVEL", "INFO"),
    json_format=os.getenv("LOG_JSON", "false").lower() in ("1", "true", "yes"),
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path("static")
EXPLANATIONS_DIR = STATIC_DIR / "explanations"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)

# Global model instances
model: Optional[OphthalmoGuardModel] = None
explainability_engine: Optional[ExplainabilityEngine] = None
preprocessor: Optional[FundusPreprocessor] = None
transform = None
trained_tasks: List[str] = ["dr"]
checkpoint_loaded: bool = False
class_names: dict[str, list[str]] = {}
inference_image_size: int = 320
clinical_disclaimer: str = ""
model_backbone: str = "efficientnet_b0"
device = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_CONFIG_PATH = os.getenv("OPTIGUARD_CONFIG", "configs/train_config.yaml")


def _load_checkpoint(path: Path) -> dict:
    """Load a checkpoint with PyTorch version compatibility."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def _parse_trained_tasks(raw: str) -> List[str]:
    return [task.strip() for task in raw.split(",") if task.strip()]


def _extract_state_dict(checkpoint: dict) -> dict:
    state_dict = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain a state_dict")

    if any(key.startswith("model.") for key in state_dict):
        return {key.replace("model.", "", 1): value for key, value in state_dict.items()}
    return state_dict


def _trained_tasks_from_checkpoint(checkpoint: dict) -> List[str]:
    hyper = checkpoint.get("hyper_parameters") or {}
    if isinstance(hyper, dict):
        if hyper.get("active_tasks"):
            return list(hyper["active_tasks"])
        config = hyper.get("config") or {}
        if isinstance(config, dict) and config.get("active_tasks"):
            return list(config["active_tasks"])
    state_dict = checkpoint.get("state_dict")
    if isinstance(state_dict, dict):
        from_heads = {
            parts[2]
            for key in state_dict
            if key.startswith("model.heads.")
            for parts in [key.split(".")]
            if len(parts) > 2
        }
        if from_heads:
            return sorted(from_heads)
    return _parse_trained_tasks(os.getenv("OPTIGUARD_TRAINED_TASKS", "dr,glaucoma,cataract"))


def _model_settings_from_checkpoint(checkpoint: dict) -> dict:
    hyper = checkpoint.get("hyper_parameters") or {}
    config = hyper.get("config") if isinstance(hyper, dict) else {}
    if not isinstance(config, dict):
        config = {}
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {}) if isinstance(config, dict) else {}
    infer_cfg = config.get("inference", {}) if isinstance(config, dict) else {}
    image_size = infer_cfg.get("image_size") or data_cfg.get("crop_size", 320)
    return {
        "backbone_name": model_cfg.get("backbone", "efficientnet_b0"),
        "num_classes": model_cfg.get(
            "num_classes",
            {"dr": 2, "glaucoma": 2, "cataract": 2},
        ),
        "image_size": int(image_size),
    }


def _build_class_name_map(num_classes: dict[str, int]) -> dict[str, list[str]]:
    return {task: task_class_names(task, int(n_classes)) for task, n_classes in num_classes.items()}


def load_model(model_path: Optional[str] = None):
    """Load model from checkpoint."""
    global model, explainability_engine, preprocessor, transform, trained_tasks
    global checkpoint_loaded, class_names, inference_image_size, clinical_disclaimer, model_backbone

    logger.info("Loading model on device: %s", device)
    use_pretrained = _env_flag("OPTIGUARD_PRETRAINED", default=True)

    yaml_config = load_yaml_config(DEFAULT_CONFIG_PATH)
    infer = inference_settings(yaml_config)
    inference_image_size = infer["image_size"]
    clinical_disclaimer = infer["disclaimer"]

    model_cfg = yaml_config.get("model", {})
    backbone_name = model_cfg.get("backbone", "efficientnet_b0")
    num_classes = model_cfg.get(
        "num_classes",
        {"dr": 2, "glaucoma": 2, "cataract": 2},
    )
    trained_tasks = _parse_trained_tasks(
        os.getenv("OPTIGUARD_TRAINED_TASKS", "dr,glaucoma,cataract")
    )
    checkpoint_loaded = False

    model = OphthalmoGuardModel(
        backbone_name=backbone_name,
        pretrained=use_pretrained,
        num_classes=num_classes,
    )

    if model_path:
        checkpoint_path = Path(model_path)
        if checkpoint_path.is_file():
            try:
                checkpoint = _load_checkpoint(checkpoint_path)
                settings = _model_settings_from_checkpoint(checkpoint)
                backbone_name = settings["backbone_name"]
                num_classes = settings["num_classes"]
                model = OphthalmoGuardModel(
                    backbone_name=backbone_name,
                    pretrained=False,
                    num_classes=num_classes,
                )
                state_dict = _extract_state_dict(checkpoint)
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                if missing:
                    logger.warning("Missing keys when loading checkpoint: %s", missing[:5])
                if unexpected:
                    logger.warning("Unexpected keys when loading checkpoint: %s", unexpected[:5])
                trained_tasks = _trained_tasks_from_checkpoint(checkpoint)
                inference_image_size = int(settings.get("image_size", inference_image_size))
                checkpoint_loaded = True
                logger.info("Loaded weights from %s (tasks=%s)", checkpoint_path, trained_tasks)
            except Exception as exc:
                logger.error("Failed to load checkpoint %s: %s", checkpoint_path, exc)
        else:
            logger.warning(
                "MODEL_PATH %s not found — using backbone initialization only", model_path
            )
    else:
        logger.warning("No MODEL_PATH set — using backbone initialization only")

    model_backbone = backbone_name
    class_names = _build_class_name_map(num_classes)
    model = model.to(device).eval()
    explainability_engine = ExplainabilityEngine(
        model,
        device=device,
        class_names=class_names,
    )
    preprocessor = FundusPreprocessor(
        PreprocessingConfig(
            image_size=max(inference_image_size, 352),
            crop_size=inference_image_size,
        )
    )
    transform = get_val_transforms(image_size=inference_image_size)
    logger.info(
        "Model ready (checkpoint_loaded=%s, trained_tasks=%s, input_size=%s)",
        checkpoint_loaded,
        trained_tasks,
        inference_image_size,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    model_path = os.getenv("MODEL_PATH", "models/checkpoints/best.ckpt")
    if not model_path.strip():
        load_model(None)
    else:
        load_model(model_path)
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="OptiGuard AI",
    description="Multi-task fundus screening with explainable AI (research / decision-support)",
    version=APP_VERSION,
    lifespan=lifespan,
    contact={"name": "OptiGuard Team"},
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
)

_cors_raw = os.getenv("CORS_ORIGINS", "*")
_allow_origins = (
    ["*"]
    if _cors_raw.strip() == "*"
    else [origin.strip() for origin in _cors_raw.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """Service metadata and navigation links."""
    return {
        "name": "OptiGuard AI",
        "version": APP_VERSION,
        "description": "Fundus screening API for DR, glaucoma, and cataract tasks",
        "links": {
            "health": "/health",
            "docs": "/docs",
            "predict": "/predict",
            "demo": "/demo",
            "model_info": "/model-info",
        },
        "disclaimer": clinical_disclaimer,
    }


@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """Browser upload demo (research use only)."""
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Demo UI not found (static/index.html)")
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Check API health and model status."""
    return HealthCheckResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        checkpoint_loaded=checkpoint_loaded,
        trained_tasks=trained_tasks,
        version=APP_VERSION,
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

    Returns predictions for diabetic retinopathy, glaucoma, and cataracts
    with confidence scores and clinical recommendations.
    """
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    start_time = time.time()
    logger.info("[%s] Processing prediction request", request_id)

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = np.array(image)

        quality_result = preprocessor.check_quality(image_np)
        processed = preprocessor.process(image_np)
        transformed = transform(image=processed)
        input_tensor = transformed["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)

        predictions = {}
        safety_flags = []

        for task in ["dr", "glaucoma", "cataract"]:
            if task not in trained_tasks:
                safety_flags.append(
                    SafetyFlag(
                        type="TASK_NOT_TRAINED",
                        message=f"{task} head was not trained; prediction is not clinically valid",
                        severity="warning",
                    )
                )
                continue

            logits = outputs[task]
            names = class_names.get(task, task_class_names(task, logits.shape[-1]))
            pred_class, confidence, prob_list = decode_task_prediction(logits, task, names)

            predictions[task] = TaskPrediction(
                task=task,
                predicted_class=pred_class,
                class_name=names[pred_class],
                confidence=confidence,
                probabilities=prob_list,
            )

            if confidence < 0.7:
                safety_flags.append(
                    SafetyFlag(
                        type="LOW_CONFIDENCE",
                        message=f"Low confidence for {task}: {confidence:.1%}",
                        severity="warning",
                    )
                )

        dr_pred = predictions.get("dr")
        glaucoma_pred = predictions.get("glaucoma")
        dr_severity = dr_pred.predicted_class if dr_pred else 0
        glaucoma_risk = glaucoma_pred.predicted_class if glaucoma_pred else 0
        dr_multigrade = bool(model.num_classes.get("dr", 2) > 2)

        if glaucoma_risk == 1:
            recommended_action = "specialist_referral_glaucoma_workup"
        elif dr_multigrade and dr_severity >= 3:
            recommended_action = "urgent_specialist_referral"
        elif dr_multigrade and dr_severity == 2:
            recommended_action = "specialist_referral_3_months"
        elif dr_severity >= 1:
            recommended_action = "follow_up_screening"
        else:
            recommended_action = "routine_screening"

        if not quality_result["is_acceptable"]:
            safety_flags.append(
                SafetyFlag(
                    type="POOR_IMAGE_QUALITY",
                    message="Image quality may affect prediction accuracy",
                    severity="warning",
                )
            )

        attention_regions = None
        clinical_notes = None
        explanation_url = None

        if include_explanation:
            try:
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
                    for r in explanation.attention_regions[:5]
                ]

                clinical_notes = explanation.clinical_notes

                explanation_filename = f"{request_id}_explanation.png"
                explanation_path = EXPLANATIONS_DIR / explanation_filename
                explainability_engine.save_explanation(
                    explanation,
                    explanation_path,
                    include_original=True,
                    original_image=processed,
                )

                explanation_url = f"/static/explanations/{explanation_filename}"

            except Exception as exc:
                logger.error("[%s] Explanation generation failed: %s", request_id, exc)
                safety_flags.append(
                    SafetyFlag(
                        type="EXPLANATION_FAILED",
                        message="Could not generate visual explanation",
                        severity="info",
                    )
                )

        elapsed = time.time() - start_time
        logger.info("[%s] Completed in %.2fs", request_id, elapsed)

        return PredictionResponse(
            request_id=request_id,
            timestamp=datetime.utcnow(),
            image_quality_score=quality_result["quality_score"],
            predictions=predictions,
            trained_tasks=trained_tasks,
            checkpoint_loaded=checkpoint_loaded,
            attention_regions=attention_regions,
            clinical_notes=clinical_notes,
            explanation_image_url=explanation_url,
            safety_flags=safety_flags,
            recommended_action=recommended_action,
            disclaimer=clinical_disclaimer,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[%s] Prediction failed: %s", request_id, exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/explanation/{request_id}")
async def get_explanation(request_id: str):
    """Get explanation image for a previous prediction."""
    explanation_path = EXPLANATIONS_DIR / f"{request_id}_explanation.png"

    if not explanation_path.exists():
        raise HTTPException(status_code=404, detail="Explanation not found")

    return FileResponse(explanation_path, media_type="image/png")


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "name": "OptiGuard AI",
        "version": APP_VERSION,
        "backbone": model_backbone,
        "tasks": list(class_names.keys()),
        "trained_tasks": trained_tasks,
        "checkpoint_loaded": checkpoint_loaded,
        "class_names": class_names,
        "input_size": inference_image_size,
        "disclaimer": clinical_disclaimer,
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
