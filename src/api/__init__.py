"""
OphthalmoGuard AI - API Module
"""
from src.api.main import app
from src.api.schemas import PredictionRequest, PredictionResponse

__all__ = ["app", "PredictionRequest", "PredictionResponse"]
