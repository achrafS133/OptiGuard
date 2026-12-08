"""OptiGuard AI — HTTP API package."""

from src.api.schemas import PredictionRequest, PredictionResponse

__all__ = ["app", "PredictionRequest", "PredictionResponse"]


def __getattr__(name: str):
    if name == "app":
        from src.api.main import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
