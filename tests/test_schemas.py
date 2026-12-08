"""Pydantic schema validation tests."""

from src.api.schemas import HealthCheckResponse, TaskPrediction


def test_health_defaults():
    health = HealthCheckResponse()
    assert health.status == "healthy"
    assert health.version == "0.3.0"


def test_task_prediction_bounds():
    pred = TaskPrediction(
        task="dr",
        predicted_class=0,
        class_name="No DR",
        confidence=0.95,
        probabilities=[0.95, 0.01, 0.01, 0.02, 0.01],
    )
    assert pred.confidence == 0.95
