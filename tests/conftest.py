"""Shared pytest fixtures."""

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client():
    """API test client with lightweight model initialization."""
    os.environ.setdefault("MODEL_PATH", "")
    os.environ.setdefault("OPTIGUARD_PRETRAINED", "false")
    os.environ.setdefault("OPTIGUARD_TRAINED_TASKS", "dr")
    from src.api.main import app

    with TestClient(app) as test_client:
        yield test_client
