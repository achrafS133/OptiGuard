"""Load YAML configuration shared by training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from src.utils.paths import resolve_from_root


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    config_path = resolve_from_root(path)
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def inference_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    data_cfg = config.get("data", {})
    inference_cfg = config.get("inference", {})
    image_size = int(inference_cfg.get("image_size", data_cfg.get("crop_size", 320)))
    disclaimer = inference_cfg.get(
        "disclaimer",
        "Research prototype only — not a medical device.",
    )
    return {"image_size": image_size, "disclaimer": str(disclaimer).strip()}
