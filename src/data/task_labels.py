"""Label-task detection and configuration helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

DR_COLUMNS = ("dr_grade", "diagnosis")
GLAUCOMA_COLUMNS = ("glaucoma",)
CATARACT_COLUMNS = ("cataract",)

ALL_TASKS = ("dr", "glaucoma", "cataract")


def detect_labeled_tasks(labels_path: Path) -> List[str]:
    """
    Infer which tasks have real label columns in a CSV.

    A task is considered labeled only when its column(s) exist in the header.
    Missing glaucoma/cataract columns are not treated as all-zero labels.
    """
    df = pd.read_csv(labels_path)
    tasks: List[str] = []

    if any(col in df.columns for col in DR_COLUMNS):
        tasks.append("dr")
    if any(col in df.columns for col in GLAUCOMA_COLUMNS):
        tasks.append("glaucoma")
    if any(col in df.columns for col in CATARACT_COLUMNS):
        tasks.append("cataract")

    return tasks


def resolve_active_tasks(config: Dict[str, Any], train_labels: Path) -> List[str]:
    """Resolve enabled training tasks from config and label files."""
    tasks_cfg = config.get("tasks", {})
    mode = str(tasks_cfg.get("mode", "auto")).lower()

    if mode == "dr_only":
        return ["dr"]
    if mode == "multi":
        enabled = tasks_cfg.get("enabled") or list(ALL_TASKS)
        return [t for t in enabled if t in ALL_TASKS]

    enabled = tasks_cfg.get("enabled") or []
    if enabled:
        return [t for t in enabled if t in ALL_TASKS]

    detected = detect_labeled_tasks(train_labels)
    return detected or ["dr"]


def normalize_task_weights(
    task_weights: Dict[str, float],
    active_tasks: List[str],
) -> Dict[str, float]:
    """Renormalize task weights over active tasks only."""
    active = [task for task in active_tasks if task in task_weights]
    if not active:
        return {}
    total = sum(task_weights[task] for task in active)
    if total <= 0:
        even = 1.0 / len(active)
        return {task: even for task in active}
    return {task: task_weights[task] / total for task in active}
