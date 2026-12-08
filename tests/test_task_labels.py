"""Task label detection tests."""

from pathlib import Path

import pandas as pd

from src.data.task_labels import detect_labeled_tasks, resolve_active_tasks


def test_detect_dr_only_labels(tmp_path: Path):
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"image_id": ["a"], "dr_grade": [2]}).to_csv(labels, index=False)
    assert detect_labeled_tasks(labels) == ["dr"]


def test_resolve_dr_only_mode(tmp_path: Path):
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"image_id": ["a"], "dr_grade": [2], "glaucoma": [0]}).to_csv(labels, index=False)
    config = {"tasks": {"mode": "dr_only"}}
    assert resolve_active_tasks(config, labels) == ["dr"]
