"""Public dataset metadata and label mappings."""

from __future__ import annotations

from typing import Any, Dict

ODIR_HF_DATASET = "bumbledeep/odir"
ODIR_LICENSE_NOTE = (
    "ODIR-5K-derived fundus images via Hugging Face (bumbledeep/odir). "
    "Original challenge data: https://odir2019.grand-challenge.org/dataset/"
)
APTOS_KAGGLE_SLUG = "aptos2019-blindness-detection"

# Single-label ODIR strings -> OptiGuard multi-task columns (binary presence).
ODIR_LABEL_TO_TASKS: Dict[str, Dict[str, int]] = {
    "normal": {"dr_grade": 0, "glaucoma": 0, "cataract": 0},
    "diabetes": {"dr_grade": 1, "glaucoma": 0, "cataract": 0},
    "glaucoma": {"dr_grade": 0, "glaucoma": 1, "cataract": 0},
    "cataract": {"dr_grade": 0, "glaucoma": 0, "cataract": 1},
    "age_related_macular_degeneration": {"dr_grade": 0, "glaucoma": 0, "cataract": 0},
    "hypertension": {"dr_grade": 0, "glaucoma": 0, "cataract": 0},
    "pathological_myopia": {"dr_grade": 0, "glaucoma": 0, "cataract": 0},
    "other_diseases_abnormalities": {"dr_grade": 0, "glaucoma": 0, "cataract": 0},
}


def normalize_odir_label(label: str) -> str:
    return (
        str(label)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def tasks_from_odir_label(label: str) -> Dict[str, int]:
    """Map one ODIR diagnostic keyword to task columns."""
    key = normalize_odir_label(label)
    if key not in ODIR_LABEL_TO_TASKS:
        return {"dr_grade": 0, "glaucoma": 0, "cataract": 0}
    return dict(ODIR_LABEL_TO_TASKS[key])


def default_manifest() -> Dict[str, Any]:
    """Provenance record written to data/manifest.json."""
    return {
        "version": 1,
        "sources": [],
        "notes": (
            "OptiGuard uses licensed public datasets only. "
            "Do not commit raw images or checkpoints to git."
        ),
    }
