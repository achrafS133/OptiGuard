"""Project path helpers."""

from pathlib import Path


def project_root() -> Path:
    """Repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def resolve_from_root(path: str | Path) -> Path:
    """Resolve a relative path from the repository root."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate
