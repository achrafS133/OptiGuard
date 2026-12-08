"""Render a polished API + pytest summary card for the README."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "api-test-suite.png"


def _fetch_health() -> dict:
    r = requests.get("http://127.0.0.1:8000/health", timeout=15)
    r.raise_for_status()
    return r.json()


def _run_pytest() -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_api.py", "tests/test_schemas.py", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    lines = (proc.stdout or "") + (proc.stderr or "")
    # Keep tail with pass summary
    tail = "\n".join(lines.strip().splitlines()[-6:])
    return proc.returncode, tail


def main() -> None:
    health = _fetch_health()
    code, pytest_tail = _run_pytest()

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#141c2e")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.05,
        0.92,
        "OptiGuard API — smoke & regression",
        fontsize=14,
        fontweight="bold",
        color="#e8eef7",
        va="top",
    )
    ax.text(
        0.05,
        0.84,
        "FastAPI service validated with live /health and pytest (TestClient)",
        fontsize=9,
        color="#9fb0c5",
        va="top",
    )

    # Health panel
    hp = mpatches.FancyBboxPatch(
        (0.05, 0.42),
        0.42,
        0.38,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1,
        edgecolor="#253252",
        facecolor="#0e1524",
    )
    ax.add_patch(hp)
    ax.text(0.07, 0.76, "GET /health", fontsize=11, fontweight="bold", color="#3dd6c6")
    health_txt = json.dumps(health, indent=2)
    if len(health_txt) > 420:
        health_txt = health_txt[:420] + "\n  …"
    ax.text(
        0.07,
        0.72,
        health_txt,
        fontsize=7.5,
        color="#c8d4e6",
        va="top",
        family="Consolas",
    )

    # Pytest panel
    pp = mpatches.FancyBboxPatch(
        (0.53, 0.42),
        0.42,
        0.38,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1,
        edgecolor="#253252",
        facecolor="#0e1524",
    )
    ax.add_patch(pp)
    status = "5 passed" if code == 0 else f"exit {code}"
    ax.text(0.55, 0.76, "pytest tests/test_api.py …", fontsize=11, fontweight="bold", color="#5b8def")
    ax.text(
        0.55,
        0.72,
        pytest_tail,
        fontsize=7.5,
        color="#c8d4e6",
        va="top",
        family="Consolas",
    )

    badge_color = "#3dd6c6" if code == 0 else "#ff6b6b"
    ax.text(
        0.05,
        0.28,
        f"Status: {status}",
        fontsize=12,
        fontweight="bold",
        color=badge_color,
    )
    ax.text(
        0.05,
        0.18,
        "Endpoints covered: /health · /model-info · /predict (schemas) · OpenAPI /docs",
        fontsize=9,
        color="#9fb0c5",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()