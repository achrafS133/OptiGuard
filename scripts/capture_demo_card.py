"""Fallback demo card from live /predict when browser capture is unavailable."""
from __future__ import annotations

import base64
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "demo-inference.png"
IMG = ROOT / "data" / "processed" / "test" / "005b95c28852.png"


def main() -> None:
    with IMG.open("rb") as f:
        files = {"file": (IMG.name, f, "image/png")}
        r = requests.post(
            "http://127.0.0.1:8000/predict",
            params={"include_explanation": "false"},
            files=files,
            timeout=120,
        )
    r.raise_for_status()
    data = r.json()
    preds = data.get("predictions", {})

    fig = plt.figure(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor("#0b1220")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.08)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_txt = fig.add_subplot(gs[0, 1])
    for ax in (ax_img, ax_txt):
        ax.set_facecolor("#141c2e")
        ax.axis("off")

    raw = IMG.read_bytes()
    ax_img.imshow(plt.imread(IMG))
    ax_img.set_title("Fundus upload", color="#e8eef7", fontsize=11, fontweight="bold", pad=8)

    ax_txt.text(
        0.05,
        0.95,
        "OptiGuard AI — /predict",
        fontsize=13,
        fontweight="bold",
        color="#e8eef7",
        va="top",
    )
    ax_txt.text(
        0.05,
        0.86,
        "Multi-task screening (research demo)",
        fontsize=9,
        color="#9fb0c5",
        va="top",
    )

    y = 0.72
    for task, block in preds.items():
        label = block.get("label", block.get("predicted_class", "—"))
        conf = block.get("confidence", block.get("probability", None))
        prob_txt = ""
        if isinstance(conf, (int, float)):
            prob_txt = f"  ·  confidence {conf:.1%}"
        elif isinstance(block.get("probabilities"), dict):
            probs = block["probabilities"]
            top = max(probs.items(), key=lambda kv: kv[1])
            prob_txt = f"  ·  P({top[0]})={top[1]:.1%}"
        rect = mpatches.FancyBboxPatch(
            (0.04, y - 0.12),
            0.92,
            0.14,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            linewidth=1,
            edgecolor="#253252",
            facecolor="#0e1524",
            transform=ax_txt.transAxes,
        )
        ax_txt.add_patch(rect)
        ax_txt.text(
            0.07,
            y - 0.02,
            f"{task.upper()}: {label}{prob_txt}",
            fontsize=10,
            color="#3dd6c6",
            va="top",
            transform=ax_txt.transAxes,
        )
        y -= 0.18

    qc = data.get("quality") or data.get("image_quality")
    if qc:
        ax_txt.text(
            0.05,
            0.08,
            f"Quality: {qc}",
            fontsize=8,
            color="#9fb0c5",
            transform=ax_txt.transAxes,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Wrote {OUT} ({len(raw)} bytes source image)")


if __name__ == "__main__":
    main()