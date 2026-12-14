"""Shared inference helpers for API, explainability, and evaluation."""

from __future__ import annotations

from typing import List, Tuple

import torch


def task_class_names(task: str, num_classes: int, dr_referable_binary: bool = False) -> List[str]:
    """Human-readable class names aligned with training label space."""
    if task == "dr":
        if num_classes == 2 or dr_referable_binary:
            return ["No DR / normal", "Diabetes / DR signal"]
        return [
            "No DR",
            "Mild NPDR",
            "Moderate NPDR",
            "Severe NPDR",
            "Proliferative DR",
        ]
    if task == "glaucoma":
        return ["Normal", "Glaucoma"]
    if task == "cataract":
        if num_classes == 2:
            return ["Absent", "Cataract"]
        return ["None", "Mild", "Moderate", "Severe"]
    return [f"class_{i}" for i in range(num_classes)]


def decode_task_prediction(
    logits: torch.Tensor,
    task: str,
    class_names: List[str],
) -> Tuple[int, float, List[float]]:
    """
      Convert task logits to class index, confidence, and probability list.

    Uses softmax for all configured heads (including 2-class glaucoma).
    """
    if task == "glaucoma" and logits.dim() > 1 and logits.size(-1) == 1:
        prob_pos = torch.sigmoid(logits.view(-1))[0].item()
        pred_class = int(prob_pos > 0.5)
        confidence = prob_pos if pred_class == 1 else 1.0 - prob_pos
        return pred_class, float(confidence), [float(1.0 - prob_pos), float(prob_pos)]

    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    if logits.dim() > 1:
        probs = probs[0]
    pred_class = int(probs.argmax())
    confidence = float(probs[pred_class])
    prob_list = [float(p) for p in probs.tolist()]
    return pred_class, confidence, prob_list
