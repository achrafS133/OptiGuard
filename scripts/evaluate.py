"""
Evaluate a trained OptiGuard checkpoint on the held-out test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.augmentation import get_val_transforms
from src.data.dataset import FundusDataset, collate_multi_task
from src.data.preprocessing import FundusPreprocessor, PreprocessingConfig
from src.data.task_labels import detect_labeled_tasks, resolve_active_tasks
from src.models.architecture import OphthalmoGuardModel
from src.utils.config_loader import load_yaml_config
from src.utils.paths import project_root, resolve_from_root


def load_lightning_model(checkpoint_path: Path, config: dict, device: str) -> OphthalmoGuardModel:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = config.get("model", {})
    model = OphthalmoGuardModel(
        backbone_name=model_cfg.get("backbone", "efficientnet_b0"),
        pretrained=False,
        num_classes=model_cfg.get("num_classes", {"dr": 2, "glaucoma": 2, "cataract": 2}),
        dropout=model_cfg.get("dropout", 0.3),
        use_attention_pooling=model_cfg.get("use_attention_pooling", True),
    )
    state = checkpoint.get("state_dict", checkpoint)
    state = {k.replace("model.", "", 1): v for k, v in state.items() if k.startswith("model.")}
    if not state:
        state = checkpoint.get("state_dict", {})
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def collect_predictions(
    model: OphthalmoGuardModel,
    loader: DataLoader,
    tasks: list[str],
    device: str,
) -> dict[str, dict[str, list]]:
    store: dict[str, dict[str, list]] = {
        task: {"y_true": [], "y_pred": [], "y_score": []} for task in tasks
    }
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            for task in tasks:
                if task not in labels:
                    continue
                logits = outputs[task]
                y_true = labels[task].cpu().numpy().tolist()
                if logits.dim() > 1 and logits.size(-1) == 1:
                    scores_t = torch.sigmoid(logits.view(-1))
                    y_pred = (scores_t > 0.5).long().cpu().numpy().tolist()
                    scores = scores_t.cpu().numpy().tolist()
                else:
                    probs = torch.softmax(logits, dim=-1)
                    y_pred = probs.argmax(dim=-1).cpu().numpy().tolist()
                    scores = (
                        probs[:, 1].cpu().numpy().tolist()
                        if probs.size(-1) == 2
                        else probs.max(dim=-1).values.cpu().numpy().tolist()
                    )
                store[task]["y_true"].extend(y_true)
                store[task]["y_pred"].extend(y_pred)
                store[task]["y_score"].extend(scores)
    return store


def metrics_for_task(task: str, y_true: list[int], y_pred: list[int], y_score: list[float]) -> dict:
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }
    if len(set(y_true)) > 1 and y_score:
        try:
            if max(y_true) > 1:
                result["macro_auc"] = float(
                    roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
                )
            else:
                result["auc"] = float(roc_auc_score(y_true, y_score))
                positives = sum(1 for label in y_true if int(label) >= 1)
                detected = sum(1 for t, p in zip(y_true, y_pred) if int(t) >= 1 and int(p) >= 1)
                result["sensitivity_referable"] = float(
                    detected / positives if positives else 0.0
                )
        except ValueError:
            pass
    return result


def write_report(metrics: dict, output_md: Path) -> None:
    lines = ["# OptiGuard evaluation report", ""]
    for task, task_metrics in metrics.items():
        lines.append(f"## Task: {task}")
        lines.append(f"- Accuracy: {task_metrics.get('accuracy', 0):.4f}")
        if "auc" in task_metrics:
            lines.append(f"- ROC-AUC (positive class): {task_metrics['auc']:.4f}")
        if "sensitivity_referable" in task_metrics:
            lines.append(
                f"- Referable sensitivity (label>=1): {task_metrics['sensitivity_referable']:.4f}"
            )
        if "macro_auc" in task_metrics:
            lines.append(f"- Macro ROC-AUC: {task_metrics['macro_auc']:.4f}")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(task_metrics, indent=2)[:4000])
        lines.append("```")
        lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OptiGuard checkpoint")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--checkpoint", default="models/checkpoints/best.ckpt")
    parser.add_argument("--report", default="reports/evaluation.md")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    root = project_root()
    config = load_yaml_config(args.config)
    data_cfg = config.get("data", {})
    crop = int(data_cfg.get("crop_size", 320))
    prep_size = int(data_cfg.get("image_size", crop))
    test_labels = resolve_from_root(data_cfg.get("test_labels", "data/processed/test_labels.csv"))
    active_tasks = resolve_active_tasks(config, resolve_from_root(data_cfg.get("train_labels")))

    preprocessor = FundusPreprocessor(PreprocessingConfig(image_size=prep_size, crop_size=crop))
    dataset = FundusDataset(
        data_dir=resolve_from_root(data_cfg.get("test_path", "data/processed/test")),
        labels_file=test_labels,
        transform=get_val_transforms(crop),
        preprocessor=preprocessor,
        task="multi",
        active_tasks=active_tasks,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_multi_task,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = resolve_from_root(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_lightning_model(checkpoint_path, config, device)
    predictions = collect_predictions(model, loader, active_tasks, device)

    metrics = {}
    for task, values in predictions.items():
        if not values["y_true"]:
            continue
        metrics[task] = metrics_for_task(task, values["y_true"], values["y_pred"], values["y_score"])

    report_path = root / args.report
    write_report(metrics, report_path)
    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()