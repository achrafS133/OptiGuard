"""Model forward-pass tests."""

import torch

from src.models.architecture import OphthalmoGuardModel
from src.models.losses import MultiTaskLoss


def test_model_forward_multitask():
    model = OphthalmoGuardModel(pretrained=False)
    model.eval()
    batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        outputs = model(batch)
    assert outputs["dr"].shape == (2, 5)
    assert outputs["glaucoma"].shape[0] == 2
    assert outputs["cataract"].shape == (2, 4)


def test_multitask_loss_masks_inactive_tasks():
    model = OphthalmoGuardModel(pretrained=False)
    criterion = MultiTaskLoss(active_tasks=["dr"])
    batch = torch.randn(2, 3, 224, 224)
    outputs = model(batch)
    labels = {"dr": torch.tensor([1, 2])}
    loss, task_losses = criterion(outputs, labels)
    assert loss.ndim == 0
    assert set(task_losses.keys()) == {"dr"}
