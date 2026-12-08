"""Dataset and collate tests."""

import pandas as pd
import pytest
import torch

from src.data.dataset import FundusDataset, collate_multi_task


def test_collate_dynamic_task_keys():
    batch = [
        (torch.zeros(3, 8, 8), {"dr": 1}),
        (torch.ones(3, 8, 8), {"dr": 2}),
    ]
    images, labels = collate_multi_task(batch)
    assert images.shape == (2, 3, 8, 8)
    assert torch.equal(labels["dr"], torch.tensor([1, 2]))


def test_dataset_active_tasks_without_glaucoma(tmp_path, monkeypatch):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "abc.png"
    img_path.write_bytes(b"not-a-real-png")

    labels = tmp_path / "labels.csv"
    pd.DataFrame({"image_id": ["abc"], "dr_grade": [2]}).to_csv(labels, index=False)

    monkeypatch.setattr(
        "src.data.dataset.cv2.imread",
        lambda path, flags=1: __import__("numpy").zeros((16, 16, 3), dtype="uint8"),
    )

    dataset = FundusDataset(
        data_dir=img_dir,
        labels_file=labels,
        transform=None,
        active_tasks=["dr"],
    )
    assert dataset.active_tasks == ["dr"]
    _image, label_dict = dataset[0]
    assert label_dict == {"dr": 2}
