# Copyright (c) 2021, yolort team. All rights reserved.

import json

import pytest
import torch
from yolort.data.data_module import DetectionDataModule
from yolort.data.metrics import matched_iou
from yolort.trainer import DefaultTask


def test_validation_iou():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    target = {"boxes": boxes, "labels": torch.tensor([0, 1])}
    swapped = {key: value.flip(0) for key, value in target.items()}
    assert matched_iou(target, swapped).item() == 1.0
    assert matched_iou(target, dict(swapped, labels=target["labels"])).item() == 0.0
    single = {key: value[:1] for key, value in target.items()}
    duplicate = {key: torch.cat([value, value]) for key, value in single.items()}
    assert matched_iou(single, duplicate).item() == 0.5
    assert matched_iou(target, single).item() == 0.5
    empty = {key: value[:0] for key, value in target.items()}
    assert matched_iou(empty, target).item() == 0
    assert matched_iou(target, empty).item() == 0
    assert matched_iou(empty, empty).item() == 0


def test_training_step():
    samples = [
        (
            torch.rand(3, 32, 64),
            {"boxes": torch.tensor([[2.0, 4.0, 24.0, 30.0]]), "labels": torch.tensor([1])},
        ),
        (torch.rand(3, 64, 32), {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)}),
    ]
    data = DetectionDataModule(samples, samples, samples, batch_size=2)
    model = DefaultTask(arch="yolov5n", size=(64, 64), num_classes=2)
    optimizer = model.configure_optimizers()
    param = next(model.parameters())
    before = param.detach().clone()
    loss = model.training_step(next(iter(data.train_dataloader())))
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, param)
    model.eval()
    outputs = [model.validation_step(batch) for batch in data.val_dataloader()]
    assert torch.isfinite(model.validation_epoch_end(outputs)["avg_val_iou"])
    with pytest.raises(ValueError, match="at least one batch"):
        model.validation_epoch_end([])
    with pytest.raises(ValueError, match="annotation_path"):
        model.test_step(next(iter(data.test_dataloader())))


def test_coco_metrics_and_reset(tmp_path):
    pytest.importorskip("pycocotools")
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "height": 64, "width": 64}],
                "categories": [{"id": 7, "name": "sample"}],
                "annotations": [
                    {
                        "image_id": 1,
                        "id": 1,
                        "category_id": 7,
                        "bbox": [1, 2, 10, 10],
                        "area": 100,
                        "iscrowd": 0,
                    }
                ],
            }
        )
    )
    task = DefaultTask(arch="yolov5n", size=(64, 64), annotation_path=path, score_thresh=1.0).eval()
    targets = [{"image_id": torch.tensor([1])}]
    task.test_step(([torch.zeros(3, 64, 64)], targets))
    assert task.test_epoch_end()["AP"] == 0
    task.evaluator.reset()
    preds = [
        {
            "boxes": torch.tensor([[1.0, 2.0, 11.0, 12.0]]),
            "scores": torch.ones(1),
            "labels": torch.tensor([0]),
        }
    ]
    assert task.evaluator(preds, targets)["AP"] == pytest.approx(100)
    assert task.test_epoch_end()["AP"] == pytest.approx(100)
