# Copyright (c) 2021, yolort team. All rights reserved.

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import yolort.models as models
from torch import nn, Tensor
from yolort.data.metrics import matched_iou


__all__ = ["DefaultTask"]


class DefaultTask(nn.Module):
    """
    PyTorch training and evaluation steps for a YOLOv5 model.
    The caller controls train/eval mode, gradient updates and logging.

    Args:
        arch (string): YOLOv5 model architecture. Default: 'yolov5s'
        version (str): model released by the upstream YOLOv5. Possible values
            are ['r6.0']. Default: 'r6.0'.
        lr (float): The initial learning rate
        annotation_path (Optional[Union[str, Path]]): Path of the COCO annotation file
            Default: None.
        momentum (float): SGD momentum. Default: 0.9.
        weight_decay (float): SGD weight decay. Default: 5e-4.
    """

    def __init__(
        self,
        arch: str = "yolov5s",
        version: str = "r6.0",
        lr: float = 0.01,
        annotation_path: Optional[Union[str, Path]] = None,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        **kwargs: Any,
    ) -> None:

        super().__init__()

        self.model = models.__dict__[arch](upstream_version=version, **kwargs)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

        # evaluators for validation datasets
        self.evaluator = None
        if annotation_path is not None:
            from yolort.data.coco_eval import COCOEvaluator

            self.evaluator = COCOEvaluator(annotation_path, iou_type="bbox")

    def forward(
        self,
        inputs: List[Tensor],
        targets: Optional[List[Dict[str, Tensor]]] = None,
    ) -> Union[Dict[str, Tensor], List[Dict[str, Tensor]]]:
        return self.model(inputs, targets)

    def _prepare_batch(self, batch):
        images, targets = batch
        device = next(self.parameters()).device
        images = [image.to(device) for image in images]
        targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
        return images, targets

    def training_step(self, batch, batch_idx=0):
        """Return the total loss for backward()."""
        return sum(self(*self._prepare_batch(batch)).values())

    @torch.no_grad()
    def validation_step(self, batch, batch_idx=0):
        images, targets = self._prepare_batch(batch)
        preds = self.model(images)
        iou = torch.stack([matched_iou(t, o) for t, o in zip(targets, preds)]).mean()
        return {"val_iou": iou, "batch_size": len(images)}

    def validation_epoch_end(self, outs):
        if not outs:
            raise ValueError("Validation requires at least one batch")
        total = sum(out["val_iou"] * out["batch_size"] for out in outs)
        return {"avg_val_iou": total / sum(out["batch_size"] for out in outs)}

    @torch.no_grad()
    def test_step(self, batch, batch_idx=0):
        if self.evaluator is None:
            raise ValueError("Pass annotation_path to DefaultTask for COCO evaluation")
        images, targets = self._prepare_batch(batch)
        preds = self.model(images)
        self.evaluator.update(preds, targets)

    def test_epoch_end(self, outputs=None):
        if self.evaluator is None:
            raise ValueError("Pass annotation_path to DefaultTask for COCO evaluation")
        return self.evaluator.compute()

    def configure_optimizers(self):
        return torch.optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
        )

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = argparse.ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument("--arch", default="yolov5s", help="model architecture")
        parser.add_argument(
            "--pretrained",
            action="store_true",
            help="Use pre-trained models from the modelzoo",
        )
        parser.add_argument(
            "--lr",
            default=0.01,
            type=float,
            help="initial learning rate, 0.01 is the default value for training "
            "on 8 gpus and 2 images_per_gpu",
        )
        parser.add_argument("--momentum", default=0.9, type=float, metavar="M", help="momentum")
        parser.add_argument(
            "--weight-decay",
            default=5e-4,
            type=float,
            metavar="W",
            help="weight decay (default: 5e-4)",
        )
        return parser
