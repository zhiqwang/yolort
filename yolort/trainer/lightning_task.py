"""Keep the original import path for callers of the PyTorch training task."""

from yolort.data.metrics import matched_iou as _evaluate_iou

from .task import DefaultTask

__all__ = ["DefaultTask", "_evaluate_iou"]
