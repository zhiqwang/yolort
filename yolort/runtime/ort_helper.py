# Copyright (c) 2022, yolort team. All rights reserved.

from typing import Optional, Tuple

import onnx

import torch
from torch import nn
from yolort.models import YOLO, YOLOv5
from yolort.models.transform import YOLOTransform
from yolort.relay import FakeYOLO
from yolort.relay.head_helper import BatchedYOLO
from yolort.relay.onnx_letterbox import add_letterbox
from yolort.relay.onnx_utils import export_graph, simplify_onnx
from yolort.v5 import load_yolov5_model


def export_onnx(
    onnx_path: str,
    *,
    checkpoint_path: Optional[str] = None,
    model: Optional[nn.Module] = None,
    size: Tuple[int, int] = (640, 640),
    size_divisible: Optional[int] = None,
    score_thresh: float = 0.25,
    nms_thresh: float = 0.45,
    version: str = "r6.0",
    skip_preprocess: bool = False,
    opset_version: int = 18,
    batch_size: int = 1,
    vanilla: bool = False,
    simplify: bool = False,
) -> None:
    """
    Export to ONNX models that can be used for ONNX Runtime inferencing.

    Args:
        onnx_path (string): The path to the ONNX graph to be exported.
        checkpoint_path (string, optional): Path of the custom trained YOLOv5 checkpoint.
            Default: None
        model (nn.Module): The defined PyTorch module to be exported. Default: None
        size: (Tuple[int, int]): the minimum and maximum size of the image to be rescaled.
            Default: (640, 640)
        size_divisible (int, optional): Defaults to the checkpoint's largest stride.
        score_thresh (float): Score threshold used for postprocessing the detections.
            Default: 0.25
        nms_thresh (float): NMS threshold used for postprocessing the detections. Default: 0.45
        version (string): Upstream YOLOv5 version. Default: 'r6.0'
        skip_preprocess (bool): Export a dynamic NCHW input. Scores and labels have
            shape [batch, limit] and boxes [batch, limit, 4]. Padding has label -1.
        opset_version (int): Opset version for exporting ONNX models. Default: 18
        batch_size (int): Only used for models that include pre-processing, you need to specify
            the batch sizes and ensure that the number of input images is the same as the batches
            when inferring if you want to export multiple batches ONNX models. Default: 1
        vanilla (bool, optional): Whether to export a vanilla ONNX models. Default to False
        simplify (bool, optional): Whether to simplify the exported ONNX. Default to False
    """

    if vanilla:
        onnx_builder = VanillaONNXBuilder(
            checkpoint_path=checkpoint_path,
            score_thresh=score_thresh,
            iou_thresh=nms_thresh,
            opset_version=opset_version,
        )
    else:
        onnx_builder = ONNXBuilder(
            checkpoint_path=checkpoint_path,
            model=model,
            size=size,
            size_divisible=size_divisible,
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            version=version,
            skip_preprocess=skip_preprocess,
            opset_version=opset_version,
            batch_size=batch_size,
        )

    onnx_builder.to_onnx(onnx_path, simplify)


class ONNXBuilder:
    """
    YOLOv5 wrapper for exporting ONNX models.

    Args:
        checkpoint_path (string): Path of the custom trained YOLOv5 checkpoint.
        model (nn.Module): The defined PyTorch module to be exported. Default: None
        size: (Tuple[int, int]): the minimum and maximum size of the image to be rescaled.
            Default: (640, 640)
        size_divisible (int, optional): Defaults to the checkpoint's largest stride.
        score_thresh (float): Score threshold used for postprocessing the detections.
            Default: 0.25
        nms_thresh (float): NMS threshold used for postprocessing the detections. Default: 0.45
        version (string): Upstream YOLOv5 version. Default: 'r6.0'
        skip_preprocess (bool): Skip the preprocessing transformation when exporting the ONNX
            models. Default: False
        opset_version (int): Opset version for exporting ONNX models. Default: 18
        batch_size (int): Only used for models that include pre-processing, you need to specify
            the batch sizes and ensure that the number of input images is the same as the batches
            when inferring if you want to export multiple batches ONNX models. Default: 1
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        model: Optional[nn.Module] = None,
        size: Tuple[int, int] = (640, 640),
        size_divisible: Optional[int] = None,
        score_thresh: float = 0.25,
        nms_thresh: float = 0.45,
        version: str = "r6.0",
        skip_preprocess: bool = False,
        opset_version: int = 18,
        batch_size: int = 1,
    ) -> None:

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if model is None:
            if checkpoint_path is None:
                raise ValueError("Provide a model or a checkpoint_path")
            model = YOLO.load_from_yolov5(
                checkpoint_path, score_thresh=score_thresh, nms_thresh=nms_thresh, version=version
            )

        self._opset_version = opset_version
        self.transform = None
        if isinstance(model, YOLOv5):
            if not skip_preprocess:
                self.transform = model.transform
            model = model.model
        self.model = BatchedYOLO(model) if isinstance(model, YOLO) else model
        self.stride = max(self.model.anchor_generator.strides)
        if skip_preprocess:
            self.input_names = ["images"]
            self.output_names = ["scores", "labels", "boxes"]
        else:
            if self.transform is None:
                stride = self.stride if size_divisible is None else size_divisible
                self.transform = YOLOTransform(*size, size_divisible=stride)
            suffixes = [""] if batch_size == 1 else [str(i + 1) for i in range(batch_size)]
            self.input_names = [f"image{i}" for i in suffixes]
            self.output_names = [f"{key}{i}" for i in suffixes for key in ("score", "label", "box")]

    @torch.no_grad()
    def to_onnx(self, onnx_path: str, simplify: bool = False, **kwargs):
        """Export the dynamic detector, optionally wrapping it in a letterbox graph."""
        graph = export_graph(
            self.model, ["scores", "labels", "boxes"], self._opset_version, stride=self.stride, **kwargs
        )
        if self.transform is not None:
            add_letterbox(graph, self.transform, self.input_names, self.output_names)
        onnx.checker.check_model(graph)
        onnx.save(simplify_onnx(graph) if simplify else graph, onnx_path)


class VanillaONNXBuilder:
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        iou_thresh: float = 0.45,
        score_thresh: float = 0.35,
        detections_per_img: int = 100,
        opset_version: int = 18,
        enable_dynamic: bool = True,
    ):
        super().__init__()
        self._checkpoint_path = checkpoint_path
        self._opset_version = opset_version

        self.model = self._build_model(iou_thresh, score_thresh, detections_per_img)
        self.enable_dynamic = enable_dynamic

    def _build_model(self, iou_thresh, score_thresh, detections_per_img):
        yolo_stem = load_yolov5_model(self._checkpoint_path)
        model = FakeYOLO(
            yolo_stem,
            iou_thresh=iou_thresh,
            score_thresh=score_thresh,
            detections_per_img=detections_per_img,
        )
        model = model.eval()
        return model

    @torch.no_grad()
    def to_onnx(self, onnx_path: str, simplify: bool = False, **kwargs):
        graph = export_graph(
            self.model,
            ["outputs"],
            self._opset_version,
            sample=torch.zeros(1, 3, 640, 640),
            dynamic_batch=self.enable_dynamic,
            **kwargs,
        )
        onnx.checker.check_model(graph)
        onnx.save(simplify_onnx(graph) if simplify else graph, onnx_path)
