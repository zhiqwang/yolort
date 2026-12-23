# Copyright (c) 2021, yolort team. All rights reserved.

from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple, Union

import onnx
import torch
from torch import nn, Tensor
from yolort.models import YOLO

from .logits_decoder import LogitsDecoder
from .onnx_utils import export_graph

__all__ = ["YOLOTRTInference"]


class YOLOTRTInference(nn.Module):
    """
    TensorRT deployment friendly wrapper for YOLO.

    Remove the ``torchvision::nms`` in this warpper, due to the fact that some third-party
    inference frameworks currently do not support this operator very well.

    Args:
        checkpoint_path (Union[str, Path]): Path of the trained YOLOv5 checkpoint.
        version (string): Upstream YOLOv5 version. Default: 'r6.0'
    """

    def __init__(self, checkpoint_path: Union[str, Path], version: str = "r6.0"):
        super().__init__()
        self.model = YOLO.load_from_yolov5(str(checkpoint_path), version=version)
        self.model.post_process = LogitsDecoder(self.model.anchor_generator.strides)
        self.num_classes = self.model.head.num_classes

    @torch.no_grad()
    def forward(self, inputs: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            inputs (Tensor): batched images, of shape [batch_size x 3 x H x W]
        """
        # Compute the detections
        outputs = self.model(inputs)

        return outputs

    @torch.no_grad()
    def to_onnx(
        self,
        file_path: Union[str, Path, BytesIO],
        input_sample: Optional[Tensor] = None,
        opset_version: int = 18,
        enable_dynamic: bool = True,
        **kwargs,
    ):
        """
        Saves the model in ONNX format.

        Args:
            file_path (Union[str, Path, BytesIO]): ONNX output path or buffer.
            input_sample (Tensor, Optional): A sample input for export. Default: None.
            opset_version (int): Opset version we export the model to the onnx submodule. Default: 18.
            enable_dynamic (bool): Whether to specify axes of tensors as dynamic. Default: True.
            **kwargs: Will be passed to torch.onnx.export function.
        """
        if input_sample is None and not enable_dynamic:
            input_sample = next(self.parameters()).new_zeros((1, 3, 640, 640))

        stride = max(self.model.anchor_generator.strides) if enable_dynamic else None
        graph = export_graph(
            self.model, ["boxes", "scores"], opset_version, sample=input_sample, stride=stride, **kwargs
        )
        onnx.save(graph, file_path)
