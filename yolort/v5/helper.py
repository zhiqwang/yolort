# Copyright (c) 2021, yolort team. All rights reserved.
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import common
from .models.yolo import Detect, DetectionModel
from .utils import attempt_download
from .utils import activations

__all__ = ["add_yolov5_context", "load_yolov5_model", "get_yolov5_size"]


@contextlib.contextmanager
def add_yolov5_context():
    """
    Temporarily add yolov5 folder to `sys.path`. Adapted from
    https://github.com/fcakyon/yolov5-pip/blob/0d03de6/yolov5/utils/general.py#L739-L754

    torch.hub handles it in the same way:
    https://github.com/pytorch/pytorch/blob/d3e36fa/torch/hub.py#L387-L416
    """
    path_ultralytics_yolov5 = str(Path(__file__).parent.resolve())
    try:
        sys.path.insert(0, path_ultralytics_yolov5)
        yield
    finally:
        sys.path.remove(path_ultralytics_yolov5)


def get_yolov5_size(depth_multiple, width_multiple):
    if depth_multiple == 0.33 and width_multiple == 0.25:
        return "n"
    if depth_multiple == 0.33 and width_multiple == 0.5:
        return "s"
    if depth_multiple == 0.67 and width_multiple == 0.75:
        return "m"
    if depth_multiple == 1.0 and width_multiple == 1.0:
        return "l"
    if depth_multiple == 1.33 and width_multiple == 1.25:
        return "x"
    raise NotImplementedError(
        f"Currently does't support architecture with depth: {depth_multiple} "
        f"and {width_multiple}, fell free to create a ticket labeled enhancement to us"
    )


def _load_checkpoint(path):
    # PyTorch 2.6+ supports named globals for upstream modules saved as
    # models.*. Keep the restricted loader and scope the aliases to this load.
    if not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
        return torch.load(path, map_location="cpu")

    layers = [
        nn.Sequential,
        nn.ModuleList,
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.MaxPool2d,
        nn.Upsample,
        nn.SiLU,
        nn.Hardswish,
        nn.LeakyReLU,
        nn.Identity,
        Detect,
        DetectionModel,
        common.Conv,
        common.Bottleneck,
        common.BottleneckCSP,
        common.C3,
        common.Concat,
        common.Focus,
        common.SPP,
        common.SPPF,
        activations.SiLU,
        activations.Hardswish,
    ]
    aliases = [
        (layer, layer.__module__[len("yolort.v5.") :] + "." + layer.__name__)
        for layer in layers
        if layer.__module__.startswith("yolort.v5.")
    ]
    aliases.append((DetectionModel, "models.yolo.Model"))
    # Release checkpoints also contain NumPy arrays in their training metadata.
    metadata = [np.ndarray, np.dtype, np.core.multiarray._reconstruct]
    metadata.extend(type(np.dtype(dtype)) for dtype in (np.float32, np.float64, np.int64))
    with torch.serialization.safe_globals(layers + aliases + metadata):
        return torch.load(path, map_location="cpu", weights_only=True)


def load_yolov5_model(checkpoint_path: str, fuse: bool = False):
    """
    Creates a specified YOLOv5 model.

    Note:
        Currently this tool is mainly used to load the checkpoints trained by yolov5
        with support for versions v3.1, v4.0 (v5.0) and v6.0 (v6.1). In addition it is
        available for inference with AutoShape attached for versions v6.0 (v6.1).

    Args:
        checkpoint_path (str): path of the YOLOv5 model, i.e. 'yolov5s.pt'
        fuse (bool): fuse model Conv2d() + BatchNorm2d() layers. Default: False

    Returns:
        YOLOv5 pytorch model
    """

    with add_yolov5_context():
        ckpt = _load_checkpoint(attempt_download(checkpoint_path))
        if fuse:
            model = ckpt["ema" if ckpt.get("ema") else "model"].float().fuse().eval()
        else:  # without layer fuse
            model = ckpt["ema" if ckpt.get("ema") else "model"].float().eval()

        # Compatibility updates
        for sub_module in model.modules():
            if isinstance(sub_module, Detect):
                if not isinstance(sub_module.anchor_grid, list):  # new Detect Layer compatibility
                    delattr(sub_module, "anchor_grid")
                    setattr(sub_module, "anchor_grid", [torch.zeros(1)] * sub_module.nl)
            if isinstance(sub_module, nn.Upsample) and not hasattr(sub_module, "recompute_scale_factor"):
                sub_module.recompute_scale_factor = None  # torch 1.11.0 compatibility

        return model
