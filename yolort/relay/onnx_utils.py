import logging

import torch
from torch.export import Dim

from yolort.utils import requires_module


@requires_module("onnxsim")
def simplify_onnx(model):
    """Keep the original graph if the simplifier fails validation."""
    import onnxsim

    try:
        simplified, valid = onnxsim.simplify(model)
        if valid:
            return simplified
        logging.getLogger(__name__).warning("ONNX simplification failed validation, keeping original graph")
    except Exception as exc:
        logging.getLogger(__name__).warning("ONNX simplification failed, keeping original graph: %s", exc)
    return model


def _onnx_nms(boxes, scores, limit, iou_thresh, score_thresh):
    from onnxscript import opset18 as op

    return op.NonMaxSuppression(boxes, scores, limit, iou_thresh, score_thresh)


def export_graph(model, outputs, opset_version, *, sample=None, stride=None, dynamic_batch=False, **kwargs):
    """Capture the model with torch.export and lower NMS to a standard ONNX operator."""
    if opset_version < 18:
        raise ValueError("ONNX export requires opset 18 or newer")
    dynamic_shapes = {}
    if dynamic_batch or stride:
        # The exporter specializes dimensions of size one. Use a representative
        # batch and feature maps so all requested dimensions stay symbolic.
        dynamic_shapes[0] = Dim("batch")
        if stride:
            dynamic_shapes[2] = stride * Dim("height_in_strides", min=1)
            dynamic_shapes[3] = stride * Dim("width_in_strides", min=1)
            reference = next(model.parameters()) if sample is None else sample
            sample = reference.new_zeros((2, 3, 4 * stride, 5 * stride))
        elif sample.shape[0] == 1:
            sample = sample.expand(2, -1, -1, -1)
    # Export shares the caller's backbone and head. Preserve mixed modes, e.g.
    # frozen batch normalization inside a model that is still being trained.
    training = {module: module.training for module in model.modules()}
    try:
        program = torch.onnx.export(
            model.eval(),
            (sample,),
            dynamo=True,
            input_names=["images"],
            output_names=outputs,
            opset_version=opset_version,
            dynamic_shapes=(dynamic_shapes,) if dynamic_shapes else None,
            custom_translation_table={torch.ops.yolort.nms_indices.default: _onnx_nms},
            **kwargs,
        )
    finally:
        for module, mode in training.items():
            module.training = mode
    return program.model_proto
