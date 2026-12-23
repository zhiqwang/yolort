# Copyright (c) 2022, yolort team. All rights reserved.

import torch
from torch import nn, Tensor
from torchvision.ops import nms
from yolort.models.box_head import _decode_pred_logits

from .logits_decoder import LogitsDecoder


class BatchedYOLO(nn.Module):
    """Export a single NCHW input with class-aware NMS and padded per-image results."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.anchor_generator = model.anchor_generator
        self.decoder = LogitsDecoder(model.anchor_generator.strides)
        self.limit = model.post_process.detections_per_img
        self.iou_thresh = model.post_process.nms_thresh
        self.score_thresh = model.post_process.score_thresh

    def forward(self, images):
        features = self.backbone(images)
        grids, shifts = self.anchor_generator(features)
        boxes, scores = self.decoder(self.head(features), grids, shifts)
        # ONNX NMS returns [image, class, anchor] triples. Its limit applies
        # per class, so rank the survivors once more across classes per image.
        selected = _nms_indices(
            boxes,
            scores.transpose(1, 2),
            torch.tensor([self.limit], device=images.device),
            scores.new_tensor([self.iou_thresh]),
            scores.new_tensor([self.score_thresh]),
        )
        batch, labels, anchors = selected.unbind(1)
        row = batch * scores.shape[1] + anchors
        selected_scores = scores.flatten()[row * scores.shape[2] + labels]
        image_ids = torch.arange(images.shape[0], device=images.device)[:, None]
        ranked = torch.where(image_ids == batch, selected_scores, torch.zeros_like(selected_scores))

        # Index zero is a sentinel, also valid when the whole batch is empty.
        padding = scores.new_zeros((images.shape[0], self.limit))
        top_scores, idx = torch.cat((padding, ranked), 1).topk(self.limit, dim=1)
        idx = torch.where(top_scores > 0, idx - self.limit + 1, torch.zeros_like(idx))
        labels = torch.cat((labels.new_full((1,), -1), labels))
        boxes = torch.cat((boxes.new_zeros((1, 4)), boxes.reshape(-1, 4)[row]))
        return top_scores, labels[idx], boxes[idx]


class FakeYOLO(nn.Module):
    """
    Fake YOLO used to export an ONNX models for ONNX Runtime and OpenVINO.
    """

    def __init__(
        self,
        model: nn.Module,
        iou_thresh: float = 0.45,
        score_thresh: float = 0.35,
        detections_per_img: int = 100,
    ):
        super().__init__()

        self.model = model
        self.post_process = FakePostProcess(
            iou_thresh=iou_thresh,
            score_thresh=score_thresh,
            detections_per_img=detections_per_img,
        )

    def forward(self, x):
        x = self.model(x)
        out = self.post_process(x)
        return out


class FakePostProcess(nn.Module):
    """
    Fake PostProcess used to export an ONNX models containing NMS for ONNX Runtime and OpenVINO.

    Args:
        iou_thresh (float, optional): NMS threshold used for postprocessing the detections.
            Default to 0.45
        score_thresh (float, optional): Score threshold used for postprocessing the detections.
            Default to 0.35
        detections_per_img (int, optional): Number of best detections to keep after NMS.
            Default to 100
        export_type (str, optional): Export onnx backend support onnxruntime and openvino
    """

    def __init__(
        self,
        iou_thresh: float = 0.45,
        score_thresh: float = 0.35,
        detections_per_img: int = 100,
        export_type="onnxruntime",
    ):
        super().__init__()
        self.detections_per_img = detections_per_img
        self.iou_thresh = iou_thresh
        self.score_thresh = score_thresh
        self.export_type = export_type
        self.nms_func = _nms_indices

    def forward(self, x: Tensor):
        device = x.device
        boxes, scores = _decode_pred_logits(x)
        scores, classes = scores.max(2, keepdim=True)
        scores_t = scores.transpose(1, 2).contiguous()

        # Prepare parameters of NMS for exporting ONNX
        detections_per_img = torch.tensor([self.detections_per_img]).to(device)
        iou_thresh = torch.tensor([self.iou_thresh]).to(device)
        score_thresh = torch.tensor([self.score_thresh]).to(device)
        selected_indices = self.nms_func(boxes, scores_t, detections_per_img, iou_thresh, score_thresh)

        i, k = selected_indices[:, 0], selected_indices[:, 2]
        if self.export_type == "openvino":
            i, k = i[i >= 0], k[k >= 0]
        boxes_keep = boxes[i, k, :]
        classes_keep = classes[i, k, :]
        scores_keep = scores[i, k, :]
        i = i.unsqueeze(1)
        i = i.float()
        classes_keep = classes_keep.float()
        out = torch.concat([i, boxes_keep, classes_keep, scores_keep], 1)
        return out


@torch.library.custom_op("yolort::nms_indices", mutates_args=())
def _nms_indices(
    boxes: Tensor, scores: Tensor, limit: Tensor, iou_thresh: Tensor, score_thresh: Tensor
) -> Tensor:
    """Return (image, class, anchor) indices in ONNX NonMaxSuppression order."""
    selected = []
    for b, image_scores in enumerate(scores):
        for c, class_scores in enumerate(image_scores):
            candidates = torch.where(class_scores > score_thresh)[0]
            keep = nms(boxes[b, candidates], class_scores[candidates], iou_thresh.item())
            ids = candidates[keep[: limit.item()]]
            selected.append(torch.stack((torch.full_like(ids, b), torch.full_like(ids, c), ids), 1))
    return torch.cat(selected)


@_nms_indices.register_fake
def _nms_indices_fake(boxes, scores, limit, iou_thresh, score_thresh):
    count = torch.library.get_ctx().new_dynamic_size()
    return boxes.new_empty((count, 3), dtype=torch.int64)
