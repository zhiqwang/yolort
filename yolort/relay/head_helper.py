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
        self.train(model.training)

    def forward(self, images):
        features = self.backbone(images)
        grids, shifts = self.anchor_generator(features)
        boxes, scores = self.decoder(self.head(features), grids, shifts)
        # ONNX NMS returns [image, class, anchor] triples. Its limit applies
        # per class, so rank the survivors once more across classes per image.
        selected = NonMaxSupressionOp.apply(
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
        self.nms_func = NonMaxSupressionOp.apply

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
            i, k = i[i >= 0], k = k[k >= 0]
        boxes_keep = boxes[i, k, :]
        classes_keep = classes[i, k, :]
        scores_keep = scores[i, k, :]
        i = i.unsqueeze(1)
        i = i.float()
        classes_keep = classes_keep.float()
        out = torch.concat([i, boxes_keep, classes_keep, scores_keep], 1)
        return out


class NonMaxSupressionOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, boxes, scores, detections_per_class, iou_thresh, score_thresh):
        """
        Symbolic method to export an NonMaxSupression ONNX models.

        Args:
            boxes (Tensor): An input tensor with shape [num_batches, spatial_dimension, 4].
                have been multiplied original size here.
            scores (Tensor): An input tensor with shape [num_batches, num_classes, spatial_dimension].
                only one class score here.
            detections_per_class (Tensor, optional): Integer representing the maximum number of
                boxes to be selected per batch per class. It is a scalar.
            iou_thresh (Tensor, optional): Float representing the threshold for deciding whether
                boxes overlap too much with respect to IOU. It is scalar. Value range [0, 1].
            score_thresh (Tensor, optional): Float representing the threshold for deciding when to
                remove boxes based on score. It is a scalar.

        Returns:
            Tensor(int64): selected indices from the boxes tensor. [num_selected_indices, 3],
                the selected index format is [batch_index, class_index, box_index].
        """
        # Eager reference only. symbolic() emits a single dynamic ONNX NMS.
        selected = []
        for b, image_scores in enumerate(scores):
            for c, class_scores in enumerate(image_scores):
                candidates = torch.where(class_scores > score_thresh)[0]
                keep = nms(boxes[b, candidates], class_scores[candidates], iou_thresh.item())
                ids = candidates[keep[: detections_per_class.item()]]
                selected.append(torch.stack((torch.full_like(ids, b), torch.full_like(ids, c), ids), 1))
        return torch.cat(selected)

    @staticmethod
    def symbolic(g, boxes, scores, detections_per_class, iou_thresh, score_thresh):
        return g.op("NonMaxSuppression", boxes, scores, detections_per_class, iou_thresh, score_thresh)
