import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou


@torch.no_grad()
def matched_iou(target, pred):
    """Mean class-aware IoU under a maximum-weight one-to-one assignment.

    Unmatched boxes on either side contribute zero. An empty image scores zero.
    """
    boxes = pred["boxes"]
    if not len(boxes) or not len(target["boxes"]):
        return boxes.new_zeros(())

    ious = box_iou(target["boxes"], boxes)
    same_class = target["labels"][:, None] == pred["labels"][None, :]
    ious = ious.masked_fill(~same_class, 0)
    rows, cols = linear_sum_assignment(-ious.cpu().numpy())
    return ious[rows, cols].sum() / max(ious.shape)
