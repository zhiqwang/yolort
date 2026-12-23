# Copyright (c) 2020, yolort team. All rights reserved.

from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torchvision.ops import box_convert


class NestedTensor(NamedTuple):
    """
    Structure that holds a list of images (of possibly varying sizes) as
    a single tensor.

    This works by padding the images to the same size, and storing in a
    field the resized height and width of each image before padding.
    """

    tensors: Tensor
    image_sizes: List[Tuple[int, int]]


def _resize_image_and_masks(
    image: Tensor,
    self_min_size: float,
    self_max_size: float,
    target: Optional[Dict[str, Tensor]] = None,
) -> Tuple[Tensor, Optional[Dict[str, Tensor]]]:
    shape = torch.tensor(image.shape[-2:], dtype=torch.float32)
    scale_factor = torch.minimum(self_min_size / shape.min(), self_max_size / shape.max()).item()

    image = F.interpolate(
        image[None],
        size=None,
        scale_factor=scale_factor,
        mode="bilinear",
        recompute_scale_factor=True,
        align_corners=False,
    )[0]

    if target is None:
        return image, target

    if "masks" in target:
        mask = target["masks"]
        mask = F.interpolate(
            mask[:, None].float(),
            size=None,
            scale_factor=scale_factor,
            recompute_scale_factor=True,
        )[:, 0].byte()
        target["masks"] = mask
    return image, target


class YOLOTransform(nn.Module):
    """
    Performs input / target transformation before feeding the data to a YOLO model. It plays
    the same role of `LetterBox` in YOLOv5. YOLOv5 use (0, 1, RGB) as the default mean, std and
    color channel mode. We do not normalize below, the inputs need to be scaled down to float
    in [0-1] from uint8 in [0-255] and transpose the color channel to RGB before being fed to
    this transformation.

    The transformations it perform are:
        - resizing input / target that maintains the aspect ratio to match `min_size / max_size`
        - letterboxing padding the input / target that can be divided by `size_divisible`

    It returns a `NestedTensor` for the inputs, and a List[Dict[Tensor]] for the targets.

    Args:
        min_size (int): minimum size of the image to be rescaled
        max_size (int): maximum size of the image to be rescaled
        size_divisible (int): stride of the models. Default: 32
        fixed_shape (Tuple[int, int], optional): Padding mode for letterboxing. If set to `True`,
            the image will be padded to shape `fixed_shape` if specified. Instead the image will
            be padded to a minimum rectangle to match `min_size / max_size` and each of its edges
            is divisible by `size_divisible` if it is not specified. Default: None
        fill_color (int): fill value for padding. Default: 114
    """

    def __init__(
        self,
        min_size: int,
        max_size: int,
        *,
        size_divisible: int = 32,
        fixed_shape: Optional[Tuple[int, int]] = None,
        fill_color: int = 114,
    ) -> None:

        super().__init__()
        self.min_size = min_size
        self.max_size = max_size
        self.size_divisible = size_divisible
        self.fixed_shape = fixed_shape
        self.fill_color = fill_color / 255

    def forward(
        self,
        images: List[Tensor],
        targets: Optional[List[Dict[str, Tensor]]] = None,
    ) -> Tuple[NestedTensor, Optional[Tensor]]:
        """
        Perform letterboxing transformation.

        Args:
            images (List[Tensor]): Images to be processed. In general the type of images is a list
                of 3-dim `Tensor`, except for the dataloader in training and evaluation, the `images`
                will be a 4-dim `Tensor` in that case. Check out the belows link for more details:
                https://github.com/zhiqwang/yolort/pull/308#pullrequestreview-878689796
            targets (List[Dict[Tensor]], optional): ground-truth boxes present in the image for
                training. Default: None

        Returns:
            result (List[BoxList] or Dict[Tensor]): the output from the model.
                During training, it returns a Dict[Tensor] which contains the losses.
                During testing, it returns List[BoxList] contains additional fields
                like `scores`, `labels` and `boxes`.
        """

        device = images[0].device
        images = list(images)
        if targets is not None:
            # Resize updates the dictionaries, so do not mutate the caller's targets.
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        for i in range(len(images)):
            image = images[i]
            target_index = targets[i] if targets is not None else None

            if image.dim() != 3:
                raise ValueError(
                    "images is expected to be a list of 3d tensors of "
                    f"shape [C, H, W], but got '{image.shape}'."
                )

            image, target_index = self.resize(image, target_index)
            images[i] = image
            if targets is not None and target_index is not None:
                targets[i] = target_index

        image_sizes = [tuple(img.shape[-2:]) for img in images]
        images = self.batch_images(images)
        image_list = NestedTensor(tensors=images, image_sizes=image_sizes)

        if targets is not None:
            target_rows: List[Tensor] = []
            batch_h, batch_w = images.shape[-2:]
            for i, target in enumerate(targets):
                num_objects = len(target["labels"])
                if num_objects > 0:
                    targets_merged = torch.full((num_objects, 6), i, dtype=torch.float32, device=device)
                    targets_merged[:, 1] = target["labels"]
                    # resize() normalizes cxcywh relative to the unpadded image.
                    h, w = image_sizes[i]
                    top, left = (batch_h - h) // 2, (batch_w - w) // 2
                    cx, cy, bw, bh = target["boxes"].unbind(1)
                    targets_merged[:, 2] = (cx * w + left) / batch_w
                    targets_merged[:, 3] = (cy * h + top) / batch_h
                    targets_merged[:, 4] = bw * w / batch_w
                    targets_merged[:, 5] = bh * h / batch_h
                    target_rows.append(targets_merged)
            if target_rows:
                targets_batched = torch.cat(target_rows, dim=0)
            else:
                targets_batched = torch.zeros((0, 6), dtype=torch.float32, device=device)
        else:
            targets_batched = None

        return image_list, targets_batched

    def resize(
        self,
        image: Tensor,
        target: Optional[Dict[str, Tensor]] = None,
    ) -> Tuple[Tensor, Optional[Dict[str, Tensor]]]:

        h, w = image.shape[-2:]
        min_size = float(self.min_size)
        max_size = float(self.max_size)
        image, target = _resize_image_and_masks(image, min_size, max_size, target)

        if target is None:
            return image, target

        bbox = target["boxes"]
        bbox = normalize_boxes(bbox, (h, w))
        target["boxes"] = bbox

        return image, target

    def batch_images(self, images: List[Tensor]) -> Tensor:
        """Center each resized image on the same stride-aligned canvas."""
        if self.fixed_shape is not None:
            height, width = self.fixed_shape
        else:
            stride = self.size_divisible
            height = (max(img.shape[-2] for img in images) + stride - 1) // stride * stride
            width = (max(img.shape[-1] for img in images) + stride - 1) // stride * stride

        batch = images[0].new_full((len(images), images[0].shape[0], height, width), self.fill_color)
        for dest, image in zip(batch, images):
            h, w = image.shape[-2:]
            top, left = (height - h) // 2, (width - w) // 2
            dest[:, top : top + h, left : left + w].copy_(image)
        return batch

    def postprocess(
        self,
        result: List[Dict[str, Tensor]],
        image_shapes: Tensor,
        original_image_sizes: List[Tuple[int, int]],
        resized_image_sizes: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Dict[str, Tensor]]:

        for i, (pred, o_im_s) in enumerate(zip(result, original_image_sizes)):
            boxes = pred["boxes"]
            resized = resized_image_sizes[i] if resized_image_sizes is not None else None
            boxes = scale_coords(boxes, image_shapes, o_im_s, resized)
            result[i]["boxes"] = boxes

        return result

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        _indent = "\n    "
        format_string += f"{_indent}Resize(min_size={self.min_size}, max_size={self.max_size})"
        format_string += "\n)"
        return format_string


def scale_coords(
    boxes: Tensor,
    new_size: Tensor,
    original_size: Tuple[int, int],
    resized_size: Optional[Tuple[int, int]] = None,
) -> Tensor:
    """
    Rescale boxes (xyxy) from new_size to original_size
    """
    if resized_size is not None:
        # The batch canvas alone cannot recover either the per-image scale or
        # the integer padding, especially for mixed aspect ratios.
        h, w = resized_size
        top, left = (new_size[0] - h) // 2, (new_size[1] - w) // 2
        x1, y1, x2, y2 = boxes.unbind(1)
        sx, sy = original_size[1] / w, original_size[0] / h
        return torch.stack(((x1 - left) * sx, (y1 - top) * sy, (x2 - left) * sx, (y2 - top) * sy), dim=1)

    gain = torch.min(new_size[0] / original_size[0], new_size[1] / original_size[1])
    pad = (new_size[1] - original_size[1] * gain) / 2, (new_size[0] - original_size[0] * gain) / 2
    xmin, ymin, xmax, ymax = boxes.unbind(1)

    xmin = (xmin - pad[0]) / gain
    xmax = (xmax - pad[0]) / gain
    ymin = (ymin - pad[1]) / gain
    ymax = (ymax - pad[1]) / gain

    return torch.stack((xmin, ymin, xmax, ymax), dim=1)


def normalize_boxes(boxes: Tensor, original_size: List[int]) -> Tensor:
    height = torch.tensor(original_size[0], dtype=torch.float32, device=boxes.device)
    width = torch.tensor(original_size[1], dtype=torch.float32, device=boxes.device)
    xmin, ymin, xmax, ymax = boxes.unbind(1)

    xmin = xmin / width
    xmax = xmax / width
    ymin = ymin / height
    ymax = ymax / height
    boxes = torch.stack((xmin, ymin, xmax, ymax), dim=1)
    # Convert xyxy to cxcywh
    return box_convert(boxes, in_fmt="xyxy", out_fmt="cxcywh")
