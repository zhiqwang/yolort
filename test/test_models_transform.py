# Copyright (c) 2022, yolort team. All rights reserved.
import copy

import numpy as np
import pytest
import torch
from torchvision.ops import box_convert
from yolort.models.transform import NestedTensor, YOLOTransform


def test_yolo_transform():
    transform = YOLOTransform(300, 500)
    images = [torch.rand(3, 200, 300), torch.rand(3, 200, 200)]
    annotations = [
        {"boxes": torch.randint(180, (3, 4)), "labels": torch.randint(80, (3,))},
        {"boxes": torch.randint(180, (2, 4)), "labels": torch.randint(80, (2,))},
    ]
    annotations_copy = copy.deepcopy(annotations)
    samples, targets = transform(images, annotations)
    assert isinstance(samples, NestedTensor)
    assert targets.shape[1] == 6

    # Test annotations after transformation
    torch.testing.assert_close(annotations[0]["boxes"], annotations_copy[0]["boxes"], rtol=0, atol=0)
    torch.testing.assert_close(annotations[1]["boxes"], annotations_copy[1]["boxes"], rtol=0, atol=0)


def test_yolo_transform_no_targets():
    """Test that a batch where all images have no bounding boxes does not raise an error."""
    transform = YOLOTransform(300, 500)
    images = [torch.rand(3, 200, 300), torch.rand(3, 200, 200)]
    annotations = [
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64)},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    samples, targets = transform(images, annotations)
    assert isinstance(samples, NestedTensor)
    assert targets.shape == (0, 6)


@pytest.mark.parametrize("scripted", [False, True])
def test_letterbox_targets_follow_pixels(scripted):
    transform = YOLOTransform(320, 640)
    if scripted:
        transform = torch.jit.script(transform)
    sizes = [(320, 640), (640, 320), (640, 640)]
    images = [torch.ones(3, h, w) for h, w in sizes]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, w, h]]), "labels": torch.tensor([1])} for h, w in sizes]
    samples, labels = transform(images, targets)
    expected = torch.tensor([[0.5, 0.5, 1, 0.5], [0.5, 0.5, 0.5, 1], [0.5, 0.5, 0.5, 0.5]])
    torch.testing.assert_close(labels[:, 2:], expected)
    boxes = box_convert(labels[:, 2:], "cxcywh", "xyxy") * 640
    predictions = [{"boxes": box[None]} for box in boxes]
    results = YOLOTransform(320, 640).postprocess(
        predictions, torch.tensor(samples.tensors.shape[-2:]), sizes, samples.image_sizes
    )
    for result, target in zip(results, targets):
        torch.testing.assert_close(result["boxes"], target["boxes"])


def test_letterbox_odd_padding_and_empty_image():
    transform = YOLOTransform(64, 64, fixed_shape=(64, 64))
    images = [torch.ones(3, 64, 64), torch.ones(3, 31, 64)]
    targets = [
        {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)},
        {"boxes": torch.tensor([[4.0, 2.0, 42.0, 28.0]]), "labels": torch.tensor([3])},
    ]
    samples, labels = transform(images, targets)
    torch.testing.assert_close(labels[:, :2], torch.tensor([[1.0, 3.0]]))
    assert samples.tensors[1, 0, 16, 0] == 1
    boxes = box_convert(labels[:, 2:], "cxcywh", "xyxy") * 64
    torch.testing.assert_close(boxes, torch.tensor([[4.0, 18.0, 42.0, 44.0]]))
    result = transform.postprocess([{"boxes": boxes}], torch.tensor([64, 64]), [(31, 64)], [(31, 64)])
    torch.testing.assert_close(result[0]["boxes"], targets[1]["boxes"])


@pytest.mark.parametrize("im_shape", [(500, 500), (500, 1080), (720, 900), (1000, 950), (900, 720)])
@pytest.mark.parametrize("auto", [True, False])
@pytest.mark.parametrize("stride", [32, 64])
def test_letterbox(im_shape, auto, stride):

    from yolort.models.transform import _resize_image_and_masks
    from yolort.v5 import letterbox

    min_size = 640
    max_size = 640
    new_shape = (min_size, max_size)
    fixed_shape = None if auto else new_shape

    im_tensor = torch.randint(0, 255, (3, *(im_shape)))
    im_numpy = im_tensor.permute(1, 2, 0).numpy().astype("uint8")

    yolo_transform = YOLOTransform(
        min_size,
        max_size,
        size_divisible=stride,
        fixed_shape=fixed_shape,
    )

    im1 = im_tensor / 255
    im1, _ = _resize_image_and_masks(im1, float(min_size), float(max_size))
    out1 = yolo_transform.batch_images([im1])

    out2 = letterbox(im_numpy, new_shape=new_shape, auto=auto, stride=stride)

    aug1 = out1[0].numpy()
    aug2 = out2[0].astype(np.float32)  # uint8 to float32
    aug2 = np.transpose(aug2 / 255.0, [2, 0, 1])
    assert aug1.shape == aug2.shape
    np.testing.assert_allclose(aug1, aug2, rtol=1e-4, atol=1e-2)
