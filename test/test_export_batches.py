import io
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from yolort.models import YOLO, YOLOv5
from yolort.relay import YOLOTRTInference
from yolort.runtime import PredictorORT
from yolort.runtime.ort_helper import export_onnx
from yolort.v5 import Model

ort = pytest.importorskip("onnxruntime")


class SamplePixels(nn.Module):
    out_channels = [3]

    def forward(self, x):
        return [x[:, :, ::8, ::8]]


def _detector():
    # High red values predict two different classes at the same coordinates.
    model = YOLO(
        SamplePixels(), 2, strides=[8], anchor_grids=[[8, 8]], score_thresh=0.45, detections_per_img=3
    )
    with torch.no_grad():
        conv = model.head.head[0]
        conv.weight.zero_()
        conv.weight[4, 0, 0, 0] = 10
        conv.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, -5.0, 2.0, 1.0]))
    return model.eval()


def test_export_preserves_module_modes():
    model = _detector().train()
    model.backbone.eval()
    modes = [module.training for module in model.modules()]
    buffer = io.BytesIO()
    export_onnx(buffer, model=model, size=(32, 64))
    assert [module.training for module in model.modules()] == modes

    # A bare YOLO detector uses its own stride to construct the letterbox.
    predictor = PredictorORT(buffer.getvalue())
    image = torch.zeros(3, 31, 64)
    image[0, 8, 8] = 1.0
    scores, labels, boxes = predictor.predict([image.numpy()])
    assert scores.shape == labels.shape == (2,)
    assert boxes.shape == (2, 4)


def test_reject_legacy_opset():
    with pytest.raises(ValueError, match="opset 18"):
        export_onnx(io.BytesIO(), model=_detector(), opset_version=17)


def test_dynamic_batch_with_nms():
    model = _detector()
    buffer = io.BytesIO()
    export_onnx(buffer, model=model, size=(32, 32), skip_preprocess=True)
    predictor = PredictorORT(buffer.getvalue())
    images = torch.zeros(3, 3, 32, 48)
    images[1, 0, 8, 8] = 1.0
    images[2, 0, 16, 24] = 1.0
    images[2, 0, 24, 32] = 0.7
    for n in (1, 2, 3):
        with torch.no_grad():
            expected = model(images[:n])
        scores, labels, boxes = predictor.predict(list(images[:n].numpy()))
        assert scores.shape == labels.shape == (n, 3)
        assert boxes.shape == (n, 3, 4)
        for i, prediction in enumerate(expected):
            count = len(prediction["scores"])
            assert count == [0, 2, 3][i]
            for actual, name in zip((scores, labels, boxes), ("scores", "labels", "boxes")):
                np.testing.assert_allclose(actual[i, :count], prediction[name].numpy(), atol=1e-5)
            assert (scores[i, count:] == 0).all()
            assert (labels[i, count:] == -1).all()
            assert (boxes[i, count:] == 0).all()


@pytest.mark.parametrize("batch", [1, 2])
def test_export_with_letterbox(batch):
    model = YOLOv5(model=_detector(), size=(32, 64), size_divisible=8).eval()
    buffer = io.BytesIO()
    export_onnx(buffer, model=model, size=(32, 64), batch_size=batch)
    predictor = PredictorORT(buffer.getvalue())
    for h, w in [(31, 64), (64, 31)]:
        image = torch.zeros(3, h, w)
        image[0, 8, 8] = 1.0
        # A square image is resized to 32x32, then padded to the batch canvas.
        square = torch.zeros(3, 64, 64)
        square[0, 16:18, 16:18] = 1.0
        images = [image, square][:batch]
        with torch.no_grad():
            expected = model(images)
        actual = predictor.predict([x.numpy() for x in images])
        assert len(actual) == 3 * batch
        for i, prediction in enumerate(expected):
            assert len(prediction["scores"]) > 0
            for j, name in enumerate(("scores", "labels", "boxes")):
                np.testing.assert_allclose(actual[3 * i + j], prediction[name].numpy(), atol=1e-5)


@pytest.mark.parametrize("config", ["yolov5n.yaml", "hub/yolov5n6.yaml"])
def test_dynamic_decoder(tmp_path, config):
    cfg = Path(__file__).resolve().parents[1] / "yolort/v5/models" / config
    path = tmp_path / "model.pt"
    torch.save({"model": Model(str(cfg), nc=2)}, path)
    model = YOLOTRTInference(str(path)).eval()
    buffer = io.BytesIO()
    model.to_onnx(buffer, input_sample=torch.rand(1, 3, 64, 64))
    predictor = PredictorORT(buffer.getvalue())
    x = torch.rand(3, 3, 64, 128)
    for n in (1, 2, 3):
        expected = model(x[:n])
        actual = predictor.predict(x[:n].numpy())
        for result, reference in zip(actual, expected):
            np.testing.assert_allclose(result, reference.numpy(), rtol=1e-4, atol=1e-4)


def test_vanilla_export(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "yolort/v5/models/yolov5n.yaml"
    path = tmp_path / "model.pt"
    torch.save({"model": Model(str(cfg), nc=2)}, path)
    buffer = io.BytesIO()
    export_onnx(buffer, checkpoint_path=str(path), vanilla=True, score_thresh=1.0)
    predictor = PredictorORT(buffer.getvalue())
    for batch in (1, 2):
        (detections,) = predictor.predict(np.zeros((batch, 3, 640, 640), dtype=np.float32))
        assert detections.shape == (0, 7)
