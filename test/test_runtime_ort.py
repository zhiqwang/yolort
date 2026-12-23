"""
Test for exporting model to ONNX and inference with ONNX Runtime
"""
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.io import read_image
from yolort import models
from yolort.runtime import PredictorORT
from yolort.runtime.ort_helper import export_onnx
from yolort.utils.image_utils import to_numpy

# In environments without onnxruntime we prefer to
# invoke all tests in the repo and have this one skipped rather than fail.
onnxruntime = pytest.importorskip("onnxruntime")


class TestONNXExporter:
    def run_model(self, model, inputs_list):
        """
        The core part of exporting model to ONNX and inference with ONNX Runtime
        Copy-paste from <https://github.com/pytorch/vision/blob/07fb8ba/test/test_onnx.py#L34>
        """
        model = model.eval()

        onnx_io = io.BytesIO()

        # export to onnx models
        batch_size = len(inputs_list[0])
        export_onnx(onnx_io, model=model, batch_size=batch_size)

        runtime = PredictorORT(onnx_io.getvalue())
        for images in inputs_list:
            with torch.no_grad():
                predictions = model(images)
            outputs = [to_numpy(pred[key]) for pred in predictions for key in ("scores", "labels", "boxes")]
            actual = runtime.predict([to_numpy(image) for image in images])
            for expected, result in zip(outputs, actual, strict=True):
                np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-5)

    def get_image(self, img_name):

        img_path = Path(__file__).parent.resolve() / "assets" / img_name
        image = read_image(str(img_path)) / 255

        return image

    def get_test_images(self):
        return self.get_image("bus.jpg"), self.get_image("zidane.jpg")

    @pytest.mark.parametrize(
        "arch, fixed_size, upstream_version",
        [
            ("yolov5s", True, "r3.1"),
            ("yolov5m", False, "r4.0"),
            ("yolov5n", True, "r6.0"),
            ("yolov5n", False, "r6.0"),
            ("yolov5n6", False, "r6.0"),
        ],
    )
    def test_onnx_export_single_image(self, arch, fixed_size, upstream_version):
        img_one, img_two = self.get_test_images()
        img_dummy = torch.ones(3, 1080, 720) * 0.3

        size = (640, 640) if arch[-1] == "6" else (320, 320)
        model = models.__dict__[arch](
            upstream_version=upstream_version,
            pretrained=True,
            size=size,
            fixed_shape=size if fixed_size else None,
            score_thresh=0.45,
        )
        model = model.eval()
        model([img_one])
        # Test exported model on images of different size, or dummy input
        self.run_model(model, [[img_one], [img_two], [img_dummy]])

    @pytest.mark.parametrize("arch", ["yolov5n6"])
    def test_onnx_export_multi_batches(self, arch):
        img_one, img_two = self.get_test_images()
        img_dummy = torch.ones(3, 1080, 720) * 0.3

        size = (640, 640) if arch[-1] == "6" else (320, 320)
        model = models.__dict__[arch](pretrained=True, size=size, score_thresh=0.45)
        model = model.eval()
        model([img_one, img_two])

        # Test exported model on images of different size, or dummy input
        inputs_list = [
            [img_one, img_two],
            [img_two, img_one],
            [img_dummy, img_one],
            [img_one, img_one],
            [img_two, img_dummy],
            [img_dummy, img_two],
        ]
        self.run_model(model, inputs_list)

    @pytest.mark.parametrize("arch", ["yolov5n"])
    def test_onnx_export_misbatch(self, arch):
        img_one, img_two = self.get_test_images()
        img_dummy = torch.ones(3, 640, 480) * 0.3

        size = (640, 640) if arch[-1] == "6" else (320, 320)
        model = models.__dict__[arch](pretrained=True, size=size, score_thresh=0.45)
        model = model.eval()
        model([img_one, img_two])

        # Test exported model on images of misbatch
        with pytest.raises(IndexError, match="list index out of range"):
            self.run_model(model, [[img_one, img_two], [img_two, img_one, img_dummy]])

        # Test exported model on images of misbatch
        with pytest.raises(ValueError, match=r"Required inputs \(\['image3'\]\) are missing from input feed"):
            self.run_model(model, [[img_two, img_one, img_dummy], [img_one, img_two]])
