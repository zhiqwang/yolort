<div align="center">

<img src="docs/source/_static/yolort_logo.png" width="400px">

**YOLOv5 Runtime Stack**

______________________________________________________________________

[Documentation](https://zhiqwang.com/yolort/) •
[Installation Instructions](https://zhiqwang.com/yolort/installation.html) •
[Deployment](#-deployment) •
[Contributing](.github/CONTRIBUTING.md) •
[Reporting Issues](https://github.com/zhiqwang/yolort/issues/new?assignees=&labels=&template=bug-report.yml)

______________________________________________________________________

[![Python Version](https://img.shields.io/badge/Python-3.12--3.14-FFD43B?logo=python)](https://pypi.org/project/yolort/)
[![PyPI version](https://img.shields.io/pypi/v/yolort?color=4D97FF&logo=PyPI)](https://badge.fury.io/py/yolort)
[![PyPI downloads](https://static.pepy.tech/personalized-badge/yolort?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=pypi%20downloads)](https://pepy.tech/project/yolort)
[![Github downloads](https://img.shields.io/github/downloads/zhiqwang/yolort/total?label=Model%20downloads&logo=PyTorch&color=FF6F00&logoColor=EE4C2C)](https://github.com/zhiqwang/yolort/releases)
[![Slack](https://img.shields.io/badge/Slack%20chat-4A154B?logo=slack&logoColor=white)](https://join.slack.com/t/yolort/shared_invite/zt-mqwc7235-940aAh8IaKYeWclrJx10SA)
[![PRs Welcome](https://img.shields.io/badge/PRs%20welcome-792EE5?logo=GitHub-Sponsors&logoColor=#white)](.github/CONTRIBUTING.md)

[![CI testing](https://github.com/zhiqwang/yolort/actions/workflows/ci-test.yml/badge.svg)](https://github.com/zhiqwang/yolort/actions/workflows/ci-test.yml)
[![Build & deploy docs](https://github.com/zhiqwang/yolort/actions/workflows/gh-pages.yml/badge.svg)](https://github.com/zhiqwang/yolort/tree/gh-pages)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/zhiqwang/yolort/main.svg)](https://results.pre-commit.ci/latest/github/zhiqwang/yolort/main)
[![codecov](https://codecov.io/gh/zhiqwang/yolort/branch/main/graph/badge.svg?token=1GX96EA72Y)](https://codecov.io/gh/zhiqwang/yolort)

______________________________________________________________________

</div>

## 🤗 Introduction

**What it is.** `yolort` implements [YOLOv5](https://github.com/ultralytics/yolov5) in PyTorch. You can train a detector, load upstream checkpoints and export a graph with dynamic image sizes, letterboxing and non-maximum suppression for ONNX Runtime. TensorRT exports use the EfficientNMS plugin.

**About the code.** Follow the design principle of [detr](https://github.com/facebookresearch/detr):

> object detection should not be more difficult than classification, and should not require complex libraries for training and inference.

`yolort` is very simple to implement and experiment with. Do you like the implementation of torchvision's faster-rcnn, retinanet or detr? Do you like yolov5? You'll love `yolort`!

<a href="notebooks/assets/zidane.jpg"><img src="notebooks/assets/zidane.jpg" alt="YOLO inference demo" width="500"/></a>

## 🆕 What's New

- *Dec. 27, 2021*. Add `TensorRT` C++ interface example. Thanks to [Shiquan](https://github.com/ShiquanYu).
- *Dec. 25, 2021*. Support exporting to `TensorRT`, and inferencing with `TensorRT` Python interface.
- *Sep. 24, 2021*. Add `ONNX Runtime` C++ interface example. Thanks to [Fidan](https://github.com/itsnine).
- *Feb. 5, 2021*. Add `TVM` compile and inference notebooks.
- *Nov. 17, 2020*. Support exporting to `ONNX`, and inferencing with `ONNX Runtime` Python interface.
- *Nov. 16, 2020*. Refactor YOLO modules and support *dynamic shape/batch* inference.

## 🛠️ Usage

There are no extra compiled components in `yolort` and package dependencies are minimal, so the code is very simple to use.

### Installation and Inference Examples

Use Python 3.12 or newer with PyTorch 2.12.1+ and TorchVision 0.27.1+. For a new environment we recommend Python 3.14, PyTorch 2.16.0 and TorchVision 0.29.2. Follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to select the wheels for your hardware.

```shell
# CPU example for Linux
python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

- Installation via pip

  Simple installation from [PyPI](https://pypi.org/project/yolort/)

  ```shell
  pip install -U yolort
  ```

  Or from Source

  ```shell
  # clone yolort repository locally
  git clone https://github.com/zhiqwang/yolort.git
  cd yolort
  # install in editable mode
  pip install -e .
  ```

- Install pycocotools (for evaluation on COCO):

  ```shell
  python -m pip install pycocotools
  ```

- To read a source of image(s) and detect its objects 🔥

  ```python
  from yolort.models import yolov5s

  # Load model
  model = yolov5s(pretrained=True, score_thresh=0.45)
  model.eval()

  # Perform inference on an image file
  predictions = model.predict("bus.jpg")
  # Perform inference on a list of image files
  predictions = model.predict(["bus.jpg", "zidane.jpg"])
  ```

### Loading via `torch.hub`

The models are also available via torch hub, to load `yolov5s` with pretrained weights simply do:

```python
model = torch.hub.load("zhiqwang/yolort:main", "yolov5s", pretrained=True)
```

### Loading checkpoint from official yolov5

The following is the interface for loading the checkpoint weights trained with `ultralytics/yolov5`. Please see our documents on what we [share](https://zhiqwang.com/yolort/notebooks/how-to-align-with-ultralytics-yolov5.html) and how we [differ](https://zhiqwang.com/yolort/notebooks/comparison-between-yolort-vs-yolov5.html) from yolov5 for more details.

```python
from yolort.models import YOLOv5

# Download checkpoint from https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5s.pt
ckpt_path_from_ultralytics = "yolov5s.pt"
model = YOLOv5.load_from_yolov5(ckpt_path_from_ultralytics, score_thresh=0.25)

model.eval()
img_path = "test/assets/bus.jpg"
predictions = model.predict(img_path)
```

`load_from_yolov5` reads the number of classes and the largest stride from the checkpoint. It pads images to multiples of 32 for P5 and 64 for P6. Pass `size_divisible` to override the stride.

### Training with PyTorch

`DefaultTask` is a PyTorch `nn.Module`. Your training loop controls optimization, train/eval mode and logging. Each dataset item should contain a float RGB tensor in the range 0–1 and a target dictionary with pixel coordinates in `boxes` (xyxy) and zero-based class IDs in `labels`.

```python
from yolort.data.data_module import DetectionDataModule
from yolort.trainer import DefaultTask

data = DetectionDataModule(train_dataset, val_dataset, batch_size=4)
task = DefaultTask(arch="yolov5s", num_classes=80)
optimizer = task.configure_optimizers()

task.train()
for batch in data.train_dataloader():
    optimizer.zero_grad()
    loss = task.training_step(batch)
    loss.backward()
    optimizer.step()

task.eval()
results = [task.validation_step(batch) for batch in data.val_dataloader()]
print(task.validation_epoch_end(results)["avg_val_iou"])
```

Validation matches boxes one-to-one within each class and averages IoU over images. Unmatched boxes and empty images score zero. For COCO metrics, install `pycocotools`, pass `annotation_path` to `DefaultTask` and include `image_id` in each target. Call `test_step` for each batch, then `test_epoch_end()` for the results. Use `task.evaluator.reset()` before a new evaluation.

## 🚀 Deployment

### Inference on ONNX Runtime backend

ONNX export uses the PyTorch `torch.export` backend and requires opset 18 or newer. Install `onnxruntime` and `opencv-python-headless` to run the example below.

```python
from yolort.runtime import PredictorORT

# Load the serialized ONNX model
engine_path = "yolov5n6.onnx"
y_runtime = PredictorORT(engine_path, device="cpu")

# Perform inference on an image file
predictions = y_runtime.predict("bus.jpg")
```

By default the exported graph accepts one CHW input per image and returns scores, labels and boxes for each image. Set `batch_size` at export time to fix the number of inputs. Each image can have a different height and width.

For a dynamic batch, resize and pad the images to a common shape divisible by the model stride. Pass a float32 RGB array of shape `[B, 3, H, W]` in the range 0–1.

```python
from yolort.runtime.ort_helper import export_onnx

export_onnx("batch.onnx", checkpoint_path="yolov5s.pt", skip_preprocess=True)
scores, labels, boxes = PredictorORT("batch.onnx").predict(batch)
valid = labels[0] >= 0
first_image_boxes = boxes[0, valid]
```

Scores and labels have shape `[B, K]` and boxes have shape `[B, K, 4]`, where `K` is the detection limit per image. Boxes use coordinates in the padded input. Padding entries have label `-1`, zero scores and zero coordinates.

Please check out this [tutorial](https://zhiqwang.com/yolort/notebooks/export-onnx-inference-onnxruntime.html) to use yolort's ONNX model conversion and ONNX Runtime inferencing. And you can use the [example](deployment/onnxruntime) for ONNX Runtime C++ interface.

### Inference on TensorRT backend

Running `python tools/export_model.py --checkpoint_path yolov5s.pt --include onnx engine` writes separate graphs for ONNX Runtime (`yolov5s.onnx`) and TensorRT (`yolov5s.trt.onnx`) alongside the engine (`yolov5s.engine`). Add `--simplify` to simplify both graphs with `onnxsim`.

```python
import torch
from yolort.runtime import PredictorTRT

# Load the serialized TensorRT engine
engine_path = "yolov5n6.engine"
device = torch.device("cuda")
y_runtime = PredictorTRT(engine_path, device=device)

# Perform inference on an image file
predictions = y_runtime.predict("bus.jpg")
```

Besides, we provide a [tutorial](https://zhiqwang.com/yolort/notebooks/onnx-graphsurgeon-inference-tensorrt.html) detailing yolort's model conversion to TensorRT and the use of the Python interface. Please check this [example](deployment/tensorrt) if you want to use the C++ interface.

## 👋 Contributing

We love your input! Please see our [Contributing Guide](.github/CONTRIBUTING.md) to get started and for how to help out. Thank you to all our contributors! If you like this project please consider ⭐ this repo, as it is the simplest way to support us.

[![Contributors](https://contrib.rocks/image?repo=zhiqwang/yolort)](https://github.com/zhiqwang/yolort/graphs/contributors)

## 📖 Citing yolort

If you use yolort in your publication, please cite it by using the following BibTeX entry.

```bibtex
@Misc{yolort2021,
  author =       {Zhiqiang Wang and Song Lin and Shiquan Yu and Wei Zeng and Fidan Kharrasov},
  title =        {YOLORT: A runtime stack for object detection on specialized accelerators},
  howpublished = {\url{https://github.com/zhiqwang/yolort}},
  year =         {2021}
}
```

## 🎓 Acknowledgement

- The implementation of `yolov5` borrow the code from [ultralytics](https://github.com/ultralytics/yolov5).
- This repo borrows the architecture design and part of the code from [torchvision](https://github.com/pytorch/vision).
