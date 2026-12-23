Install yolort
==============

.. _required:

This source tree requires Python 3.12+, PyTorch 2.12.1+ and TorchVision 0.27.1+.
We recommend Python 3.14 with PyTorch 2.16.0 and TorchVision 0.29.2.
Choose wheels for your platform using the
`PyTorch installer <https://pytorch.org/get-started/locally/>`_.

For a Linux CPU environment, install the development version from the repository root.

.. code-block:: shell

   python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
   python -m pip install -e .

To install the latest published release, run ``python -m pip install -U yolort``.

.. _optional:

Optional packages
-----------------

Install ``pycocotools`` for COCO evaluation. ONNX export uses opset 18 or newer.
For inference with ONNX Runtime and image paths, install the runtime and OpenCV.

.. code-block:: shell

   python -m pip install pycocotools onnxruntime opencv-python-headless
