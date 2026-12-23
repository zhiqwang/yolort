import sys
from pathlib import Path
from unittest.mock import patch

import onnx
import pytest
import torch
from onnx import helper, TensorProto
from tools.export_model import cli_main
from yolort.relay.trt_graphsurgeon import YOLOTRTGraphSurgeon
from yolort.runtime.trt_helper import export_tensorrt_engine
from yolort.v5 import Model


def test_existing_onnx_batch_and_output_paths(tmp_path):
    pytest.importorskip("onnx_graphsurgeon")
    path = tmp_path / "model.onnx"
    inputs = helper.make_tensor_value_info("images", TensorProto.FLOAT, [3, 100, 7])
    outputs = helper.make_tensor_value_info("predictions", TensorProto.FLOAT, [3, 100, 7])
    node = helper.make_node("Sigmoid", ["images"], ["predictions"])
    graph = helper.make_graph([node], "raw", [inputs], [outputs])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)]), path)
    before = path.read_bytes()
    with patch("yolort.runtime.trt_helper.EngineBuilder") as builder:
        export_tensorrt_engine(path, detections_per_img=12)
        builder.return_value.create_network.assert_called_once_with(str(tmp_path / "model.trt.onnx"))
    assert path.read_bytes() == before
    graph = onnx.load(tmp_path / "model.trt.onnx").graph
    assert graph.node[-1].op_type == "EfficientNMS_TRT"
    assert [d.dim_value for d in graph.output[1].type.tensor_type.shape.dim] == [3, 12, 4]
    with pytest.raises(ValueError, match="distinct"):
        export_tensorrt_engine(path, onnx_path=str(path))


def test_checkpoint_does_not_overwrite_onnx(tmp_path):
    pytest.importorskip("onnx_graphsurgeon")
    cfg = Path(__file__).resolve().parents[1] / "yolort/v5/models/yolov5n.yaml"
    path = tmp_path / "model.pt"
    torch.save({"model": Model(str(cfg), nc=2)}, path)
    existing = path.with_suffix(".onnx")
    existing.write_bytes(b"existing ONNX Runtime model")
    graph = YOLOTRTGraphSurgeon(path, input_sample=torch.rand(2, 3, 64, 64))
    assert graph.batch_size == 2
    assert existing.read_bytes() == b"existing ONNX Runtime model"


def test_cli_separates_exports_and_forwards_simplify(tmp_path, monkeypatch):
    path = tmp_path / "model.pt"
    path.touch()
    output = tmp_path / "custom.onnx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_model",
            "--checkpoint_path",
            str(path),
            "--onnx_path",
            str(output),
            "--include",
            "onnx",
            "engine",
            "--simplify",
        ],
    )
    with patch("yolort.runtime.ort_helper.export_onnx") as ort, patch(
        "yolort.runtime.trt_helper.export_tensorrt_engine"
    ) as trt:
        cli_main()
    assert ort.call_args[0][0] == str(output)
    assert trt.call_args[1]["onnx_path"] == str(tmp_path / "custom.trt.onnx")
    assert ort.call_args[1]["simplify"] and trt.call_args[1]["simplify"]

    # Detect a collision before writing either model.
    monkeypatch.setattr(sys, "argv", sys.argv + ["--trt_path", str(output)])
    with patch("yolort.runtime.ort_helper.export_onnx") as ort, pytest.raises(SystemExit):
        cli_main()
    ort.assert_not_called()
