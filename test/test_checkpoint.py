import hashlib
from pathlib import Path

import pytest
import torch
from yolort.models import YOLOv5
from yolort.v5 import attempt_download, Model
from yolort.v5.utils.downloads import safe_download


def test_release_download_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("model.pt")
    previous = b"previous release" * 10000
    path.write_bytes(previous)
    calls = []

    def fail_download(url, output, hash_prefix):
        calls.append((url, hash_prefix))
        Path(output).write_bytes(b"incomplete")
        raise OSError("connection lost")

    monkeypatch.setattr("yolort.v5.utils.downloads.download_url_to_file", fail_download)
    url = "https://example.org/v6.0/model.pt"
    with pytest.raises(RuntimeError, match="Failed to download"):
        attempt_download(url, hash_prefix="12345678")
    assert calls == [(url, "12345678")] * 2
    assert path.read_bytes() == previous
    assert attempt_download(url, hash_prefix=hashlib.sha256(previous).hexdigest()[:8]) == path.name
    assert len(calls) == 2


def test_download_validates_retry(tmp_path):
    release = tmp_path / "source.pt"
    release.write_bytes(b"wrong release")
    target = tmp_path / "model.pt"
    with pytest.raises(RuntimeError, match="Failed to download"):
        safe_download(target, release.as_uri(), hash_prefix="12345678")
    assert not target.exists()
    with pytest.raises(RuntimeError, match="Failed to download"):
        safe_download(target, release.as_uri(), min_bytes=100)
    assert not target.exists()
    safe_download(target, release.as_uri())
    assert target.read_bytes() == release.read_bytes()


@pytest.mark.parametrize("config,stride", [("yolov5n.yaml", 32), ("hub/yolov5n6.yaml", 64)])
def test_local_checkpoint(tmp_path, config, stride):
    cfg = Path(__file__).resolve().parents[1] / "yolort/v5/models" / config
    checkpoint = tmp_path / "model.pt"
    torch.save({"model": Model(str(cfg), nc=3)}, checkpoint)

    model = YOLOv5.load_from_yolov5(str(checkpoint), size=(128, 128)).eval()
    assert model.num_classes == 3
    assert model.transform.size_divisible == stride
    assert model.model.compute_loss.strides == ([8, 16, 32] if stride == 32 else [8, 16, 32, 64])
    assert model.model.compute_loss.ssi == 1
    images = [torch.rand(3, 96, 128)]
    with torch.no_grad():
        result = model(images)
    assert len(result) == 1
    assert set(result[0]) == {"boxes", "scores", "labels"}
    assert result[0]["boxes"].shape == (len(result[0]["scores"]), 4)

    custom = YOLOv5.load_from_yolov5(str(checkpoint), size_divisible=128)
    assert custom.transform.size_divisible == 128
