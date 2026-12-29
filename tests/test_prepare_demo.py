"""Exercise demo setup offline, including the actual MP4 encoder and decoder."""

import csv
import hashlib
import io
from unittest.mock import patch

import cv2
import pytest

from scripts import prepare_demo as demo


def test_demo_offline_repeat(tmp_path, monkeypatch):
    weights = b"test checkpoint"
    monkeypatch.setattr(demo, "SHA256", hashlib.sha256(weights).hexdigest())
    with patch.object(demo, "urlopen", return_value=io.BytesIO(weights)) as download:
        demo.prepare(tmp_path)
        modified = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
        demo.prepare(tmp_path)
        download.assert_called_once_with(demo.URL, timeout=90)
    assert modified == {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert (tmp_path / "yolo11n.pt").read_bytes() == weights
    with (tmp_path / "telemetry.csv").open(newline="") as stream:
        poses = list(csv.DictReader(stream))
    assert [float(row["timestamp"]) for row in poses] == [i / 10 for i in range(11)]
    video = cv2.VideoCapture(str(tmp_path / "bus.mp4"))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 10
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 10
        assert video.read()[1].shape == (640, 480, 3)
    finally:
        video.release()


def test_wrong_download_is_never_saved(tmp_path):
    with patch.object(demo, "urlopen", return_value=io.BytesIO(b"bad response")):
        with pytest.raises(ValueError, match="SHA-256"):
            demo.ensure_weights(tmp_path / "yolo11n.pt")
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["yolo11n.pt", "bus.mp4", "telemetry.csv"])
def test_personal_files_are_never_replaced(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"personal file")
    with patch.object(demo, "urlopen", side_effect=AssertionError("unexpected network")):
        with pytest.raises(ValueError):
            demo.prepare(tmp_path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"personal file"
