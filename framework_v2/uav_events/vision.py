"""Ordered, run-local vision adapters. The heavy dependencies are optional on replay."""

from __future__ import annotations

import math
import os
import threading
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path

import numpy as np

from uav_monitoring.config import PipelineConfig
from uav_monitoring.vision import UltralyticsBotSort, resolve_tracker_config


def _local_tracker(name: str):
    # Set before importing Ultralytics. Never fall back to downloading weights.
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics.utils import YAML, IterableSimpleNamespace

    path = Path(resolve_tracker_config(name))
    if name in {"bytetrack.yaml", "botsort.yaml"}:
        path = Path(str(files("ultralytics").joinpath("cfg", "trackers", name)))
    if not path.is_file():
        raise FileNotFoundError(path)
    options = IterableSimpleNamespace(**YAML.load(str(path)))
    if options.tracker_type not in {"bytetrack", "botsort"}:
        raise ValueError("Choose a BoT-SORT or ByteTrack configuration")
    return path.resolve(), options


class _Session:
    """Ultralytics uses a process-wide ID counter and resets it on construction.

    Save/restore this small piece of state even for interleaved sessions. Other
    stages (pose, projection, storage) do not acquire this lock.
    """
    _lock = threading.Lock()

    def __init__(self):
        self._count = 0
        self._last_frame = -1

    @contextmanager
    def use(self, frame_id: int | None = None):
        from ultralytics.trackers.basetrack import BaseTrack

        with self._lock:
            if frame_id is not None:
                if frame_id != self._last_frame + 1:
                    raise ValueError(f"Tracker expected frame {self._last_frame + 1}, got {frame_id}")
                self._last_frame = frame_id
            other = BaseTrack._count
            BaseTrack._count = self._count
            try:
                yield
            finally:
                self._count = BaseTrack._count
                BaseTrack._count = other


class Vision:
    """Original YOLO + BoT-SORT or ByteTrack. Instantiate once per recording."""

    def __init__(self, config: PipelineConfig):
        model = Path(config.model)
        if not model.is_file():
            raise FileNotFoundError(f"Local model weights required: {model}")
        tracker, options = _local_tracker(config.tracker)
        if getattr(options, "with_reid", False):
            raise ValueError("Use botsort_motion.yaml or bytetrack.yaml for offline tracking")
        self._session = _Session()
        self._confidence = config.confidence
        self._adapter = UltralyticsBotSort(
            str(model.resolve()), tracker=str(tracker), confidence=config.confidence,
            imgsz=config.imgsz, iou=config.iou, classes=config.classes, device=config.device,
            cpu_threads=config.cpu_threads, record_detector=True, annotate=False,
        )
        names = self._adapter._model.names
        self.class_ids = {label: int(i) for i, label in names.items()}
        if len(self.class_ids) != len(names):
            raise ValueError("Detector categories must be unique to cache raw detections")

    def __call__(self, frame_id: int, image: np.ndarray) -> tuple[list[dict], list[dict]]:
        with self._session.use(frame_id):
            detections, _ = self._adapter.track(image)
            boxes = self._adapter.detector_boxes
            if boxes is None:
                raise RuntimeError("Detector did not publish pre-tracking boxes")
            raw = [dict(row, class_id=self.class_ids[row["category"]]) for row in boxes]
        targets = []
        for detection in detections:
            if detection.confidence >= self._confidence:
                target = detection.as_dict()
                target["class"] = target.pop("class_name")
                targets.append(target)
        return raw, targets


def _unpack(row: dict, classes: dict[str, int]) -> tuple[int, float, list]:
    name = row["category"]
    class_id = row.get("class_id", classes.get(name))
    if type(class_id) is not int or class_id < 0 or classes.get(name, class_id) != class_id:
        raise ValueError(f"Missing or inconsistent class ID for {name!r}")
    box = list(row["bbox"])
    score = float(row["confidence"])
    if (len(box) != 4 or not all(map(math.isfinite, box)) or not 0 <= score <= 1 or
            box[0] > box[2] or box[1] > box[3]):
        raise ValueError("Invalid cached detection")
    return class_id, score, box


class Retracker:
    """Associate saved post-NMS detections with the original BGR frames.

    Version tested: ultralytics==8.4.159. Empty frames must still advance the
    tracker. A cache cannot restore boxes removed by the original score or NMS
    settings. Older records require an explicit category -> class_id mapping.
    """

    def __init__(self, config: PipelineConfig, class_ids: dict[str, int] | None = None):
        _, options = _local_tracker(config.tracker)
        if getattr(options, "with_reid", False):
            raise ValueError("Appearance features are not present in the detector cache")
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.track import TRACKER_MAP

        self._session = _Session()
        self._boxes = Boxes
        self._confidence = config.confidence
        self.class_ids = dict(class_ids or {})
        self._labels = {i: name for name, i in self.class_ids.items()}
        if len(self._labels) != len(self.class_ids):
            raise ValueError("Duplicate class ID")
        with self._session.use():
            self._tracker = TRACKER_MAP[options.tracker_type](args=options)

    def __call__(self, frame_id: int, image: np.ndarray,
                 detector_boxes: list[dict]) -> tuple[list[dict], list[dict]]:
        rows, raw = [], []
        for item in detector_boxes:
            cls, score, box = _unpack(item, self.class_ids)
            name = item["category"]
            if self._labels.setdefault(cls, name) != name:
                raise ValueError(f"Inconsistent label for class {cls}")
            self.class_ids[name] = cls
            rows.append([*box, score, cls])
            raw.append(dict(item, class_id=cls, bbox=box))
        height, width = image.shape[:2]
        boxes = self._boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), (height, width))
        with self._session.use(frame_id):
            tracks = self._tracker.update(boxes, image)
        # Match Ultralytics' on_predict_postprocess_end: when no tracks have
        # been confirmed it leaves detector boxes in the result with ID null.
        if not len(tracks):
            return raw, [
                {"tracking_id": None, "class_id": row["class_id"], "class": row["category"],
                 "confidence": row["confidence"], "bbox": dict(zip(("x1", "y1", "x2", "y2"), row["bbox"]))}
                for row in raw if row["confidence"] >= self._confidence
            ]
        targets = []
        for x1, y1, x2, y2, track_id, score, cls, _ in tracks.tolist():
            if score < self._confidence:
                continue
            # Live Results.update clips filtered coordinates to the image.
            targets.append({
                "tracking_id": int(track_id), "class_id": int(cls), "class": self._labels[int(cls)],
                "confidence": score,
                "bbox": dict(x1=max(0., min(x1, width)), y1=max(0., min(y1, height)),
                             x2=max(0., min(x2, width)), y2=max(0., min(y2, height))),
            })
        return raw, targets
