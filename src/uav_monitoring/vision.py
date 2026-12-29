"""Ultralytics YOLO and BoT-SORT adapter.

The heavyweight dependency is imported lazily so telemetry/geolocation tests
and the API can run without loading PyTorch.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from typing import Any

import numpy as np

from .models import BoundingBox, TrackedDetection


def resolve_tracker_config(tracker: str) -> str:
    """Resolve packaged BoT-SORT profiles or pass through a custom path."""

    if tracker in ("botsort_reid.yaml", "botsort_motion.yaml"):
        return str(
            files("uav_monitoring").joinpath("configs", tracker)
        )
    return tracker


class UltralyticsBotSort:
    """Run YOLO detections through Ultralytics' BoT-SORT integration."""

    def __init__(
        self,
        model: str,
        *,
        tracker: str = "botsort_reid.yaml",
        confidence: float = 0.30,
        imgsz: int = 640,
        record_detector: bool = False,
        iou: float = 0.70,
        device: str | None = None,
        cpu_threads: int | None = None,
        annotate: bool = True,
        classes: Sequence[int] | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError(
                "Ultralytics is required for video processing. Install the "
                "project dependencies with `pip install -e .`."
            ) from exc

        self._model = YOLO(model)
        self._annotate = annotate
        if cpu_threads is not None:
            import torch

            # Ultralytics can change the process-wide thread count on CPU
            # device selection. Apply the requested count after that step.
            def configure_threads(_predictor):
                if torch.get_num_threads() != cpu_threads:
                    torch.set_num_threads(cpu_threads)

            self._model.add_callback("on_predict_start", configure_threads)
            device = "cpu"
        self.detector_boxes = None
        if record_detector:
            # Registered before model.track installs its own postprocessing callback.
            self._model.add_callback("on_predict_postprocess_end", self._save_detector)
        self._tracker = resolve_tracker_config(tracker)
        self._confidence = confidence
        self._imgsz = imgsz
        self._iou = iou
        self._device = device
        self._classes = list(classes) if classes is not None else None

    def _save_detector(self, predictor):
        result, = predictor.results
        if result.boxes.is_track:
            raise RuntimeError("Expected detections before tracking")
        self.detector_boxes = [
            dict(bbox=row[:4], confidence=row[4], category=result.names[int(row[5])])
            for row in result.boxes.data.cpu().tolist()
        ]

    def track(
        self, frame: np.ndarray
    ) -> tuple[list[TrackedDetection], np.ndarray]:
        """Track a BGR frame and return structured detections and annotation."""

        kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self._tracker,
            "conf": self._confidence,
            "imgsz": self._imgsz,
            "iou": self._iou,
            "verbose": False,
        }
        if self._device:
            kwargs["device"] = self._device
        if self._classes is not None:
            kwargs["classes"] = self._classes

        self.detector_boxes = None
        results = self._model.track(frame, **kwargs)
        if not results:
            return [], frame.copy() if self._annotate else frame

        result = results[0]
        annotated = result.plot() if self._annotate else frame
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return [], annotated

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        if boxes.id is None:
            track_ids: list[int | None] = [None] * len(boxes)
        else:
            track_ids = [
                int(value) for value in boxes.id.detach().cpu().numpy().tolist()
            ]

        detections: list[TrackedDetection] = []
        for coordinates, score, class_id, track_id in zip(
            xyxy, confidences, class_ids, track_ids, strict=True
        ):
            names = result.names
            if isinstance(names, dict):
                class_name = str(names.get(int(class_id), class_id))
            else:
                class_name = str(names[int(class_id)])
            detections.append(
                TrackedDetection(
                    tracking_id=track_id,
                    class_id=int(class_id),
                    class_name=class_name,
                    confidence=float(score),
                    bbox=BoundingBox(*(float(value) for value in coordinates)),
                )
            )
        return detections, annotated
