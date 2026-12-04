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
    """Resolve the project's packaged appearance-enabled BoT-SORT profile."""

    if tracker == "botsort_reid.yaml":
        return str(
            files("uav_monitoring").joinpath("configs", "botsort_reid.yaml")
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
        iou: float = 0.70,
        device: str | None = None,
        classes: Sequence[int] | None = None,
        image_size: int | None = None,
        weak_fallback_below: float | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on optional runtime
            raise RuntimeError(
                "Ultralytics is required for video processing. Install the "
                "project dependencies with `pip install -e .`."
            ) from exc

        self._model = YOLO(model)
        self._tracker = resolve_tracker_config(tracker)
        self._confidence = confidence
        self._iou = iou
        self._device = device
        self._classes = list(classes) if classes is not None else None
        self._image_size = image_size
        self._weak_fallback_below = weak_fallback_below
        self._weak_candidates: list[TrackedDetection] = []
        if weak_fallback_below is not None:
            # Ultralytics adds its tracking callback on the first track() call.
            # Capture low-score boxes from the same forward pass before association.
            self._model.add_callback("on_predict_postprocess_end", self._capture_weak_candidates)

    def _capture_weak_candidates(self, predictor):
        if predictor.results:
            self._weak_candidates = [
                item for item in self._observations(predictor.results[0])
                if item.confidence < self._weak_fallback_below
            ]

    def track(
        self, frame: np.ndarray
    ) -> tuple[list[TrackedDetection], np.ndarray]:
        """Track a BGR frame and return structured detections and annotation."""

        kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self._tracker,
            "conf": self._confidence,
            "iou": self._iou,
            "verbose": False,
        }
        if self._device:
            kwargs["device"] = self._device
        if self._classes is not None:
            kwargs["classes"] = self._classes
        if self._image_size is not None:
            kwargs["imgsz"] = self._image_size

        self._weak_candidates = []
        results = self._model.track(frame, **kwargs)
        if not results:
            return [], frame.copy()

        result = results[0]
        return self._observations(result) + self._weak_candidates, result.plot()

    @staticmethod
    def _observations(result) -> list[TrackedDetection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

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
        return detections
