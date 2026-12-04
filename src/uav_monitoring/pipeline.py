"""End-to-end recorded-video monitoring pipeline."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import PipelineConfig
from .models import TrackedDetection
from .vision import UltralyticsBotSort


class FrameTracker(Protocol):
    """Structural interface used to inject a tracker in automated tests."""

    def track(
        self, frame: np.ndarray
    ) -> tuple[list[TrackedDetection], np.ndarray]: ...


FrameCallback = Callable[[dict[str, Any], bytes | None], None]


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    frames_read: int
    frames_processed: int
    target_observations: int
    elapsed_s: float
    average_processing_fps: float
    stopped: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "as_dict"):
        return dict(value.as_dict())
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return dict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} as a mapping")


class VideoPipeline:
    """Connect video decoding, BoT-SORT, sync, and flat-ground geolocation."""

    def __init__(
        self, config: PipelineConfig, *, tracker: FrameTracker | None = None
    ) -> None:
        self.config = config
        self._tracker = tracker

    def run(
        self,
        *,
        on_frame: FrameCallback | None = None,
        encode_jpeg: bool = False,
        stop_event: threading.Event | None = None,
    ) -> PipelineSummary:
        """Process the configured video to completion.

        ``on_frame`` is invoked synchronously in the processing thread. Its
        snapshot is already JSON serializable. When ``encode_jpeg`` is true,
        the second argument contains the annotated frame as JPEG bytes.
        """

        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise RuntimeError(
                "OpenCV is required for video processing. Install the project "
                "dependencies with `pip install -e .`."
            ) from exc

        from .geolocation import CameraModel, FlatGroundGeolocator
        from .telemetry import TelemetrySeries

        self.config.validate()
        continuity = None
        if self.config.track_continuity:
            from .track_continuity import TrackContinuity, annotate_continuity

            continuity = TrackContinuity(self.config.confidence, self.config.road_bearing_deg)
        telemetry = (TelemetrySeries.from_csv(self.config.telemetry_path)
                     if self.config.telemetry_path is not None else None)
        tracker = self._tracker or UltralyticsBotSort(
            self.config.model,
            tracker=self.config.tracker,
            confidence=min(0.10, self.config.confidence) if continuity else self.config.confidence,
            iou=self.config.iou,
            device=self.config.device,
            classes=self.config.classes,
            image_size=self.config.image_size,
            weak_fallback_below=self.config.confidence if continuity else None,
        )

        capture = cv2.VideoCapture(str(self.config.video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {self.config.video_path}")

        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(source_fps) or source_fps <= 0.0:
            source_fps = 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("Video reports invalid frame dimensions")

        geolocator = None
        if telemetry is not None:
            calibration={}
            if self.config.camera_calibration_path is not None:
                camera,calibration=CameraModel.from_json(self.config.camera_calibration_path,width,height)
            else:
                camera = CameraModel.from_fov(
                    width, height, self.config.horizontal_fov_deg, self.config.vertical_fov_deg,
                )
            geolocator = FlatGroundGeolocator(camera,
                camera_to_body_frd=calibration.get('camera_to_body_frd'),
                camera_translation_body_frd_m=calibration.get('camera_translation_body_frd_m'),
                surface_height_m=self.config.surface_height_m,
                terrain_grade_north=self.config.terrain_grade_north,
                terrain_grade_east=self.config.terrain_grade_east)
        from .trajectory import GeoTrackFilter, local_offset
        geo_filter=GeoTrackFilter() if self.config.filter_geolocation else None
        map_registrar=None
        map_filter=GeoTrackFilter() if self.config.filter_geolocation else None
        if self.config.reference_map_path is not None:
            from .map_registration import MapRegistrar,LoFTRMapRegistrar
            map_registrar=(LoFTRMapRegistrar(self.config.reference_map_path,self.config.map_weights_path)
                           if self.config.map_matcher=='loftr' else MapRegistrar(self.config.reference_map_path))

        writer = None
        json_file = None
        start = time.perf_counter()
        frames_read = 0
        frames_processed = 0
        observations = 0
        stopped = False

        try:
            if self.config.output_jsonl is not None:
                self.config.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
                json_file = self.config.output_jsonl.open(
                    "w", encoding="utf-8", newline="\n"
                )
            if self.config.output_video is not None:
                self.config.output_video.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(self.config.output_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps / self.config.frame_stride,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not create output video: {self.config.output_video}"
                    )

            while True:
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                ok, frame = capture.read()
                if not ok:
                    break

                frame_id = frames_read
                frames_read += 1
                if frame_id % self.config.frame_stride != 0:
                    self._pace(start, frames_read, source_fps, stop_event)
                    continue

                timestamp_s = self._video_timestamp(
                    capture, cv2, frame_id, source_fps
                )
                sample = None
                sync = {"status": "no_telemetry"}
                if telemetry is not None:
                    try:
                        sample = telemetry.interpolate(timestamp_s, max_gap_s=self.config.max_sync_gap_s)
                        sync = {"status": "interpolated", "timestamp": timestamp_s,
                                "clock": "video_relative_seconds"}
                    except LookupError as exc:
                        sync = {"status": "unavailable", "reason": str(exc)}

                frame_started = time.perf_counter()
                detections, annotated = tracker.track(frame)
                if continuity is None:
                    detections = [d for d in detections if d.confidence >= self.config.confidence]
                targets = self._geolocate_targets(
                    detections,
                    geolocator,
                    sample,
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    anchor=self.config.geolocation_anchor,
                )
                if continuity is not None:
                    project = None
                    if sample is not None:
                        def project(ground, movement):
                            east, north = local_offset(*ground, (sample.latitude, sample.longitude)) + movement
                            return geolocator.pixel_at_ground_offset(north, east, sample)

                    targets, weak, predicted = continuity.update(targets, timestamp_s, project=project)
                    annotated = annotate_continuity(cv2, frame, targets, weak, predicted)
                if geo_filter is not None:
                    geo_filter.prune(timestamp_s)
                    for target in targets:
                        if target['latitude'] is not None:
                            target['filtered_geolocation']=geo_filter.update(target['tracking_id'],timestamp_s,
                                                       target['latitude'],target['longitude'])
                if map_registrar is not None:
                    try:
                        if sample is None: raise ValueError('Map search requires drone position')
                        solution=map_registrar.register(frame,sample.latitude,sample.longitude,yaw_deg=sample.yaw)
                        sync['map_registration']={'status':'accepted',**solution.diagnostics}
                    except ValueError as exc:
                        sync['map_registration']={'status':'rejected','reason':str(exc)}
                    else:
                        if map_filter is not None: map_filter.prune(timestamp_s)
                        for target in targets:
                            u,v=target['geolocation_pixel']['u'],target['geolocation_pixel']['v']
                            target['map_geolocation']=solution.locate(u,v)
                            if map_filter is not None:
                                target['map_filtered_geolocation']=map_filter.update(target['tracking_id'],timestamp_s,
                                                      **target['map_geolocation'])
                frame_elapsed = time.perf_counter() - frame_started
                frames_processed += 1
                observations += len(targets)

                record: dict[str, Any] = {
                    "frame_id": frame_id,
                    "timestamp": timestamp_s,
                    "processing_fps": (
                        1.0 / frame_elapsed if frame_elapsed > 0.0 else None
                    ),
                    "uav": _as_dict(sample) if sample is not None else {},
                    "targets": targets,
                    "synchronization": sync,
                }
                if continuity is not None:
                    record["weak_track_observations"] = weak
                    record["track_predictions"] = predicted
                if geolocator is not None and (self.config.terrain_grade_north or self.config.terrain_grade_east):
                    record["projection_surface"] = {
                        "grade_north": self.config.terrain_grade_north,
                        "grade_east": self.config.terrain_grade_east,
                        "height_above_ground_m": self.config.surface_height_m,
                    }

                if json_file is not None:
                    json_file.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    json_file.flush()
                if writer is not None:
                    writer.write(annotated)

                jpeg: bytes | None = None
                if encode_jpeg:
                    encoded, buffer = cv2.imencode(".jpg", annotated)
                    if encoded:
                        jpeg = buffer.tobytes()
                if on_frame is not None:
                    on_frame(record, jpeg)

                if self.config.show:
                    cv2.imshow("UAV AI Monitoring", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stopped = True
                        break
                self._pace(start, frames_read, source_fps, stop_event)
        finally:
            if map_registrar is not None: map_registrar.close()
            capture.release()
            if writer is not None:
                writer.release()
            if json_file is not None:
                json_file.close()
            if self.config.show:
                cv2.destroyAllWindows()

        elapsed = time.perf_counter() - start
        return PipelineSummary(
            frames_read=frames_read,
            frames_processed=frames_processed,
            target_observations=observations,
            elapsed_s=elapsed,
            average_processing_fps=(frames_processed / elapsed if elapsed > 0 else 0.0),
            stopped=stopped,
        )

    @staticmethod
    def _video_timestamp(capture: Any, cv2: Any, frame_id: int, fps: float) -> float:
        position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        if math.isfinite(position_ms) and position_ms > 0.0:
            return position_ms / 1000.0
        return frame_id / fps

    def _pace(
        self,
        start: float,
        frames_read: int,
        source_fps: float,
        stop_event: threading.Event | None,
    ) -> None:
        if not self.config.realtime:
            return
        delay = (frames_read / source_fps) - (time.perf_counter() - start)
        if delay <= 0.0:
            return
        if stop_event is None:
            time.sleep(delay)
        else:
            stop_event.wait(delay)

    @staticmethod
    def _geolocate_targets(
        detections: list[TrackedDetection],
        geolocator: Any,
        sample: Any,
        *,
        frame_id: int,
        timestamp_s: float,
        anchor: str = 'center',
    ) -> list[dict[str, Any]]:
        targets: list[dict[str, Any]] = []
        for detection in detections:
            u, v = detection.bbox.center
            if anchor=='bottom_center': v=detection.bbox.y2
            target = {
                "tracking_id": detection.tracking_id,
                "class_id": detection.class_id,
                "class": detection.class_name,
                "confidence": detection.confidence,
                "bbox": detection.bbox.as_dict(),
                "frame_id": frame_id,
                "timestamp": timestamp_s,
                "geolocation_pixel": {'u':u,'v':v,'anchor':anchor},
            }
            try:
                if sample is None:
                    raise ValueError("No synchronized telemetry for this frame")
                location = geolocator.locate(u, v, sample)
            except ValueError as exc:
                target.update(
                    {
                        "latitude": None,
                        "longitude": None,
                        "geolocation_error": str(exc),
                    }
                )
            else:
                target.update(_as_dict(location))
            targets.append(target)
        return targets
