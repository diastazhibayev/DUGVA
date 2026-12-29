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
from .uncertainty import Noise, estimate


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
    frames_expected: int | None
    timestamp_errors: int
    integrity_error: str | None

    @property
    def status(self) -> str:
        if self.stopped:
            return "stopped"
        return "incomplete" if self.integrity_error else "finished"

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "status": self.status}

    def require_complete(self) -> None:
        """Gate scientific scoring even if the caller forgot to enable strict mode."""
        if self.stopped:
            raise RuntimeError("Recording processing was stopped")
        if self.integrity_error:
            raise RuntimeError(self.integrity_error)
        if self.frames_expected is None or self.timestamp_errors:
            raise RuntimeError("Recording frame count or timestamps could not be verified")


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

        self.config.validate(extra_inputs=getattr(self._tracker, "input_paths", ()))
        telemetry = (TelemetrySeries.from_csv(self.config.telemetry_path, strict=self.config.strict)
                     if self.config.telemetry_path is not None else None)
        noise = Noise.load(self.config.uncertainty_path) if self.config.uncertainty_path else None
        tracker = self._tracker or UltralyticsBotSort(
            self.config.model,
            tracker=self.config.tracker,
            confidence=self.config.confidence,
            imgsz=self.config.imgsz,
            record_detector=self.config.record_detector,
            iou=self.config.iou,
            device=self.config.device,
            cpu_threads=self.config.cpu_threads,
            annotate=self.config.output_video is not None or encode_jpeg or self.config.show,
            classes=self.config.classes,
        )

        capture = cv2.VideoCapture(str(self.config.video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open video: {self.config.video_path}")

        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        expected = int(count) if count > 0 and count.is_integer() else None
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
                ground_gradient_ne=calibration.get('ground_gradient_ne', (0., 0.)),
                surface_height_m=self.config.surface_height_m)
        from .trajectory import GeoTrackFilter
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
        timestamp_errors = 0
        last_timestamp_s = None
        integrity_error = None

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
                try:
                    ok, frame = capture.read()
                except cv2.error as exc:
                    integrity_error = f"Decoder failed at frame {frames_read}: {exc}"
                    break
                if not ok:
                    stopped = stop_event is not None and stop_event.is_set()
                    break
                if frame is None or frame.shape[:2] != (height, width):
                    integrity_error = f"Missing or malformed image at frame {frames_read}"
                    break

                frame_id = frames_read
                frames_read += 1
                # Validate skipped frames too. Do not use an estimated FPS clock
                # for telemetry, even if that clock would look monotonic.
                time_error = None
                try:
                    timestamp_s = self._video_timestamp(capture, cv2, frame_id, source_fps)
                    if last_timestamp_s is not None and timestamp_s <= last_timestamp_s:
                        raise ValueError(
                            f"Non-increasing video timestamp {timestamp_s} after {last_timestamp_s}"
                        )
                    last_timestamp_s = timestamp_s
                except (ValueError, cv2.error) as exc:
                    time_error = str(exc)
                    timestamp_s = None
                    timestamp_errors += 1
                if frame_id % self.config.frame_stride != 0:
                    self._pace(start, frames_read, source_fps, stop_event)
                    continue

                sample = None
                sync = {"status": "no_telemetry"}
                if time_error is not None:
                    sync = {"status": "unavailable", "reason": time_error,
                            "code": "invalid_video_timestamp"}
                elif telemetry is not None:
                    try:
                        sample = telemetry.interpolate(timestamp_s, max_gap_s=self.config.max_sync_gap_s)
                        sync = {"status": "interpolated", "timestamp": timestamp_s,
                                "clock": "video_relative_seconds"}
                    except LookupError as exc:
                        sync = {"status": "unavailable", "reason": str(exc)}

                frame_started = time.perf_counter()
                detections, annotated = tracker.track(frame)
                detections = [d for d in detections if d.confidence >= self.config.confidence]
                targets = self._geolocate_targets(
                    detections,
                    geolocator,
                    sample,
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    anchor=self.config.geolocation_anchor,
                    noise=noise, series=telemetry, max_gap=self.config.max_sync_gap_s,
                )
                if geo_filter is not None and timestamp_s is not None:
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

                if self.config.record_detector:
                    record['detector_boxes'] = tracker.detector_boxes
                    if record['detector_boxes'] is None:
                        raise RuntimeError('Missing pre-tracking detections')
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
                    cv2.imshow("Development of an Al-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video", annotated)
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
        if not stopped and integrity_error is None:
            if frames_read == 0:
                integrity_error = "Video contains no decodable frames"
            elif expected is not None and frames_read != expected:
                integrity_error = f"Decoded {frames_read} frames, expected {expected}"
            elif self.config.strict and expected is None:
                integrity_error = "Video frame count unavailable in strict mode"
            elif self.config.strict and timestamp_errors:
                integrity_error = f"Invalid timestamps on {timestamp_errors} decoded frames"
        return PipelineSummary(
            frames_read=frames_read,
            frames_processed=frames_processed,
            target_observations=observations,
            elapsed_s=elapsed,
            average_processing_fps=(frames_processed / elapsed if elapsed > 0 else 0.0),
            stopped=stopped,
            frames_expected=expected,
            timestamp_errors=timestamp_errors,
            integrity_error=integrity_error,
        )

    @staticmethod
    def _video_timestamp(capture: Any, cv2: Any, frame_id: int, fps: float) -> float:
        position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
        if not math.isfinite(position_ms) or position_ms < 0 or (position_ms == 0 and frame_id > 0):
            raise ValueError(f"Invalid video timestamp at frame {frame_id}: {position_ms} ms")
        return position_ms / 1000.0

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
        timestamp_s: float | None,
        anchor: str = 'center',
        noise=None, series=None, max_gap=.5,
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
                if noise is not None:
                    try:
                        target['uncertainty'] = estimate(geolocator, u, v, sample, noise, series, max_gap)
                    except (ValueError, LookupError, OverflowError) as exc:
                        target['uncertainty'] = None
                        target['uncertainty_error'] = str(exc)
            targets.append(target)
        return targets
