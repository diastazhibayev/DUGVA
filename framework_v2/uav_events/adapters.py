"""Recorded inputs and projection. No OpenCV or inference dependency on replay."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from uav_monitoring.config import PipelineConfig
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.models import BoundingBox
from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries
from uav_monitoring.trajectory import GeoTrackFilter
from uav_monitoring.uncertainty import Noise, estimate

from .engine import Incomplete
from .vision import Retracker, Vision

__all__ = ["VideoSource", "Vision", "Retracker", "Pose", "Projector"]


class VideoSource:
    """One pass in decoder order. FPS is for playback, never for dating a pose."""

    def __init__(self, config: PipelineConfig):
        if config.frame_stride != 1:
            raise ValueError("Every source frame is required (frame_stride=1)")
        if not config.video_path.is_file():
            raise FileNotFoundError(config.video_path)
        import cv2

        self._cv = cv2
        self._strict = config.strict
        self._capture = cap = cv2.VideoCapture(str(config.video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {config.video_path}")
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if min(self.width, self.height) <= 0:
                raise Incomplete("Invalid frame dimensions")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
            count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.expected = int(count) if count.is_integer() and count > 0 else None
            if self._strict and self.expected is None:
                raise Incomplete("Strict analysis requires a declared frame count")
        except Exception:
            self.close()
            raise

    def __iter__(self) -> Iterator[tuple[int, float | None, np.ndarray]]:
        last = -1.0
        index = 0
        cv = self._cv
        try:
            while True:
                try:
                    ok, image = self._capture.read()
                except cv.error as exc:
                    raise Incomplete(f"Decoder failed at frame {index}") from exc
                if not ok:
                    break
                if image is None or image.shape[:2] != (self.height, self.width):
                    raise Incomplete(f"Bad image at frame {index}")
                try:
                    t = float(self._capture.get(cv.CAP_PROP_POS_MSEC)) / 1000.0
                except cv.error:
                    t = math.nan
                if not math.isfinite(t) or t < 0 or t <= last or (index and t == 0):
                    if self._strict:
                        raise Incomplete(f"Invalid timestamp at frame {index}")
                    t = None
                else:
                    last = t
                yield index, t, image
                index += 1
            if index == 0 or self.expected is not None and index != self.expected:
                raise Incomplete(f"Decoded {index} frames, expected {self.expected}")
        finally:
            self.close()

    def close(self) -> None:
        self._capture.release()


def _pose_sample(values: dict, relative: bool) -> TelemetrySample:
    # The projection library requires a geographic origin. In relative mode the
    # zero origin is internal only, and remains fixed during interpolation.
    return TelemetrySample(
        timestamp=values["timestamp"],
        latitude=0.0 if relative else values["latitude"],
        longitude=0.0 if relative else values["longitude"],
        altitude=values["altitude"], roll=values["roll"],
        pitch=values["pitch"], yaw=values["yaw"],
    )


def _load_poses(config: PipelineConfig, relative: bool) -> TelemetrySeries | None:
    path = config.telemetry_path
    if path is None:
        return None
    if not relative:
        return TelemetrySeries.from_csv(path, strict=config.strict)
    required = ("timestamp", "altitude", "roll", "pitch", "yaw")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Relative telemetry missing {sorted(missing)}")
        samples = []
        for line, row in enumerate(reader, 2):
            try:
                sample = _pose_sample({k: float(row[k]) for k in required}, True)
                if config.strict and samples and sample.timestamp <= samples[-1].timestamp:
                    raise ValueError("Timestamps must strictly increase in source order")
                samples.append(sample)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid attitude at {path}:{line}: {exc}") from exc
    return TelemetrySeries(samples)


class Pose:
    """Stateless, safe for parallel lookups on a shared source time axis."""

    def __init__(self, config: PipelineConfig, relative: bool = False):
        self.relative = relative
        self.max_gap = config.max_sync_gap_s
        self.series = _load_poses(config, relative)

    def __call__(self, frame_id: int, timestamp: float | None) -> tuple[dict, dict]:
        if timestamp is None or not math.isfinite(timestamp) or timestamp < 0:
            return {}, dict(status="unavailable", code="invalid_video_timestamp",
                            reason=f"Invalid timestamp for frame {frame_id}")
        if self.series is None:
            return {}, {"status": "no_telemetry"}
        try:
            sample = self.series.interpolate(timestamp, max_gap_s=self.max_gap)
        except LookupError as exc:
            return {}, dict(status="unavailable", reason=str(exc))
        uav = sample.as_dict()
        if self.relative:
            del uav["latitude"], uav["longitude"]
        return uav, dict(status="interpolated", timestamp=timestamp, clock="video_relative_seconds")


def _geometry(config: PipelineConfig, width: int, height: int) -> FlatGroundGeolocator | None:
    mounting = {}
    if config.camera_calibration_path is not None:
        camera, mounting = CameraModel.from_json(config.camera_calibration_path, width, height)
    elif config.horizontal_fov_deg is not None and config.vertical_fov_deg is not None:
        camera = CameraModel.from_fov(width, height, config.horizontal_fov_deg, config.vertical_fov_deg)
    elif config.telemetry_path is not None:
        raise ValueError("Provide a calibration file or both camera FOV angles")
    else:
        return None
    return FlatGroundGeolocator(
        camera, camera_to_body_frd=mounting.get("camera_to_body_frd"),
        camera_translation_body_frd_m=mounting.get("camera_translation_body_frd_m"),
        ground_gradient_ne=mounting.get("ground_gradient_ne", (0.0, 0.0)),
        surface_height_m=config.surface_height_m,
    )


class Projector:
    """Project current observations only; never reuse coordinates from cached tracks.

    Calls to point() do not update the causal filter, so manual annotations never
    change a track. Relative measurements have no fixed origin across frames.
    """

    def __init__(self, config: PipelineConfig, width: int, height: int, relative: bool = False,
                 *, pose: Pose | None = None):
        if config.geolocation_anchor not in ("center", "bottom_center"):
            raise ValueError("Unknown anchor")
        if pose is not None and pose.relative != relative:
            raise ValueError("Pose and projection modes differ")
        self.width, self.height = width, height
        self.relative = relative
        self.anchor = config.geolocation_anchor
        self.geo = _geometry(config, width, height)
        self.max_gap = config.max_sync_gap_s
        self.noise = Noise.load(config.uncertainty_path) if config.uncertainty_path else None
        if relative and self.noise:
            self.noise = replace(self.noise, north_m=0.0, east_m=0.0)
        self.series = None
        if self.noise and self.noise.time_s:
            self.series = pose.series if pose else _load_poses(config, relative)
        self.filter = GeoTrackFilter() if config.filter_geolocation and not relative else None
        self._last_frame = -1

    def point(self, u: float, v: float, uav: dict, timestamp: float | None) -> dict:
        missing = {"latitude": None, "longitude": None}
        if not (0 <= u <= self.width and 0 <= v <= self.height):
            return dict(missing, geolocation_error="Pixel outside source image")
        if not uav or timestamp is None or not math.isfinite(timestamp) or timestamp < 0:
            return dict(missing, geolocation_error="No synchronized telemetry for this frame")
        if uav.get("timestamp") != timestamp:
            return dict(missing, geolocation_error="Pose timestamp differs from frame timestamp")
        if self.geo is None:
            return dict(missing, geolocation_error="Missing camera calibration")
        try:
            sample = _pose_sample(uav, self.relative)
            result = self.geo.locate(u, v, sample).as_dict()
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            return dict(missing, geolocation_error=str(exc))
        if self.relative:
            result.update(missing)
        if self.noise:
            try:
                result["uncertainty"] = estimate(
                    self.geo, u, v, sample, self.noise, self.series, self.max_gap
                )
            except (ValueError, LookupError, OverflowError, np.linalg.LinAlgError) as exc:
                result.update(uncertainty=None, uncertainty_error=str(exc))
        return result

    def __call__(self, frame_id: int, timestamp: float | None, uav: dict,
                 targets: list[dict]) -> list[dict]:
        if self.filter:
            if frame_id <= self._last_frame:
                raise ValueError("Filtered frames must be ordered")
            self._last_frame = frame_id
            if timestamp is not None:
                self.filter.prune(timestamp)
        output = []
        for source in targets:
            box = BoundingBox(**source["bbox"])
            u, v = box.center
            if self.anchor == "bottom_center":
                v = box.y2
            target = {k: source[k] for k in ("tracking_id", "class_id", "class", "confidence")}
            target.update(bbox=box.as_dict(), frame_id=frame_id, timestamp=timestamp,
                          geolocation_pixel=dict(u=u, v=v, anchor=self.anchor))
            target.update(self.point(u, v, uav, timestamp))
            if self.filter and target["latitude"] is not None:
                target["filtered_geolocation"] = self.filter.update(
                    target["tracking_id"], timestamp, target["latitude"], target["longitude"]
                )
            output.append(target)
        return output
