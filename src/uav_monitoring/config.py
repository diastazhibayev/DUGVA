"""Configuration models for recorded-video processing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class PipelineConfig:
    """Runtime options for the MVP pipeline.

    ``altitude`` values in telemetry are interpreted as height above the local
    ground plane (AGL), not altitude above mean sea level.
    """

    video_path: Path
    telemetry_path: Path | None = None
    model: str = "yolo11n.pt"
    tracker: str = "botsort_reid.yaml"
    confidence: float = 0.30
    iou: float = 0.70
    device: str | None = None
    classes: tuple[int, ...] | None = None
    horizontal_fov_deg: float | None = None
    vertical_fov_deg: float | None = None
    max_sync_gap_s: float | None = 0.5
    frame_stride: int = 1
    output_jsonl: Path | None = None
    output_video: Path | None = None
    show: bool = False
    realtime: bool = False
    camera_calibration_path: Path | None = None
    surface_height_m: float = 0.
    filter_geolocation: bool = False
    reference_map_path: Path | None = None
    map_matcher: str = 'sift'
    map_weights_path: Path | None = None
    geolocation_anchor: str = 'center'
    terrain_grade_north: float = 0.0
    terrain_grade_east: float = 0.0
    image_size: int | None = None
    track_continuity: bool = False
    road_bearing_deg: float | None = None

    def validate(self, *, require_inputs: bool = True) -> None:
        if require_inputs and not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if require_inputs and self.telemetry_path is not None and not self.telemetry_path.is_file():
            raise FileNotFoundError(
                f"Telemetry CSV file not found: {self.telemetry_path}"
            )
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if not math.isfinite(self.surface_height_m) or self.surface_height_m<0:
            raise ValueError('surface_height_m must be finite and nonnegative')
        if not all(math.isfinite(grade) for grade in (self.terrain_grade_north, self.terrain_grade_east)):
            raise ValueError("terrain grades must be finite")
        if self.map_matcher not in ('sift','loftr'):
            raise ValueError('map_matcher must be sift or loftr')
        if self.geolocation_anchor not in ('center','bottom_center'):
            raise ValueError('geolocation_anchor must be center or bottom_center')
        if self.reference_map_path is not None and self.map_matcher=='loftr' and self.map_weights_path is None:
            raise ValueError('LoFTR requires explicit local map_weights_path')
        if require_inputs and self.camera_calibration_path is not None and not self.camera_calibration_path.is_file():
            raise FileNotFoundError(self.camera_calibration_path)
        if require_inputs and self.reference_map_path is not None and not self.reference_map_path.is_file():
            raise FileNotFoundError(self.reference_map_path)
        if require_inputs and self.reference_map_path is not None and self.map_matcher=='loftr' and not self.map_weights_path.is_file():
            raise FileNotFoundError(self.map_weights_path)
        if self.telemetry_path is not None and self.camera_calibration_path is None:
            for name in ("horizontal_fov_deg", "vertical_fov_deg"):
                value = getattr(self, name)
                if value is None or not 0.0 < value < 180.0:
                    raise ValueError(f"{name} must be explicitly provided in (0, 180) for geolocation")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be at least 1")
        if self.image_size is not None and self.image_size < 1:
            raise ValueError("image_size must be positive")
        if self.road_bearing_deg is not None:
            if not 0 <= self.road_bearing_deg < 360:
                raise ValueError("road_bearing_deg must be in [0, 360)")
            if not self.track_continuity or self.telemetry_path is None:
                raise ValueError("road bearing requires track continuity and synchronized telemetry")
        if self.max_sync_gap_s is not None and (
            not math.isfinite(self.max_sync_gap_s) or self.max_sync_gap_s < 0.0
        ):
            raise ValueError("max_sync_gap_s must be finite and non-negative")
