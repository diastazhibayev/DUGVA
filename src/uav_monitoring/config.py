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
    imgsz: int = 640
    record_detector: bool = False
    uncertainty_path: Path | None = None
    strict: bool = False
    cpu_threads: int | None = None

    def _validate_destinations(self, extra_inputs: tuple[Path, ...]) -> None:
        """Reject aliases before either output can truncate an input or the other output."""
        from .vision import resolve_tracker_config

        protected = {
            "video_path": self.video_path,
            "telemetry_path": self.telemetry_path,
            "camera_calibration_path": self.camera_calibration_path,
            "reference_map_path": self.reference_map_path,
            "map_weights_path": self.map_weights_path,
            "uncertainty_path": self.uncertainty_path,
            "model": Path(self.model),
            "tracker": Path(resolve_tracker_config(self.tracker)),
            **{f"extra_input_{i}": path for i, path in enumerate(extra_inputs)},
        }
        for name in ("output_jsonl", "output_video"):
            destination = getattr(self, name)
            if destination is None:
                continue
            resolved = destination.resolve()
            for key, path in protected.items():
                if path is None:
                    continue
                # resolve() covers symlinks and paths not yet created. samefile()
                # also catches hard links and filesystem-specific case folding.
                if resolved == path.resolve() or (
                    resolved.exists() and path.exists() and resolved.samefile(path)
                ):
                    raise ValueError(f"{name} conflicts with {key}: {destination}")
            protected[name] = destination

    def validate(
        self, *, require_inputs: bool = True, extra_inputs: tuple[Path, ...] = ()
    ) -> None:
        self._validate_destinations(extra_inputs)
        if self.cpu_threads is not None:
            if type(self.cpu_threads) is not int or self.cpu_threads < 1:
                raise ValueError("cpu_threads must be a positive integer")
            if self.device not in (None, "cpu"):
                raise ValueError("cpu_threads requires CPU inference")
        if self.uncertainty_path is not None and self.telemetry_path is None:
            raise ValueError('Uncertainty requires telemetry')
        if require_inputs and not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if require_inputs and self.telemetry_path is not None and not self.telemetry_path.is_file():
            raise FileNotFoundError(
                f"Telemetry CSV file not found: {self.telemetry_path}"
            )
        if not isinstance(self.imgsz, int) or self.imgsz <= 0 or self.imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if not math.isfinite(self.surface_height_m) or self.surface_height_m<0:
            raise ValueError('surface_height_m must be finite and nonnegative')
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
        if self.max_sync_gap_s is not None and (
            not math.isfinite(self.max_sync_gap_s) or self.max_sync_gap_s < 0.0
        ):
            raise ValueError("max_sync_gap_s must be finite and non-negative")
