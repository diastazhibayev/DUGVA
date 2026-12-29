"""Ground-station UAV detection, tracking, and geolocation pipeline."""

from .config import PipelineConfig
from .models import BoundingBox, TrackedDetection

__all__ = [
    "BoundingBox",
    "PipelineConfig",
    "TrackedDetection",
]
__version__ = "0.1.0"
