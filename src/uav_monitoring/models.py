"""Small dependency-free domain models shared by the pipeline components."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned bounding box in image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    """One detector result, optionally associated with a BoT-SORT track."""

    tracking_id: int | None
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["bbox"] = self.bbox.as_dict()
        return value
