"""Recorded telemetry loading and bounded source-time interpolation."""

from __future__ import annotations

import csv
import math
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    """UAV pose at one instant.

    Angles are degrees and ``altitude`` is metres above the local ground plane.
    """

    timestamp: float
    latitude: float
    longitude: float
    altitude: float
    roll: float
    pitch: float
    yaw: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError("latitude must be in [-90, 90]")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError("longitude must be in [-180, 180]")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class TelemetrySeries:
    """Immutable, timestamp-ordered telemetry samples."""

    REQUIRED_COLUMNS = (
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "roll",
        "pitch",
        "yaw",
    )

    def __init__(self, samples: Iterable[TelemetrySample]) -> None:
        self._samples = tuple(sorted(samples, key=lambda sample: sample.timestamp))
        if not self._samples:
            raise ValueError("telemetry must contain at least one sample")
        self._timestamps = tuple(sample.timestamp for sample in self._samples)
        if len(set(self._timestamps)) != len(self._timestamps):
            raise ValueError("telemetry timestamps must be unique")

    @classmethod
    def from_csv(cls, path: str | Path, *, strict: bool = False) -> "TelemetrySeries":
        source = Path(path)
        try:
            handle = source.open("r", encoding="utf-8-sig", newline="")
        except OSError as exc:
            raise OSError(f"Could not open telemetry CSV {source}: {exc}") from exc

        samples: list[TelemetrySample] = []
        with handle:
            reader = csv.DictReader(handle)
            headers = set(reader.fieldnames or ())
            missing = [name for name in cls.REQUIRED_COLUMNS if name not in headers]
            if missing:
                raise ValueError(
                    "Telemetry CSV is missing required column(s): "
                    + ", ".join(missing)
                )
            for line_number, row in enumerate(reader, start=2):
                if not row or all(not str(value or "").strip() for value in row.values()):
                    continue
                try:
                    values = {
                        name: float(row[name]) for name in cls.REQUIRED_COLUMNS
                    }
                    sample = TelemetrySample(**values)
                    if strict and samples and sample.timestamp <= samples[-1].timestamp:
                        raise ValueError("telemetry timestamps must strictly increase in source order")
                    samples.append(sample)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid telemetry at {source}:{line_number}: {exc}"
                    ) from exc
        return cls(samples)

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def first_timestamp(self) -> float:
        return self._timestamps[0]

    @property
    def last_timestamp(self) -> float:
        return self._timestamps[-1]

    def nearest(
        self, timestamp: float, *, max_gap_s: float | None = None
    ) -> TelemetrySample:
        """Return the closest sample, preferring the earlier one on a tie."""

        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if max_gap_s is not None and (
            not math.isfinite(max_gap_s) or max_gap_s < 0.0
        ):
            raise ValueError("max_gap_s must be finite and non-negative")

        index = bisect_left(self._timestamps, timestamp)
        if index == 0:
            result = self._samples[0]
        elif index == len(self._samples):
            result = self._samples[-1]
        else:
            earlier = self._samples[index - 1]
            later = self._samples[index]
            if timestamp - earlier.timestamp <= later.timestamp - timestamp:
                result = earlier
            else:
                result = later

        gap = abs(result.timestamp - timestamp)
        if max_gap_s is not None and gap > max_gap_s:
            raise LookupError(
                f"No telemetry within {max_gap_s:g}s of video timestamp "
                f"{timestamp:g}s (nearest gap: {gap:g}s)"
            )
        return result

    def interpolate(self, timestamp: float, *, max_gap_s: float | None = 0.5) -> TelemetrySample:
        """Interpolate recorded pose without extrapolating outside its time range."""
        from .synchronization import euler_quaternion, quaternion_euler, slerp

        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if max_gap_s is not None and (not math.isfinite(max_gap_s) or max_gap_s < 0):
            raise ValueError("max_gap_s must be finite and non-negative")
        index = bisect_left(self._timestamps, timestamp)
        if index < len(self._samples) and self._timestamps[index] == timestamp:
            return self._samples[index]
        if index == 0 or index == len(self._samples):
            raise LookupError(f"Frame {timestamp:g}s is outside telemetry [{self.first_timestamp:g}, {self.last_timestamp:g}]s")
        a, b = self._samples[index-1], self._samples[index]
        gap = max(timestamp-a.timestamp, b.timestamp-timestamp)
        if max_gap_s is not None and gap > max_gap_s:
            raise LookupError(f"Interpolation endpoint gap {gap:g}s exceeds {max_gap_s:g}s")
        fraction = (timestamp-a.timestamp)/(b.timestamp-a.timestamp)
        attitude = quaternion_euler(slerp(euler_quaternion(a.roll, a.pitch, a.yaw),
                                          euler_quaternion(b.roll, b.pitch, b.yaw), fraction))
        longitude_delta = (b.longitude-a.longitude+180) % 360-180
        return TelemetrySample(timestamp,
            a.latitude+fraction*(b.latitude-a.latitude),
            (a.longitude+fraction*longitude_delta+180) % 360-180,
            a.altitude+fraction*(b.altitude-a.altitude), *attitude)
