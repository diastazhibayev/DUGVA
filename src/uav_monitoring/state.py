"""Thread-safe in-memory state shared by the pipeline and web service."""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any


TERMINAL_STATES = frozenset({"finished", "stopped", "incomplete", "error"})


class MonitoringState:
    """Publish immutable JSON snapshots and the latest annotated JPEG."""

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._version = 0
        self._frame_version = 0
        self._status = "idle"
        self._error: str | None = None
        self._processed_frames = 0
        self._frame_id: int | None = None
        self._video_timestamp: float | None = None
        self._processing_fps: float | None = None
        self._uav: dict[str, Any] = {}
        self._targets: list[dict[str, Any]] = []
        self._synchronization: dict[str, Any] = {}
        self._accuracy: dict[str, Any] = {}
        self._jpeg: bytes | None = None
        self._summary: dict[str, Any] | None = None
        self._started_at: float | None = None
        self._updated_at = time.time()
        self._finished_at: float | None = None

    @staticmethod
    def _json_copy(value: Any) -> Any:
        return json.loads(json.dumps(value, allow_nan=False))

    def start(self) -> None:
        with self._condition:
            now = time.time()
            self._status = "running"
            self._error = None
            self._processed_frames = 0
            self._frame_id = None
            self._video_timestamp = None
            self._processing_fps = None
            self._uav = {}
            self._targets = []
            self._synchronization = {}
            self._accuracy = {}
            self._jpeg = None
            self._summary = None
            self._started_at = now
            self._updated_at = now
            self._finished_at = None
            self._version += 1
            self._frame_version += 1
            self._condition.notify_all()

    def update_frame(
        self,
        *,
        uav: dict[str, Any],
        targets: list[dict[str, Any]],
        jpeg: bytes | None,
        frame_id: int,
        video_timestamp: float | None,
        processing_fps: float | None,
        processed_frames: int | None = None,
        synchronization: dict[str, Any] | None = None,
        accuracy: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id < 0:
            raise ValueError("frame_id must be a non-negative integer")
        if video_timestamp is not None and (
            not math.isfinite(video_timestamp) or video_timestamp < 0.0
        ):
            raise ValueError("video_timestamp must be finite and non-negative")
        if processing_fps is not None and (
            not math.isfinite(processing_fps) or processing_fps < 0.0
        ):
            raise ValueError("processing_fps must be finite and non-negative")
        if processed_frames is not None and processed_frames < 0:
            raise ValueError("processed_frames cannot be negative")
        if jpeg is not None and not isinstance(jpeg, bytes):
            raise TypeError("jpeg must be bytes or None")

        detached_uav = self._json_copy(uav)
        detached_targets = self._json_copy(targets)
        if not isinstance(detached_uav, dict):
            raise TypeError("uav must be a dictionary")
        if not isinstance(detached_targets, list):
            raise TypeError("targets must be a list")

        with self._condition:
            if self._status != "running":
                raise RuntimeError("cannot publish a frame unless state is running")
            self._uav = detached_uav
            self._targets = detached_targets
            self._synchronization = self._json_copy(synchronization or {})
            self._accuracy = self._json_copy(accuracy or {})
            self._frame_id = frame_id
            self._video_timestamp = float(video_timestamp) if video_timestamp is not None else None
            self._processing_fps = (
                float(processing_fps) if processing_fps is not None else None
            )
            self._processed_frames = (
                int(processed_frames)
                if processed_frames is not None
                else self._processed_frames + 1
            )
            if jpeg is not None:
                self._jpeg = jpeg
                self._frame_version += 1
            self._updated_at = time.time()
            self._version += 1
            self._condition.notify_all()

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        with self._condition:
            if self._status == "error":
                return
            self._summary = self._json_copy(summary) if summary is not None else None
            result = self._summary or {}
            if result.get("stopped"):
                self._status = "stopped"
            elif result.get("status") == "incomplete":
                self._status = "incomplete"
                self._error = result.get("integrity_error") or "Incomplete recording"
            else:
                self._status = "finished"
            now = time.time()
            self._updated_at = now
            self._finished_at = now
            self._version += 1
            self._condition.notify_all()

    def fail(self, message: str) -> None:
        with self._condition:
            self._status = "error"
            self._error = str(message)
            now = time.time()
            self._updated_at = now
            self._finished_at = now
            self._version += 1
            self._condition.notify_all()

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "version": self._version,
            "status": self._status,
            "error": self._error,
            "processed_frames": self._processed_frames,
            "frame_id": self._frame_id,
            "video_timestamp": self._video_timestamp,
            "processing_fps": self._processing_fps,
            "uav": self._json_copy(self._uav),
            "targets": self._json_copy(self._targets),
            "synchronization": self._json_copy(self._synchronization),
            "accuracy": self._json_copy(self._accuracy),
            "has_video": self._jpeg is not None,
            "summary": self._json_copy(self._summary),
            "started_at": self._started_at,
            "updated_at": self._updated_at,
            "finished_at": self._finished_at,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return self._snapshot_locked()

    def wait_for_update(
        self, version: int, timeout: float | None = None
    ) -> dict[str, Any]:
        with self._condition:
            self._condition.wait_for(lambda: self._version > version, timeout=timeout)
            return self._snapshot_locked()

    def wait_for_frame(
        self, frame_version: int, timeout: float | None = None
    ) -> tuple[int, bytes | None, str]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame_version > frame_version or self._status in TERMINAL_STATES,
                timeout=timeout,
            )
            return self._frame_version, self._jpeg, self._status
