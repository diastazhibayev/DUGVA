"""Bridges the synchronous vision pipeline to the API state container."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, Protocol

from .config import PipelineConfig
from .pipeline import VideoPipeline


class StateSink(Protocol):
    def start(self) -> None: ...

    def update_frame(
        self,
        *,
        uav: dict[str, Any],
        targets: list[dict[str, Any]],
        jpeg: bytes | None,
        frame_id: int,
        video_timestamp: float | None,
        processing_fps: float | None,
        synchronization: dict[str, Any] | None = None,
        accuracy: dict[str, Any] | None = None,
    ) -> None: ...

    def finish(self, summary: dict[str, Any] | None = None) -> None: ...

    def fail(self, message: str) -> None: ...


class MonitoringPipeline(Protocol):
    def run(self, **kwargs: Any): ...


def make_monitoring_worker(
    pipeline: MonitoringPipeline, state: StateSink
) -> Callable[[threading.Event], None]:
    """Adapt a recorded-data monitoring pipeline to the API worker."""

    def worker(stop_event: threading.Event) -> None:
        state.start()

        def publish(record: dict[str, Any], jpeg: bytes | None) -> None:
            diagnostics = {key: record[key] for key in ("synchronization", "accuracy") if key in record}
            state.update_frame(
                uav=record["uav"],
                targets=record["targets"],
                jpeg=jpeg,
                frame_id=int(record["frame_id"]),
                video_timestamp=record["timestamp"],
                processing_fps=record.get("processing_fps"),
                **diagnostics,
            )

        try:
            summary = pipeline.run(
                on_frame=publish,
                encode_jpeg=True,
                stop_event=stop_event,
            )
        except Exception as exc:  # state exposes the error through /health
            state.fail(f"{type(exc).__name__}: {exc}")
        else:
            state.finish(summary.as_dict())

    return worker


def make_pipeline_worker(
    config: PipelineConfig, state: StateSink
) -> Callable[[threading.Event], None]:
    """Create the worker function expected by :func:`api.create_app`."""
    return make_monitoring_worker(VideoPipeline(config), state)
