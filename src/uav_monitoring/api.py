"""FastAPI service and real-time transports for the monitoring dashboard."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse

from .state import MonitoringState, TERMINAL_STATES

Worker = Callable[[threading.Event], None]


def create_app(
    state: MonitoringState | None = None,
    worker: Worker | None = None,
) -> FastAPI:
    monitoring_state = state or MonitoringState()
    stop_event = threading.Event()

    def guarded_worker() -> None:
        assert worker is not None
        try:
            worker(stop_event)
        except Exception as exc:  # final safety net for custom workers
            monitoring_state.fail(f"{type(exc).__name__}: {exc}")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        thread: threading.Thread | None = None
        if worker is not None:
            thread = threading.Thread(
                target=guarded_worker,
                name="uav-monitoring-pipeline",
                daemon=True,
            )
            thread.start()
        try:
            yield
        finally:
            stop_event.set()
            if thread is not None and thread.is_alive():
                await asyncio.to_thread(thread.join, 5.0)

    app = FastAPI(
        title="Development of an Al-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video",
        version="0.1.0",
        description="YOLO + BoT-SORT target tracking and flat-ground geolocation",
        lifespan=lifespan,
    )
    app.state.monitoring_state = monitoring_state
    app.state.stop_event = stop_event

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        page = Path(__file__).with_name("static") / "index.html"
        return FileResponse(page, media_type="text/html")

    @app.get("/health")
    async def health() -> dict:
        snapshot = monitoring_state.snapshot()
        return {
            "ok": snapshot["status"] not in {"error", "incomplete"},
            "status": snapshot["status"],
            "error": snapshot["error"],
            "summary": snapshot["summary"],
            "synchronization": snapshot["synchronization"],
            "processed_frames": snapshot["processed_frames"],
            "frame_id": snapshot["frame_id"],
            "processing_fps": snapshot["processing_fps"],
            "updated_at": snapshot["updated_at"],
        }

    @app.get("/uav")
    async def uav() -> dict:
        return monitoring_state.snapshot()["uav"]

    @app.get("/targets")
    async def targets() -> list[dict]:
        return monitoring_state.snapshot()["targets"]

    def mjpeg_frames() -> Iterator[bytes]:
        frame_version = -1
        while not stop_event.is_set():
            next_version, jpeg, status = monitoring_state.wait_for_frame(
                frame_version, timeout=2.0
            )
            changed = next_version > frame_version
            frame_version = next_version
            if changed and jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(jpeg)).encode("ascii")
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            if status in TERMINAL_STATES:
                break

    @app.get("/video-feed", include_in_schema=False)
    async def video_feed() -> StreamingResponse:
        return StreamingResponse(
            mjpeg_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.websocket("/ws")
    async def websocket_updates(websocket: WebSocket) -> None:
        await websocket.accept()
        version = -1
        try:
            while not stop_event.is_set():
                snapshot = await asyncio.to_thread(
                    monitoring_state.wait_for_update, version, 10.0
                )
                if snapshot["version"] == version:
                    snapshot["heartbeat"] = True
                await websocket.send_json(snapshot)
                version = snapshot["version"]
                if snapshot["status"] in TERMINAL_STATES:
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass

    return app


app = create_app()

__all__ = ["MonitoringState", "app", "create_app"]
