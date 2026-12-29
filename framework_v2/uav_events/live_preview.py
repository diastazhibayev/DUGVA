"""Read-only loopback preview of the newest processed BGR frame.

A publisher copies a frame and the small set of fields used by the viewer.
JPEG encoding and socket I/O are confined to request threads. Stale frames
are replaced, never queued or saved to disk.
"""
from __future__ import annotations

from base64 import b64encode
from copy import deepcopy
from http.server import ThreadingHTTPServer
from io import BytesIO
from threading import Lock, Thread
from time import monotonic
from urllib.parse import parse_qs

import numpy as np
from PIL import Image

from .server import Request, STATIC


_ASSETS = {
    "/": ("live.html", "text/html"),
    "/live.css": ("live.css", "text/css"),
    "/live.js": ("live.js", "text/javascript"),
}
_FIELDS = ("frame_id", "source_frame", "timestamp", "skipped", "capture_to_result_ms", "fps")
_TARGET = ("tracking_id", "class", "confidence", "latitude", "longitude", "map_east_m",
           "map_north_m", "local_x_m", "local_y_m", "east_m", "north_m")


def _observation(target):
    result = {k: target[k] for k in _TARGET if k in target}
    box = target.get("bbox")
    if box:
        result["bbox"] = {k: box[k] for k in ("x1", "y1", "x2", "y2")}
    return result


def _jpeg(image):
    h, w = image.shape[:2]
    pic = Image.frombytes("RGB", (w, h), image, "raw", "BGR")
    pic.thumbnail((1280, 1280), Image.Resampling.BILINEAR)
    output = BytesIO()
    pic.save(output, format="JPEG", quality=80)
    return b64encode(output.getvalue()).decode("ascii")


class _Snapshot:
    def __init__(self, image, record):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or not image.size):
            raise ValueError("expected a non-empty uint8 BGR frame")
        self.created = monotonic()
        self.image = image.copy(order="C")
        fields = {k: record.get(k) for k in _FIELDS}
        if "captured_unix_s" in record:
            fields["input_kind"] = "camera" if record["captured_unix_s"] is not None else "replay"
        sync = record.get("synchronization") or {}
        if sync.get("status") in ("interpolated", "unavailable", "held", "no_telemetry"):
            fields["pose_status"] = sync["status"]
            if sync["status"] == "held" and sync.get("age_s") is not None:
                fields["pose_age_ms"] = round(1000*sync["age_s"])
        fields["targets"] = [_observation(t) for t in record["targets"]]
        self.data = dict(deepcopy(fields), width=image.shape[1], height=image.shape[0])

    def payload(self):
        if self.image is not None:
            self.data["jpeg"] = _jpeg(self.image)
            self.image = None
        return dict(self.data, age_ms=round((monotonic()-self.created)*1000))


class _LiveRequest(Request):
    def is_page(self, path):
        return path == "/"

    def route_local(self, url):
        # Request.handle_route has already checked the local Host and origin.
        if self.command != "GET":
            return self.send({"error": "Read-only preview"}, status=405)
        if url.path in _ASSETS:
            name, content = _ASSETS[url.path]
            return self.send((STATIC / name).read_bytes(), content + "; charset=utf-8")
        if url.path == "/api/latest":
            after = parse_qs(url.query, max_num_fields=1).get("after", [None])[0]
            packet = self.server.latest(after)
            if packet is None:
                return self.send(b"", status=204)
            return self.send(packet)
        return self.send({"error": "Not found"}, status=404)


class LivePreview(ThreadingHTTPServer):
    """Start immediately, bind locally, then publish via update(image_bgr, record)."""
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port=0):
        self._lock = Lock()
        self._encode = Lock()
        self._snapshot = None
        self._closed = False
        self._version = 0
        self._skipped = 0
        super().__init__(("127.0.0.1", port), _LiveRequest)
        self.url = f"http://127.0.0.1:{self.server_port}/"
        self._thread = Thread(target=self.serve_forever, args=(.1,), daemon=True,
                              name="live-preview")
        try:
            self._thread.start()
        except BaseException:
            self.server_close()
            raise

    def update(self, image_bgr, record):
        # Take ownership before returning to an input adapter that may reuse its buffers.
        next_frame = _Snapshot(image_bgr, record)
        with self._lock:
            if self._closed:
                return
            self._version += 1
            self._skipped += next_frame.data["skipped"] or 0
            next_frame.data.update(version=self._version, skipped_total=self._skipped)
            self._snapshot = next_frame

    def latest(self, after=None):
        # Limit in-flight encodes. The publishing thread never waits for this lock.
        with self._encode:
            with self._lock:
                if self._snapshot is None or str(self._version) == after:
                    return None
                snapshot = self._snapshot
            return snapshot.payload()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._snapshot = None
        self.shutdown()
        self._thread.join()
        self.server_close()

    def __exit__(self, *args):
        self.close()
