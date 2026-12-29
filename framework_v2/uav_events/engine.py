"""Bounded event graph. The coordinator alone mutates join state and commits frames."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

from .store import Store


class Incomplete(ValueError):
    """A source cannot be certified as a complete recording."""


def prediction_line(frame: dict) -> bytes:
    """Stable encoding shared by the writer and replay, excluding session and media identity."""
    payload = {k: v for k, v in frame.items() if k not in ("run_id", "source_id", "image_sha256")}
    return json.dumps(payload, sort_keys=True, allow_nan=False).encode() + b"\n"


@dataclass(frozen=True, slots=True)
class FrameKey:
    run_id: str
    source_id: str
    frame_id: int
    timestamp: float | None


@dataclass(frozen=True, slots=True)
class Event:
    topic: str
    key: FrameKey
    body: bytes

    @property
    def data(self):
        """Subscribers receive independent JSON values, never the live model buffers."""
        return json.loads(self.body)


def _freeze(data: dict) -> bytes:
    """Snapshot on the producing lane before a stateful adapter can reuse its buffers."""
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class Bus:
    """Synchronous delivery in the coordinator. Expensive branches run on ordered lanes."""
    def __init__(self):
        self._handlers = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, topic: str | tuple, callback: Callable[[Event], None]):
        with self._lock:
            self._handlers[topic].append(callback)

        def unsubscribe():
            with self._lock:
                self._handlers[topic].remove(callback)
                if not self._handlers[topic]:
                    del self._handlers[topic]

        return unsubscribe

    def publish(self, topic: str, key: FrameKey, data: dict | bytes):
        event = Event(topic, key, data if isinstance(data, bytes) else _freeze(data))
        # Notify observers before internal stage callbacks publish any child events.
        stage = ("stage", key.run_id, key.source_id, topic)
        with self._lock:
            callbacks = (*self._handlers.get("*", ()), *self._handlers.get(topic, ()),
                         *self._handlers.get(stage, ()))
        for fn in callbacks:
            fn(event)


def map_point(point: dict, origin: tuple[float, float] | None) -> None:
    """WGS84 local tangent approximation for one small flight. Longitude wraps at ±180°."""
    if origin is None or point.get("latitude") is None or point.get("longitude") is None:
        return
    lat, lon = origin
    phi = math.radians(lat)
    e2 = 6.69437999014e-3
    scale = 1.0 - e2 * math.sin(phi) ** 2
    dlon = math.remainder(point["longitude"] - lon, 360.0)
    point["map_east_m"] = math.radians(dlon) * 6378137 * math.cos(phi) / math.sqrt(scale)
    point["map_north_m"] = math.radians(point["latitude"] - lat) * 6378137 * (1-e2) / scale**1.5


def _vision(fn, fid, image):
    boxes, targets = fn(fid, image)
    return _freeze({"detector_boxes": boxes, "tracks": targets})


def _pose(fn, fid, ts):
    uav, sync = fn(fid, ts)
    if uav and (ts is None or uav.get("timestamp") != ts):
        raise Incomplete("Pose does not match the frame timestamp")
    return _freeze({"uav": uav, "synchronization": sync})


def _project(fn, fid, ts, data):
    targets = fn(fid, ts, deepcopy(data["uav"]), data["tracks"])
    return _freeze({"targets": targets})


class Engine:
    """One fresh vision/pose/projector set per run. No implicit frame dropping.

    FrameReady -> VisionReady + PoseReady -> PositionsReady -> FrameStored.
    Each worker lane has one consumer. Joins wait by source key and feed the
    downstream lane in frame order, even when futures are drained out of order.
    """
    def __init__(self, vision, pose, projector, *, parallel=True, capacity=6, bus=None):
        if type(capacity) is not int or not 1 <= capacity <= 256:
            raise ValueError("capacity must be between 1 and 256")
        self.vision, self.pose, self.projector = vision, pose, projector
        self.parallel, self.capacity = parallel, capacity if parallel else 1
        self.bus = bus or Bus()
        self._used = False

    def run(self, source, store: Store, *, expected: int | None, strict=True,
            stop: threading.Event | None = None, media_hash=None):
        """A source transfers each image buffer to this run until its FrameStored event."""
        if self._used:
            raise RuntimeError("Construct a fresh engine and tracker per run")
        self._used = True
        started = perf_counter()
        meta = store.meta()
        ready_for_projection, ready_to_write = deque(), deque()
        slots, pending, lanes = {}, {}, {}
        trace = hashlib.sha256()
        origin = None
        count = observations = accepted = peak = 0
        # Bounded reservoir of the most recent frame latencies, separate from compute time.
        latencies = deque(maxlen=10000)
        previous = None

        def schedule(topic, key, fn, *args):
            if self.parallel:
                fut = lanes[topic].submit(fn, *args)
            else:
                fut = Future()
                fut.set_result(fn(*args))
            pending[fut] = (topic, key)

        def dispatch(e):
            slot = slots[e.key]
            k = e.key
            if e.topic == "FrameReady":
                schedule("VisionReady", k, _vision, self.vision, k.frame_id, slot.pop("image"))
                schedule("PoseReady", k, _pose, self.pose, k.frame_id, k.timestamp)
                return
            if e.topic in slot:
                raise RuntimeError("Duplicate result for a frame stage")
            slot[e.topic] = e.data
            while ready_for_projection:
                key = ready_for_projection[0]
                item = slots[key]
                if not {"VisionReady", "PoseReady"}.issubset(item):
                    break
                ready_for_projection.popleft()
                joined = {**item["VisionReady"], **item["PoseReady"]}
                schedule("PositionsReady", key, _project, self.projector,
                         key.frame_id, key.timestamp, joined)

        def commit(e):
            nonlocal count, observations, origin
            slots[e.key][e.topic] = e.data
            while ready_to_write and "PositionsReady" in slots[ready_to_write[0]]:
                k = ready_to_write.popleft()
                item = slots.pop(k)
                packet = dict(frame_id=k.frame_id, timestamp=k.timestamp,
                              detector_boxes=item["VisionReady"]["detector_boxes"],
                              **item["PoseReady"], **item["PositionsReady"])
                uav = packet["uav"]
                if origin is None and uav.get("latitude") is not None:
                    origin = (uav["latitude"], uav["longitude"])
                map_point(uav, origin)
                for target in packet["targets"]:
                    map_point(target, origin)
                line = prediction_line(packet)
                if media_hash:
                    packet["image_sha256"] = item["image_sha256"]
                store.append(packet)
                trace.update(line)
                count += 1
                observations += len(packet["targets"])
                latencies.append((perf_counter() - item["started"]) * 1000)
                self.bus.publish("FrameStored", k, packet)

        def pump():
            if not pending:
                raise RuntimeError("Event graph stalled")
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                topic, key = pending.pop(fut)
                self.bus.publish(topic, key, fut.result())

        def finish(status, error=None):
            elapsed = perf_counter() - started
            p95 = sorted(latencies)[math.ceil(.95 * len(latencies))-1] if latencies else None
            stats = dict(frames=count, observations=observations, elapsed_s=elapsed,
                         fps=count/elapsed if elapsed else None, latency_ms_p95=p95,
                         peak_inflight=peak, prediction_sha256=trace.hexdigest())
            store.finish(status, stats=stats, origin=origin, error=error)
            return store.meta()

        try:
            if strict and not expected:
                raise Incomplete("Missing declared source frame count")
            with ExitStack() as stack:
                for topic in ("FrameReady", "VisionReady", "PoseReady", "PositionsReady"):
                    stage = commit if topic == "PositionsReady" else dispatch
                    address = ("stage", meta["run_id"], meta["source_id"], topic)
                    stack.callback(self.bus.subscribe(address, stage))
                    if self.parallel and topic != "FrameReady":
                        lanes[topic] = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix=topic))
                it = iter(source)
                while True:
                    while len(slots) >= self.capacity:
                        pump()
                    if stop and stop.is_set():
                        break
                    try:
                        fid, ts, image = next(it)
                    except StopIteration:
                        break
                    if type(fid) is not int or fid != accepted or (expected is not None and fid >= expected):
                        raise Incomplete(f"Unexpected frame {fid}, expected {accepted} within {expected}")
                    if ts is None or not math.isfinite(ts) or ts < 0 or (previous is not None and ts <= previous):
                        if strict:
                            raise Incomplete(f"Invalid source timestamp for frame {fid}")
                        ts = None
                    else:
                        previous = ts
                    key = FrameKey(meta["run_id"], meta["source_id"], fid, ts)
                    slots[key] = {"image": image, "started": perf_counter()}
                    if media_hash:
                        slots[key]["image_sha256"] = media_hash(fid)
                    ready_for_projection.append(key)
                    ready_to_write.append(key)
                    peak = max(peak, len(slots))
                    accepted += 1
                    self.bus.publish("FrameReady", key, {})
                while pending:
                    pump()
                if stop and stop.is_set():
                    return finish("stopped")
                if not count or slots or count != accepted or (expected is not None and count != expected):
                    raise Incomplete(f"Committed {count} frames of {expected}")
            return finish("finished")
        except BaseException as exc:
            status = "stopped" if isinstance(exc, KeyboardInterrupt) else (
                "incomplete" if isinstance(exc, Incomplete) else "error")
            if store.meta()["status"] == "processing":
                finish(status, f"{type(exc).__name__}: {exc}")
            raise
