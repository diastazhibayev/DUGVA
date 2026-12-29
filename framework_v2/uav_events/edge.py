"""Continuous inference with one pending camera image, no frame archive and explicit loss counts."""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from .adapters import Pose, Projector
from .engine import Engine, Incomplete
from uav_monitoring.telemetry import TelemetrySample


@dataclass(frozen=True)
class Capture:
    index: int                  # Source index before any application-level drops.
    time_s: float               # Monotonic elapsed time or recorded presentation timestamp.
    captured: float             # Monotonic time when read() returned or the replay deadline.
    epoch_s: float | None       # Camera receipt wall time on the host, never inferred for a file.
    image: object
    pose: dict | None = None
    sync: dict | None = None


def snapshot_pose(path, epoch_s, t, max_age, relative):
    """A local publisher atomically replaces one small JSON document on the host clock."""
    if path is None:
        return {}, {"status": "no_telemetry"}
    try:
        with Path(path).open("rb") as f:
            raw = f.read(8193)
        if len(raw) > 8192:
            raise ValueError("Pose snapshot exceeds 8 KiB")
        row = json.loads(raw)
        keys = ("timestamp", "altitude", "roll", "pitch", "yaw")
        if not relative:
            keys += ("latitude", "longitude")
        values = {k: row[k] for k in keys}
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values.values()):
            raise ValueError("Non-numeric pose field")
        age = epoch_s - values["timestamp"]
        if not 0 <= age <= max_age:
            raise ValueError("Pose outside allowed age")
        if values["altitude"] <= 0:
            raise ValueError("Invalid height above ground")
        if relative:
            values.update(latitude=0., longitude=0.)
        sample = TelemetrySample(**values).as_dict()
        if relative:
            del sample["latitude"], sample["longitude"]
        # Preserve the source clock in the synchronization record. This is a zero-order hold.
        sample["timestamp"] = t
        return sample, dict(status="held", source_epoch_s=values["timestamp"], age_s=age)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        return {}, dict(status="unavailable", reason=str(exc))


class CameraSource:
    """One producer, one overwrite slot. Count delivered camera frames, not sensor exposures."""
    def __init__(self, capture, *, snapshot=None, relative=False, max_age=.15, stop=None):
        self.cap = capture
        self.snapshot, self.relative, self.max_age = snapshot, relative, max_age
        self.stop = stop or threading.Event()
        self.closed = threading.Event()
        self.condition = threading.Condition()
        self.pending = self.failure = None
        self.thread = threading.Thread(target=self._capture, name="camera", daemon=True)

    def _capture(self):
        try:
            index = 0
            start = None
            while not self.stop.is_set() and not self.closed.is_set():
                ok, image = self.cap.read()
                captured, epoch = time.monotonic(), time.time()
                if not ok or image is None:
                    raise Incomplete("Camera stopped delivering frames")
                if start is None:
                    start = captured
                t = captured - start
                pose, sync = snapshot_pose(self.snapshot, epoch, t, self.max_age, self.relative)
                with self.condition:
                    self.pending = Capture(index, t, captured, epoch, image, pose, sync)
                    self.condition.notify()
                index += 1
        except Exception as exc:
            with self.condition:
                self.failure = exc
                self.condition.notify_all()
        finally:
            self.cap.release()

    def __iter__(self):
        self.thread.start()
        while not self.closed.is_set() and not self.stop.is_set():
            with self.condition:
                while self.pending is None and self.failure is None:
                    if self.stop.is_set() or self.closed.is_set():
                        return
                    self.condition.wait(.25)
                if self.pending is None:
                    raise self.failure
                frame, self.pending = self.pending, None
            yield frame

    def close(self):
        self.closed.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        elif self.thread.ident is None:
            self.cap.release()


def recording(source, *, paced=False, stop=None):
    start = None
    for i, t, image in source:
        now = time.monotonic()
        if t is None:
            raise Incomplete("Cannot time a replay with a missing video timestamp")
        if start is None:
            start = now - t
        due = start + t if paced else now
        if due > now:
            if stop is None:
                time.sleep(due-now)
            elif stop.wait(due-now):
                return
        yield Capture(i, t, due, None, image)


def peak_memory_mib():
    try:
        import resource
        import sys
        scale = 1024**2 if sys.platform == "darwin" else 1024
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/scale, 2)
    except ImportError:
        return None


class StreamWriter:
    """Engine sink. The optional JSONL file grows with time, memory and preview stay bounded."""
    def __init__(self, name, output=None, preview=None):
        self.meta_data = dict(run_id=uuid4().hex, source_id=name, status="processing")
        self.output, self.preview = output, preview
        self.current = None
        self.last = -1
        self.skipped = self.unavailable = self.count = 0
        self.latencies = deque(maxlen=10000)
        self.started = time.monotonic()

    def meta(self):
        return self.meta_data.copy()

    def append(self, packet):
        current = self.current
        if current.index <= self.last or packet["frame_id"] != self.count:
            raise Incomplete("Stream order changed")
        self.count += 1
        skipped = current.index - self.last - 1
        self.last = current.index
        self.skipped += skipped
        if packet["synchronization"]["status"] == "unavailable":
            self.unavailable += 1
        now = time.monotonic()
        latency = (now-current.captured)*1000
        self.latencies.append(latency)
        record = dict(packet, run_id=self.meta_data["run_id"], source_id=self.meta_data["source_id"],
                      source_frame=self.last, skipped=skipped, captured_unix_s=current.epoch_s,
                      capture_to_result_ms=latency, fps=self.count/max(1e-9, now-self.started))
        if self.output is not None:
            self.output.write(json.dumps(record, allow_nan=False, separators=(",",":")) + "\n")
            self.output.flush()
        if self.preview:
            self.preview.update(current.image, record)

    def finish(self, status, **extra):
        samples = sorted(self.latencies)
        stats = extra["stats"]
        stats.update(frames_skipped=self.skipped, unavailable_pose_frames=self.unavailable,
                     capture_to_result_p95_ms=samples[math.ceil(len(samples)*.95)-1] if samples else None,
                     peak_rss_mib=peak_memory_mib())
        self.meta_data.update(status=status, **extra)


def analyze(source, config, vision, writer, *, live=False, relative=False, limit=None, stop=None, bus=None):
    """Run exactly one stateful tracking lane. A live capture may advance while inference runs."""
    import itertools
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Frame limit must be positive")
    if live and config.telemetry_path is not None:
        raise ValueError("Live inputs need a timestamped pose snapshot")
    if not live and relative and not config.telemetry_path:
        raise ValueError("Relative positions require telemetry")
    it = iter(itertools.islice(source, limit))
    first = next(it, None)
    if first is None:
        raise Incomplete("No input frames")
    height, width = first.image.shape[:2]
    ordered = itertools.chain((first,), it)
    del first
    pose = Pose(config, relative)
    projector = Projector(config, width, height, relative, pose=pose)
    def packets():
        for i, frame in enumerate(ordered):
            if frame.image.shape[:2] != (height, width):
                raise Incomplete("Camera dimensions changed while tracking")
            writer.current = frame
            yield i, frame.time_s, frame.image

    def live_pose(fid, ts):
        return writer.current.pose, writer.current.sync

    # capacity=1 guarantees the sink consumes this exact buffer before the generator advances.
    graph = Engine(vision, live_pose if live else pose, projector, parallel=False, capacity=1, bus=bus)
    try:
        return graph.run(packets(), writer, expected=None, strict=False, stop=stop)
    finally:
        writer.current = None
