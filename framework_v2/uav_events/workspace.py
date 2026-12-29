"""Local flight import, compatibility checks and asynchronous, create-only jobs."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from uav_monitoring.config import PipelineConfig

from .adapters import Pose, Projector, VideoSource
from .engine import Bus
from .server import Request, STATIC, ASSETS, open_projection
from .sessions import process, replay, DB
from .store import Store

HOME = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = HOME.parent / "runs/detection_lab/weights/visdrone_yolo11n/7207f1d976e1e88a3806e8aadc438424d6375237/best.pt"
VEHICLES = (3, 4, 5, 8)
MAX_UPLOAD = 4 * 1024**3
KEY = r"[a-f0-9]{32}"
PAGES = {"/": "workspace.html", "/workspace.js": "workspace.js", "/workspace.css": "workspace.css"}
CALIBRATION = {"/local_area" + ext: "local_area" + ext for ext in (".html", ".css", ".js")}
MIMES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}


def numeric(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Enter a finite number for {name}")
    return float(value)


def nominal_coverage(times, n, fps, gap):
    """Count nominal samples inside both interpolation endpoints, including exact matches."""
    def ranges():
        for i, t in enumerate(times):
            if i:
                yield max(times[i-1], t-gap), min(t, times[i-1]+gap)
            yield t, t
    count, last = 0, -1
    for lo, hi in ranges():
        if hi < lo or hi < 0 or lo > (n-1)/fps:
            continue
        start = max(last+1, math.ceil(max(0., lo)*fps - 1e-9))
        end = min(n-1, math.floor(min((n-1)/fps, hi)*fps + 1e-9))
        if end >= start:
            count += end - start + 1
            last = end
    return count


def prepare_pose(data, folder, video):
    """Use only explicit camera and clock inputs. Never infer camera tilt from a filename."""
    mode = data.get("mode", "video")
    if mode not in ("video", "relative", "geographic"):
        raise ValueError("Select video, relative or geographic mode")
    info = {"mode": mode, "frames": video["frames"]}
    if mode == "video":
        return {}, info
    if data.get("confirmed") is not True:
        raise ValueError("Confirm the clock, height above the surface and camera mounting")
    csv_text = data.get("telemetry")
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValueError("Attach synchronized telemetry CSV")
    offset = numeric(data.get("offset", 0), "clock offset")
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    columns = ["timestamp", "altitude", "roll", "pitch", "yaw"]
    if mode == "geographic":
        columns += ["latitude", "longitude"]
    missing = set(columns) - set(reader.fieldnames or ())
    if missing:
        raise ValueError("Missing telemetry fields: " + ", ".join(sorted(missing)))
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Duplicate telemetry header")
    path = folder / "telemetry.csv"
    times = []
    with path.open("x", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        for row in reader:
            try:
                parsed = {k: float(row[k]) for k in columns}
                if not all(math.isfinite(x) for x in parsed.values()) or None in row:
                    raise ValueError
                parsed["timestamp"] += offset
            except (TypeError, ValueError, KeyError) as e:
                raise ValueError(f"Invalid telemetry on line {reader.line_num}") from e
            if parsed["altitude"] <= 0:
                raise ValueError(f"Height above ground must be positive on line {reader.line_num}")
            out.writerow(parsed)
            times.append(parsed["timestamp"])
    opts = dict(telemetry_path=path, max_sync_gap_s=numeric(data.get("max_gap", .5), "maximum gap"))
    if data.get("camera") is not None:
        camera = data["camera"]
        if not isinstance(camera, dict) or not {"width", "height", "K"}.issubset(camera):
            raise ValueError("Camera JSON must supply width, height and K")
        opts["camera_calibration_path"] = folder / "camera.json"
        opts["camera_calibration_path"].write_text(json.dumps(camera, allow_nan=False), encoding="utf8")
    else:
        opts.update(horizontal_fov_deg=numeric(data.get("hfov"), "horizontal FOV"),
                    vertical_fov_deg=numeric(data.get("vfov"), "vertical FOV"))
    cfg = PipelineConfig(video_path=folder, strict=True, **opts)
    cfg.validate(require_inputs=False)
    relative = mode == "relative"
    pose = Pose(cfg, relative)
    Projector(cfg, video["width"], video["height"], relative, pose=pose)
    start, end = pose.series.first_timestamp, pose.series.last_timestamp
    duration = (video["frames"] - 1) / video["fps"]
    info.update(samples=len(pose.series), first=start, last=end,
                nominal_overlap_s=max(0., min(end, duration) - max(0., start)),
                clock_offset_s=offset)
    if end < 0 or start > duration:
        raise ValueError("No overlap on the nominal video timeline. Check the clock offset.")
    info["nominal_available"] = nominal_coverage(times, video["frames"], video["fps"], cfg.max_sync_gap_s)
    if not info["nominal_available"]:
        raise ValueError("No usable poses at the nominal frame times. Check clock offset and telemetry gaps.")
    return opts, info


def describe_video(path):
    try:
        source = VideoSource(PipelineConfig(video_path=path, strict=True))
    except ImportError as exc:
        raise ValueError("Import requires OpenCV. Use the project environment.") from exc
    try:
        if source.width * source.height > 34_000_000:
            raise ValueError("Unsupported frame dimensions")
        return dict(width=source.width, height=source.height, frames=source.expected, fps=source.fps)
    finally:
        source.close()


def save_video(stream, length, directory):
    if not 0 < length <= MAX_UPLOAD:
        raise ValueError("Select a video up to 4 GiB")
    if length + 256 * 1024**2 > shutil.disk_usage(directory).free:
        raise ValueError("Insufficient free disk space for the recording")
    header = stream.read(min(length, 16))
    if header[4:8] == b"ftyp":
        suffix = ".mp4"
    elif header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        suffix = ".avi"
    else:
        raise ValueError("Choose an MP4, MOV or AVI recording")
    path = directory / ("recording" + suffix)
    with path.open("xb") as dest:
        dest.write(header)
        remaining = length - len(header)
        while remaining:
            part = stream.read(min(remaining, 1024**2))
            if not part:
                raise ValueError("Upload ended before the last byte")
            dest.write(part)
            remaining -= len(part)
    return path


@dataclass
class Job:
    id: str
    title: str
    expected: int
    stage: str
    stop: threading.Event
    count: int = 0
    error: str = ""


class Workspace(ThreadingHTTPServer):
    """One active model instance. A session is registered only after a complete run."""
    workspace = True
    clips = None
    daemon_threads = False

    def __init__(self, root, port=0, *, model=DEFAULT_MODEL, device="cpu", threads=2, classes=VEHICLES):
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.model = Path(model).resolve()
        self.device, self.threads, self.classes = device, threads, classes
        self.lock = threading.RLock()
        self.jobs, self.uploads, self.sessions, self.library = {}, {}, {}, {}
        self.warnings = []
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="flight-import")
        self.staging = tempfile.TemporaryDirectory(dir=self.root, prefix="incoming-")
        try:
            for d in sorted(self.root.iterdir(), key=lambda p: p.stat().st_mtime):
                if not re.fullmatch(KEY, d.name):
                    continue
                try:
                    if not (d / DB).is_file() or (d / DB).resolve() != d / DB:
                        raise ValueError("Missing or invalid session database")
                    self.register(d.name)
                except (ValueError, OSError, sqlite3.Error, LookupError, TypeError, ImportError, AttributeError) as exc:
                    self.warnings.append(f"{d.name} · {exc}")
            super().__init__(("127.0.0.1", port), WorkspaceRequest)
        except BaseException:
            self.release()
            raise

    def release(self):
        for job in self.jobs.values():
            job.stop.set()
        self.worker.shutdown(wait=True)
        for _, store, _ in self.sessions.values():
            store.close()
        self.staging.cleanup()

    def server_close(self):
        super().server_close()
        self.release()

    def register(self, key):
        folder = self.root / key
        db = Store(folder / DB)
        try:
            m = db.meta()
            if m["status"] != "finished":
                raise ValueError(f'Unfinished recording ({m["status"]})')
            projector = open_projection(folder, m)
            entry = dict(id=key, title=m["title"], width=m["width"], height=m["height"],
                         frames=m["stats"]["frames"], fps=m["fps"], mode=m["mode"],
                         observations=m["stats"]["observations"], run_id=m["run_id"])
            if m["mode"] == "local":
                entry["calibration"] = m["provenance"]["calibration"]
            if m["mode"] in ("relative", "geographic"):
                entry["pose_frames"] = db.synchronized_count()
            with self.lock:
                self.sessions[key] = folder, db, projector
                self.library[key] = entry
        finally:
            if key not in self.sessions:
                db.close()

    def state(self):
        with self.lock:
            return dict(flights=list(reversed(self.library.values())), warnings=self.warnings.copy(),
                        jobs=[dict(job_id=j.id, title=j.title, count=j.count, expected=j.expected,
                                   stage=j.stage, error=j.error) for j in reversed(self.jobs.values())],
                        model=self.model.name, device=self.device,
                        ready=self.model.is_file() and all(importlib.util.find_spec(name) is not None
                            for name in ("cv2", "ultralytics", "torch")),
                        free_gib=round(shutil.disk_usage(self.root).free / 1024**3, 1))

    def stage(self, stream, length):
        tmp = tempfile.TemporaryDirectory(dir=self.staging.name)
        try:
            path = save_video(stream, length, Path(tmp.name))
            video = describe_video(path)
            key = uuid4().hex
            with self.lock:
                for k, (old, _, _, when) in list(self.uploads.items()):
                    if time.monotonic() - when > 3600:
                        self.uploads.pop(k)
                        old.cleanup()
                self.uploads[key] = (tmp, path, video, time.monotonic())
            return dict(video_id=key, **video)
        except BaseException:
            tmp.cleanup()
            raise

    def submit(self, data, *, check=False, local=None):
        with self.lock:
            parent = data.get("parent_id")
            token = data.get("video_id")
            if bool(token) == bool(parent):
                raise ValueError("Choose one uploaded video or recorded session")
            if parent:
                if parent not in self.library:
                    raise ValueError("Recording unavailable")
                video = self.library[parent]
                if local is not None:
                    from .local_area import check_local
                    check_local(local, self.sessions[parent][1].meta())
                if local is None and (video["mode"] != "video" or data.get("mode","video") == "video"):
                    raise ValueError("Add telemetry to the original video-only recording")
                title = video["title"] + (" · Area" if local is not None else " · Telemetry")
            else:
                if token not in self.uploads:
                    raise ValueError("Video expired. Select the recording again.")
                _, path, video, _ = self.uploads[token]
                title = str(data.get("title", "")).strip()[:100] or "Flight"
            if not check and any(j.stage not in ("finished","error","stopped") for j in self.jobs.values()):
                raise ValueError("Another flight is processing. Wait for it to finish.")
            root = tempfile.TemporaryDirectory(dir=self.staging.name)
            try:
                if local is None:
                    opts, plan = prepare_pose(data, Path(root.name), video)
                    if check:
                        return plan
                else:
                    opts = {}
                if not parent and not self.model.is_file():
                    raise ValueError("Select trusted local weights when starting the workspace")
                job = Job(uuid4().hex, title, video["frames"], "Preparing", threading.Event())
                self.jobs[job.id] = job
                upload = self.uploads.pop(token) if token else None
                self.worker.submit(self.run_job, job, root, upload, parent, opts, video,
                                   data.get("mode") == "relative", local)
                root = None
                return dict(job_id=job.id)
            finally:
                if root is not None:
                    root.cleanup()

    def run_job(self, job, temp, upload, parent, opts, video, relative, local):
        bus = Bus()
        reserve = 256 * 1024**2 + 4 * video["width"] * video["height"] * 4
        def check_space(event=None):
            if shutil.disk_usage(self.root).free < reserve:
                raise OSError("Low disk space. Choose a shorter recording.")
        def progress(e):
            job.count = e.key.frame_id + 1
        bus.subscribe("FrameReady", check_space)
        bus.subscribe("FrameStored", progress)
        out = self.root / job.id
        common = dict(bus=bus, stop=job.stop, capacity=3)
        try:
            check_space()
            if local is not None:
                from .local_area import replay_local
                job.stage = "Calibrating"
                meta = replay_local(self.root / parent, out, local, title=job.title, **common)
            elif parent:
                job.stage = "Projecting"
                meta = replay(self.root / parent, out, changes=opts, relative=relative, title=job.title, **common)
            else:
                job.stage = "Detecting and tracking"
                cfg = PipelineConfig(video_path=upload[1], model=str(self.model), tracker="botsort_motion.yaml",
                                     imgsz=960, confidence=.30, iou=.70, classes=self.classes,
                                     strict=True, device=self.device, cpu_threads=self.threads, **opts)
                meta = process(cfg, out, title=job.title, relative=relative, **common)
            if meta["status"] == "finished":
                self.register(job.id)
                job.stage = "finished"
            else:
                job.stage = "stopped"
        except Exception as exc:
            job.error = str(exc) or type(exc).__name__
            job.stage = "stopped" if job.stop.is_set() else "error"
        finally:
            if job.stage != "finished" and out.exists():
                with self.lock:
                    self.warnings.append(f"{job.id} · {job.stage} · Incomplete recording kept for inspection")
            temp.cleanup()
            if upload:
                upload[0].cleanup()


class WorkspaceRequest(Request):
    def is_page(self, path):
        return path == "/" or bool(re.fullmatch(f"/clips/{KEY}/(local_area.html)?", path))

    def asset(self, filename):
        p = STATIC / filename
        return self.send(p.read_bytes(), MIMES[p.suffix] + "; charset=utf-8")

    def body(self, limit=16 * 1024**2):
        length = int(self.headers.get("Content-Length", 0))
        if self.headers.get_content_type() != "application/json" or not 0 < length <= limit:
            raise ValueError("Invalid JSON request or file too large")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    def route_local(self, url):
        path, server = url.path, self.server
        if self.command == "GET":
            if path in PAGES:
                return self.asset(PAGES[path])
            if path == "/api/workspace":
                return self.send(server.state())
        if self.command == "POST":
            if path == "/api/video":
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Expected a binary recording")
                return self.send(server.stage(self.rfile, int(self.headers.get("Content-Length", 0))), status=201)
            if path in ("/api/check", "/api/start"):
                check = path == "/api/check"
                return self.send(server.submit(self.body(), check=check), status=200 if check else 202)
            if m := re.fullmatch(f"/api/stop/({KEY})", path):
                with server.lock:
                    if m[1] in server.jobs:
                        server.jobs[m[1]].stop.set()
                        return self.send({"requested": True})
        if self.command == "DELETE" and (m := re.fullmatch(f"/api/video/({KEY})", path)):
            with server.lock:
                item = server.uploads.pop(m[1], None)
                if item:
                    item[0].cleanup()
                return self.send({"discarded": bool(item)})
        if m := re.fullmatch(f"/clips/({KEY})(/.*)", path):
            key, part = m.groups()
            if key in server.sessions:
                if self.command == "GET":
                    if part in CALIBRATION:
                        return self.asset(CALIBRATION[part])
                    if part in ASSETS:
                        return self.asset(ASSETS[part])
                if self.command == "POST" and part == "/api/local-check":
                    from .local_area import check_local
                    return self.send(check_local(self.body(1024**2), server.sessions[key][1].meta()))
                if self.command == "POST" and part == "/api/local-area":
                    return self.send(server.submit({"parent_id":key}, local=self.body(1024**2)), status=202)
                return self.recording_route(key, part, url)
        return self.send({"error":"Recording or route unavailable"}, status=404)
