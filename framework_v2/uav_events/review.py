"""Read-only, prediction-only review of AGI-Coop clips in local metres.

No viewer manifest, evaluation results, annotation files or annotation-area
filter enter this adapter. The supplied camera calibration is still the one
fitted by the dataset authors. It is not an independent measurement of GPS.
"""
from __future__ import annotations

import csv
import io
import json
import re
from http.server import ThreadingHTTPServer
from pathlib import Path

from .agi import AGIRequest, ROOT, _target
from .server import _number
from .store import track_summary

DEFAULT_RUN = ROOT / "runs" / "agi_coop"
SIZES = (960, 1280)
# Projections and boxes are in the *original* frame, not the scaled JPEG preview.
FRAME_SIZE = (3840, 2160)
FPS = 10
HEIGHT = 0.75


def _coordinates(x, y):
    if x is None and y is None:
        return False
    if not (_number(x) and _number(y)):
        raise ValueError("Expected two finite local coordinates or a missing pair")
    return True


def vehicle_category(label):
    if label not in ("car", "van", "truck", "bus"):
        raise ValueError("Unexpected vehicle class")
    return label


def prediction(point):
    """Whitelist inputs and rebuild each public object, including nested fields."""
    vehicle_category(point["cls"])
    target = _target({k: point[k] for k in ("id", "bbox", "cls", "confidence")})
    if _coordinates(point.get("x"), point.get("y")):
        target.update(local_x_m=point["x"], local_y_m=point["y"])
        upper = point.get("upper")
        if upper is not None:
            if not isinstance(upper, list) or len(upper) != 2:
                raise ValueError("Invalid alternative projection")
            if _coordinates(*upper):
                target["alternative"] = dict(local_x_m=upper[0], local_y_m=upper[1], height_m=HEIGHT)
    elif point.get("geolocation_error") in ("missing_camera_pose", "no_ground_intersection"):
        target["geolocation_error"] = point["geolocation_error"]
    return target


def clip_files(root, stage="projected"):
    """Only explicitly allowed AGI-Coop clip names can become routes."""
    root = Path(root).resolve()
    for size in SIZES:
        folder = root / f"{stage}_{size}"
        for file in sorted(folder.glob("cam*.json")):
            if not re.fullmatch(r"cam(?:3_[1-4]|4_[2-4])", file.stem):
                raise ValueError(f"Unsupported AGI-Coop clip {file.stem}")
            if file.resolve() != file:
                raise ValueError("Expected a local clip file")
            yield size, file


def projected_clips(root):
    for size, file in clip_files(root):
        yield size, file.stem, json.loads(file.read_bytes())["frames"]


def clip_key(name, size):
    return ("hi_" if size == 1280 else "") + name


def frame_ids(frames):
    result = []
    for i, row in enumerate(frames):
        source_id = row["source_id"]
        if type(row["id"]) is not int or row["id"] != i:
            raise ValueError("Clip frame IDs must start at zero without gaps")
        if not isinstance(source_id, str) or not re.fullmatch(r"[0-9]{6}", source_id):
            raise ValueError("Expected a six-digit source frame ID")
        if i and int(source_id) != int(result[-1]) + 1:
            raise ValueError("Discontinuous source frame IDs within a clip")
        result.append(source_id)
    if not result:
        raise ValueError("Empty projected recording")
    return tuple(result)


class ReviewRecording:
    def __init__(self, root, name, size, frames, *, quality=False):
        self.source_ids = frame_ids(frames)
        self.images, self.frames = [], []
        self.directory = root / "frames" / name
        if self.directory.resolve() != self.directory:
            raise ValueError("Expected a local preview directory")
        rows = []
        for i, row in enumerate(frames):
            image = self.directory / f"{i}.jpg"
            if not image.is_file():
                raise FileNotFoundError(image)
            self.images.append(image)
            targets = [prediction(point) for point in row["tracks"]]
            self.frames.append(dict(frame_id=i, timestamp=i/FPS, source_id=row["source_id"],
                                    targets=targets))
            seen = set()
            for t in targets:
                tid = t["tracking_id"]
                if tid is None:
                    continue
                if tid in seen:
                    raise ValueError("Duplicate ID in one frame")
                seen.add(tid)
                b = t["bbox"]
                area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
                rows.append((tid, i, t["class"], t["confidence"], area))
        self.tracks = track_summary(rows)
        label = "Hover" if name.startswith("cam3") else "Escort"
        summary = dict(frames=len(frames), tracks=len(self.tracks), detector_size=size,
                       observations=sum(len(f["targets"]) for f in self.frames))
        self.meta = dict(title=f"{label} · Clip {name[-1]} · {size} px",
                         run_id=f"agi_review_{size}", source_id=name,
                         width=FRAME_SIZE[0], height=FRAME_SIZE[1], fps=FPS, start_frame=0,
                         status="finished", provenance={"kind": "agi_review"}, summary=summary)
        if root.name == f"nms_{size}":
            self.meta["title"] += " · Shared NMS"
            self.meta["run_id"] += "_shared_nms"
            self.meta["provenance"]["agnostic_nms"] = True
        if quality:
            from .quality import enhance
            self.meta["quality"] = enhance(self.frames)

    def csv(self):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        extra = (["limited_x_m", "limited_y_m", "edge_clipped", "refined_x_m", "refined_y_m", "review_flag"]
                 if "quality" in self.meta else [])
        writer.writerow(["run_id", "clip", "frame", "source_frame", "elapsed_s", "track_id",
                         "class", "confidence", "x1_px", "y1_px", "x2_px", "y2_px",
                         "local_x_m", "local_y_m", "alternative_x_m", "alternative_y_m",
                         "alternative_height_m", *extra])
        for frame in self.frames:
            for t in frame["targets"]:
                alt = t.get("alternative", {})
                ref = t.get("refined", {})
                limited = t.get("limited", {})
                fields = [limited.get("local_x_m"), limited.get("local_y_m"),
                          int(bool(t.get("edge_clipped"))), ref.get("local_x_m"),
                          ref.get("local_y_m"), t.get("review_flag")] if extra else []
                writer.writerow((self.meta["run_id"], self.meta["source_id"], frame["frame_id"],
                                 frame["source_id"], frame["timestamp"], t["tracking_id"],
                                 t["class"], t["confidence"], *t["bbox"].values(),
                                 t["local_x_m"], t["local_y_m"], alt.get("local_x_m"),
                                 alt.get("local_y_m"), alt.get("height_m"), *fields))
        return stream.getvalue().encode("utf-8")


class ReviewRequest(AGIRequest):
    def study_route(self, path):
        return self.send({"error": "Not found"}, status=404)

    def recording_route(self, key, path, url):
        if self.command == "GET" and path == "/api/session":
            r = self.server.recordings[key]
            return self.send(dict(meta=r.meta, tracks=r.tracks, frames=r.frames, markers=[],
                                  public_datasets=False, clips=[
                                      dict(id=k, title=title, active=k == key)
                                      for k, title in self.server.clips.items()]))
        return super().recording_route(key, path, url)


class ReviewServer(ThreadingHTTPServer):
    """Use forecasts and previews only. Separate service from AGIServer by design."""
    allow_reuse_address = False
    run_key = "prediction-only"

    def __init__(self, port=0, *, root=DEFAULT_RUN, clips=None, quality=False):
        root = Path(root).resolve()
        self.recordings = {}
        for size, name, frames in projected_clips(root) if clips is None else clips:
            key = clip_key(name, size)
            if size not in SIZES or key in self.recordings or not re.fullmatch(r"cam(?:3_[1-4]|4_[2-4])", name):
                raise ValueError("Invalid or duplicate AGI-Coop recording")
            try:
                self.recordings[key] = ReviewRecording(root, name, size, frames, quality=quality)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid projections in {name}: {exc}") from exc
        if not self.recordings:
            raise ValueError(f"No projected clips in {root} (expected projected_960 or projected_1280)")
        self.clips = {key: r.meta["title"] for key, r in self.recordings.items()}
        self.default = next(iter(self.clips))
        for recording in self.recordings.values():
            name = recording.meta["source_id"]
            size = recording.meta["summary"]["detector_size"]
            other_size = 1280 if size == 960 else 960
            alternate = clip_key(name, other_size)
            other = self.recordings.get(alternate)
            if other:
                if other.source_ids != recording.source_ids:
                    raise ValueError(f"Resolution variants must use the same source frames in {name}")
                recording.meta.update(compare_key=alternate, compare_size=other_size)
            hover = name.startswith("cam3")
            sibling = clip_key(("cam4" if hover else "cam3") + name[4:], size)
            other = self.recordings.get(sibling)
            if other and recording.source_ids == other.source_ids:
                recording.meta.update(view_key=sibling, view_label="Escort" if hover else "Hover")
        super().__init__(("127.0.0.1", port), ReviewRequest)
