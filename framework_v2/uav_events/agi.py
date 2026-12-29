"""Read-only adapter for saved AGI-Coop observations in the flight review client."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from http.client import HTTPConnection, HTTPException
from http.server import ThreadingHTTPServer
from pathlib import Path

from .server import Request, STUDIES, _number
from .store import track_summary


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "runs/agi_coop/viewer.json"


def _sources(manifest):
    yield manifest, ""
    if manifest.name == "viewer.json":
        for relative, prefix in (("viewer_1280.json", "hi_"), ("nms_960/viewer.json", "nms_")):
            alternate = manifest.parent / relative
            if alternate.is_file():
                yield alternate, prefix


def _run_key(file, content):
    # A second launch must not reuse a prior pilot or an older set of results.
    digest = hashlib.sha256(str(file).encode())
    digest.update(content)
    return digest.hexdigest()


def existing_viewer(port, manifest):
    """Return a local URL only for a matching experiment. Never follow redirects."""
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        location = response.getheader("Location", "")
        key = response.getheader("X-AGI-Run")
        if response.status != 302 or not key or not re.fullmatch(r"/clips/[A-Za-z0-9_-]+/", location):
            return None
    except (OSError, HTTPException):
        return None
    finally:
        connection.close()
    expected = ".".join(_run_key(p, p.read_bytes()) for p, _ in _sources(Path(manifest).resolve()))
    if key == expected:
        return f"http://127.0.0.1:{port}{location}"
    return None


def _rectangle(box):
    if len(box) != 4 or not all(map(_number, box)) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Invalid image rectangle")
    return dict(zip(("x1", "y1", "x2", "y2"), box))


def _target(point):
    box = _rectangle(point["bbox"])
    tid, score = point["id"], point["confidence"]
    if tid is not None and (type(tid) is not int or tid < 0):
        raise ValueError("Invalid track ID")
    if not _number(score) or not 0 <= score <= 1:
        raise ValueError("Invalid detection confidence")
    target = {"tracking_id": tid, "class": point["cls"], "confidence": score, "bbox": box,
              "local_x_m": point.get("x"), "local_y_m": point.get("y")}
    if point.get("ref_id") is not None:
        target["evaluation"] = dict(reference_id=point["ref_id"], local_x_m=point.get("ref_x"),
                                    local_y_m=point.get("ref_y"), error_m=point.get("error"),
                                    strict=point.get("strict"), iou=point.get("iou"),
                                    detector_match=point.get("raw_match"),
                                    consistent_id=point.get("consistent"), moving=point.get("moving"))
    return target


def _label(value):
    # No spreadsheet formulas in text columns, including dataset-supplied IDs.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


class Recording:
    """Adapt the measured tracks to the common session format, leaving the inputs unchanged."""

    def __init__(self, clip, root, directory):
        fps = clip["fps"]
        if not _number(fps) or fps <= 0 or not clip["frames"]:
            raise ValueError("Expected a nonempty recording with a positive frame rate")
        self.meta = dict(title=clip["title"], source_id=clip["id"], run_id="agi_coop",
                         width=clip["width"], height=clip["height"], fps=fps, status="finished",
                         provenance=dict(kind="agi_coop"), summary=clip["summary"])
        self.frames = []
        self.images = []
        self.directory = directory
        self.source_ids = tuple(row.get("source_id") for row in clip["frames"])
        rows = []
        for fid, row in enumerate(clip["frames"]):
            if row["id"] != fid:
                raise ValueError("AGI-Coop frames must be zero based within each clip")
            image = (root / row["image"]).resolve()
            if image.suffix.lower() not in {".jpg", ".jpeg"} or not image.is_relative_to(directory):
                raise ValueError("Frame must be a JPEG in the run's frames directory")
            if not image.is_file():
                raise FileNotFoundError(image)
            self.images.append(image)
            refs = [dict(id=r["id"], bbox=_rectangle(r["bbox"]), local_x_m=r.get("x"),
                         local_y_m=r.get("y")) for r in row.get("ref_boxes", [])]
            targets = [_target(point) for point in row["points"]]
            self.frames.append(dict(frame_id=fid, source_id=row.get("source_id", fid),
                                    timestamp=fid/fps, targets=targets, references=refs))
            seen = set()
            for t in targets:
                tid = t["tracking_id"]
                if tid is None:
                    continue
                if tid in seen:
                    raise ValueError("A frame cannot repeat a track ID")
                seen.add(tid)
                b = t["bbox"]
                area = (b["x2"]-b["x1"]) * (b["y2"]-b["y1"])
                rows.append((tid, fid, t["class"], t["confidence"], area))
        self.tracks = track_summary(rows)
        # Select the most informative frame for inspection, not as a scoring filter.
        self.start = max(self.frames, key=lambda f: (
            sum(_number(t.get("evaluation", {}).get("error_m")) for t in f["targets"]),
            len(f["targets"])))
        self.start_count = sum(_number(t.get("evaluation", {}).get("error_m"))
                               for t in self.start["targets"])
        self.meta["start_frame"] = self.start["frame_id"]

    def aligned_with(self, other):
        return (other is not None and self.meta["fps"] == other.meta["fps"]
                and all(i is not None for i in self.source_ids)
                and self.source_ids == other.source_ids)

    def link_view(self, key, label, other):
        paired = other.frames[self.meta["start_frame"]]
        available = [p["evaluation"]["reference_id"] for p in paired["targets"] if "evaluation" in p]
        self.meta.update(view_key=key, view_label=label, other_start_refs=available)

    def csv(self):
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["clip", "frame", "source_frame", "elapsed_s", "track_id", "class", "confidence",
                         "x1_px", "y1_px", "x2_px", "y2_px", "local_x_m", "local_y_m",
                         "reference_id", "reference_x_m", "reference_y_m", "error_m", "strict",
                         "iou", "detector_match", "consistent_id", "reference_moving"])
        for frame in self.frames:
            for t in frame["targets"]:
                ref = t.get("evaluation", {})
                writer.writerow(map(_label, (self.meta["source_id"], frame["frame_id"], frame["source_id"],
                                              frame["timestamp"], t["tracking_id"], t["class"], t["confidence"],
                                              *t["bbox"].values(), t["local_x_m"], t["local_y_m"],
                                              ref.get("reference_id"), ref.get("local_x_m"),
                                              ref.get("local_y_m"), ref.get("error_m"), ref.get("strict"),
                                              ref.get("iou"), ref.get("detector_match"),
                                              ref.get("consistent_id"), ref.get("moving"))))
        return stream.getvalue().encode("utf-8")


class AGIRequest(Request):
    def end_headers(self):
        if getattr(self, "path", None) == "/" and self.command == "GET":
            self.send_header("X-AGI-Run", self.server.run_key)
        super().end_headers()

    def is_page(self, path):
        return super().is_page(path) or path == "/" or bool(re.fullmatch(r"/clips/[\w-]+/", path))

    def recording_route(self, key, path, url):
        if self.command != "GET":
            return self.send({"error": "Read-only experiment"}, status=405)
        recording = self.server.recordings[key]
        if path == "/api/session":
            return self.send(dict(meta=recording.meta, tracks=recording.tracks, frames=recording.frames,
                                  markers=[], public_datasets=(STUDIES / "berlin/errors.csv").is_file(),
                                  clips=[dict(id=k, title=r.meta["title"], active=k == key)
                                         for k, r in self.server.recordings.items()]))
        if path == "/api/export/csv":
            return self.send(recording.csv(), "text/csv; charset=utf-8", download=key + ".csv")
        if path == "/api/export/jsonl":
            payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in recording.frames)
            return self.send(payload.encode(), "application/x-ndjson", download=key + ".jsonl")
        match = re.fullmatch(r"/api/(frame|record)/([0-9]{1,8})", path)
        if match and int(match[2]) < len(recording.frames):
            i = int(match[2])
            if match[1] == "record":
                return self.send(recording.frames[i])
            file = recording.images[i]
            if file.resolve().is_relative_to(recording.directory):
                return self.send(file.read_bytes(), "image/jpeg")
        return self.send({"error": "Not found"}, status=404)


class AGIServer(ThreadingHTTPServer):
    """Serve only the selected manifest's assets, bound to IPv4 loopback."""

    allow_reuse_address = False

    def __init__(self, port=0, *, manifest=DEFAULT, root=ROOT):
        manifest = Path(manifest).resolve()
        self.recordings = {}
        keys = []
        for file, prefix in _sources(manifest):
            content = file.read_bytes()
            keys.append(_run_key(file, content))
            data = json.loads(content)
            same_size = {}
            for clip in data["clips"]:
                key = prefix + clip["id"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in self.recordings:
                    raise ValueError("Invalid or duplicate recording ID")
                other = self.recordings.get(clip["id"]) if prefix == "hi_" else None
                recording = Recording(clip, Path(root), file.parent / "frames")
                if prefix == "nms_" or file.parent.name == "nms_960":
                    recording.meta["title"] = "Shared NMS · " + clip["title"]
                    recording.meta["provenance"]["shared_nms"] = True
                self.recordings[key] = recording
                same_size[clip["id"]] = recording
                if recording.aligned_with(other):
                    other.meta.update(compare_key=key, compare_size=1280)
                    recording.meta.update(compare_key=clip["id"], compare_size=960)
            # The escort camera joins from interval 2. Never pair equal local frame
            # numbers across unrelated source intervals or different detector inputs.
            for name, hover in same_size.items():
                pair = re.fullmatch(r"cam3_([2-9]|[1-9][0-9]+)", name)
                if pair:
                    sibling = "cam4_" + pair[1]
                    escort = same_size.get(sibling)
                    if hover.aligned_with(escort):
                        hover.link_view(prefix + sibling, "Escort", escort)
                        escort.link_view(prefix + name, "Hover", hover)
            if not self.recordings:
                raise ValueError("No clips found in the AGI-Coop run")
            if not prefix:
                self.default = max(self.recordings, key=lambda k: self.recordings[k].start_count)
            del data, content
        self.run_key = ".".join(keys)
        self.clips = {self.default: self.recordings[self.default].meta["title"]}
        self.clips.update({k: r.meta["title"] for k, r in self.recordings.items()})
        super().__init__(("127.0.0.1", port), AGIRequest)
