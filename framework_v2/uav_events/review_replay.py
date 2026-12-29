"""Feed saved AGI-Coop vision and camera poses through the same Engine as Blender.

The replay needs the camera JSON files but no labels, annotation rectangle,
scoring scripts or trained model. Recompute local coordinates in the tilted
map frame, independently of the NED conversion used by the offline scorer.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .agi import ROOT, _rectangle
from .engine import Engine
from .review import FPS, FRAME_SIZE, HEIGHT, clip_files, clip_key, frame_ids, prediction, vehicle_category
from .server import _number
from .store import Store

DEFAULT_CAMERAS = ROOT / "datasets/agi_coop/AGI_Coop_Demo/04062026_2"


def _array(values, shape):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite array of shape {shape}")
    return a


class Camera:
    """Demo camera poses in the local map frame, with z = z0 + gx*x + gy*y."""

    def __init__(self, data, agent):
        if data["agent"] != agent or tuple(data["image_size"]) != FRAME_SIZE:
            raise ValueError("Camera does not match this AGI-Coop stream")
        k = _array(data["intrinsic"], (3, 3))
        if k[0, 1] or k[1, 0] or not np.allclose(k[2], [0, 0, 1]) or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("Expected a zero-skew pinhole camera")
        self.focal, self.center = np.diag(k)[:2], k[:2, 2]
        self.distortion = _array(data["distortion"], (5,))
        plane = data["ground_plane"]
        self.z0, self.gx, self.gy = _array([plane[k] for k in ("z0", "gx", "gy")], (3,))
        self.frames = data["frames"]

    def pose(self, key, ts):
        # Never substitute a flight-log UAV attitude for a missing camera pose.
        row = self.frames.get(key)
        if row is None:
            return {}, {"status": "missing_camera_pose", "source_frame": key}
        extrinsic = _array(row["extrinsic"], (4, 4))
        rotation = extrinsic[:3, :3]
        if (not np.allclose(extrinsic[3], [0, 0, 0, 1])
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(rotation), 1.)):
            raise ValueError(f"Invalid camera extrinsic at {key}")
        origin = -rotation.T @ extrinsic[:3, 3]
        if not np.allclose(origin, _array(row["position"], (3,)), atol=.0001, rtol=0):
            raise ValueError(f"Inconsistent camera centre at {key}")
        return (dict(timestamp=ts, origin=origin.tolist(), rotation=rotation.tolist()),
                dict(status="calibrated_pose", source_frame=key))

    def _rays(self, pixels):
        # Invert five-coefficient Brown-Conrady distortion, using the same five
        # fixed-point iterations as the reference path's cv2.undistortPoints.
        x0, y0 = ((pixels - self.center) / self.focal).T
        x, y = x0, y0
        k1, k2, p1, p2, k3 = self.distortion
        if self.distortion.any():
            for _ in range(5):
                r2 = x*x + y*y
                radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
                if np.any(radial <= 0):
                    raise ValueError("Invalid radial distortion")
                dx = 2*p1*x*y + p2*(r2 + 2*x*x)
                dy = p1*(r2 + 2*y*y) + 2*p2*x*y
                x, y = (x0-dx)/radial, (y0-dy)/radial
        return np.column_stack((x, y, np.ones(len(x))))

    def project(self, fid, ts, pose, tracks):
        if not tracks:
            return []
        if not pose:
            return [dict(t, geolocation_error="missing_camera_pose") for t in tracks]
        boxes = np.array([list(t["bbox"].values()) for t in tracks])
        pixels = (boxes[:, :2] + boxes[:, 2:]) * .5
        origin = np.asarray(pose["origin"])
        directions = self._rays(pixels) @ np.asarray(pose["rotation"])
        height = origin[2] - self.z0 - self.gx*origin[0] - self.gy*origin[1]
        denom = self.gx*directions[:, 0] + self.gy*directions[:, 1] - directions[:, 2]
        for t, ray, scale in zip(tracks, directions, denom):
            if height <= 0 or scale <= 1e-9 or ray[2] >= -1e-9:
                t["geolocation_error"] = "no_ground_intersection"
                continue
            x, y = origin[:2] + ray[:2] * (height / scale)
            t.update(local_x_m=float(x), local_y_m=float(y))
            if height > HEIGHT:
                x, y = origin[:2] + ray[:2] * ((height - HEIGHT) / scale)
                t["alternative"] = dict(local_x_m=float(x), local_y_m=float(y), height_m=HEIGHT)
        return tracks


def _saved_vision(fid, row):
    # Input contains only boxes, classes, IDs and scores, without positions.
    detector = []
    for d in row["detector"]:
        score = d["confidence"]
        if not _number(score) or not 0 <= score <= 1:
            raise ValueError("Invalid detection confidence")
        detector.append(dict(category=vehicle_category(d["category"]),
                             bbox=list(_rectangle(d["bbox"]).values()), confidence=score))
    tracks = [prediction({k: t[k] for k in ("id", "cls", "bbox", "confidence")})
              for t in row["tracks"]]
    return detector, tracks


def _as_projection(frame):
    points = []
    for t in frame["targets"]:
        p = dict(id=t["tracking_id"], cls=t["class"], confidence=t["confidence"],
                 bbox=list(t["bbox"].values()), x=t["local_x_m"], y=t["local_y_m"])
        if "alternative" in t:
            upper = t["alternative"]
            p["upper"] = [upper["local_x_m"], upper["local_y_m"]]
        if "geolocation_error" in t:
            p["geolocation_error"] = t["geolocation_error"]
        points.append(p)
    return dict(id=frame["frame_id"], source_id=frame["synchronization"]["source_frame"],
                tracks=points)


def run_clip(vision, camera, store, *, bus=None, parallel=True):
    """Replay predictions in order, scope camera frame IDs to this clip."""
    frames = vision["frames"]
    ids = frame_ids(frames)
    source = ((fid, fid/FPS, row) for fid, row in enumerate(frames))
    engine = Engine(_saved_vision, lambda fid, ts: camera.pose(ids[fid], ts),
                    camera.project, bus=bus, parallel=parallel)
    return engine.run(source, store, expected=len(frames))


def _compare(output, baseline):
    if frame_ids(output) != frame_ids(baseline):
        raise ValueError("Source frames changed during replay")
    worst = observations = 0
    for row, other in zip(output, baseline):
        for t, expected in zip(row["tracks"], other["tracks"], strict=True):
            if any(t[k] != expected[k] for k in ("id", "cls", "bbox", "confidence")):
                raise ValueError(f"Unexpected track at source frame {row['source_id']}")
            for a, b in (([t.get("x"), t.get("y")], [expected.get("x"), expected.get("y")]),
                         (t.get("upper"), expected.get("upper"))):
                if a is None or b is None or None in a or None in b:
                    if not (a in (None, [None, None]) and b in (None, [None, None])):
                        raise ValueError(f"Projection availability changed at {row['source_id']}")
                    continue
                distance = math.dist(a, b)
                if not math.isfinite(distance) or distance > 1e-7:
                    raise ValueError(f"Projection mismatch at {row['source_id']}: {distance} m")
                worst = max(worst, distance)
            observations += 1
    return dict(observations=observations, max_difference_m=worst)


class _ProjectionBuffer:
    """Ephemeral sink for replay only. Persistent runs still use transactional Store."""

    def __init__(self, meta):
        self._meta = dict(meta, status="processing")
        self.frames = []

    def meta(self):
        return self._meta.copy()

    def append(self, packet):
        if self._meta["status"] != "processing" or packet["frame_id"] != len(self.frames):
            raise ValueError("Unexpected replay frame")
        # The Engine validates time/order and serialises each input and output
        # with allow_nan=False. Keep the Store uniqueness rule for non-null IDs.
        frame = _as_projection(packet)
        ids = [p["id"] for p in frame["tracks"] if p["id"] is not None]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate ID in one frame")
        if any(i > 2**63-1 for i in ids):
            raise ValueError("Track ID exceeds storage range")
        for p in frame["tracks"]:
            x1, y1, x2, y2 = p["bbox"]
            if not math.isfinite((x2-x1)*(y2-y1)):
                raise ValueError("Invalid bounding box area")
        self.frames.append(frame)

    def finish(self, status, **extra):
        self._meta.update(extra, status=status)


def project_clip(data, camera, meta, *, storage="memory", parallel=True):
    if not meta.get("run_id") or not meta.get("source_id"):
        raise ValueError("run_id and source_id are required")
    json.dumps(meta, allow_nan=False)
    if storage == "memory":
        buffer = _ProjectionBuffer(meta)
        result = run_clip(data, camera, buffer, parallel=parallel)
        return result, buffer.frames
    if storage != "sqlite":
        raise ValueError("Unknown replay store")
    with TemporaryDirectory(prefix="agi_review_") as tmp:
        with Store.create(Path(tmp)/"replay.sqlite", meta) as db:
            result = run_clip(data, camera, db, parallel=parallel)
            return result, [_as_projection(f) for f in db.frames(include_evaluation=False)]


def replay_clips(root, cameras=DEFAULT_CAMERAS, *, verification=None, storage="memory"):
    """Build the browser's projections from Engine outputs.

    Pass an empty dictionary for a full check against recorded projections.
    Otherwise projected_* files are not read at all.
    """
    paths = list(clip_files(root, stage="vision"))
    if not paths:
        raise ValueError("Replay needs saved vision clips in vision_960 or vision_1280")
    if verification is not None:
        if {(s, f.stem) for s, f in paths} != {(s, f.stem) for s, f in clip_files(root)}:
            raise ValueError("Vision and projection catalogs do not match")
    for size, file in paths:
        name = file.stem
        agent = int(name[3])
        raw = file.read_bytes()
        data = json.loads(raw)
        if (data["clip"] != name or data["config"]["imgsz"] != size
                or data["config"]["fps"] != FPS):
            raise ValueError(f"Incorrect vision settings for {name}")
        calibration = (Path(cameras)/f"camera_{agent}.json").read_bytes()
        camera = Camera(json.loads(calibration), agent)
        meta = dict(run_id=f"agi_review_{size}", source_id=name,
                    vision_sha256=hashlib.sha256(raw).hexdigest(),
                    camera_sha256=hashlib.sha256(calibration).hexdigest())
        result, frames = project_clip(data, camera, meta, storage=storage)
        if verification is not None:
            reference = json.loads((Path(root)/f"projected_{size}"/file.name).read_bytes())
            if any(reference[k] != meta[k] for k in ("camera_sha256", "vision_sha256")):
                raise ValueError(f"Vision or calibration differs from the recorded inputs for {name}")
            check = _compare(frames, reference["frames"])
            verification[clip_key(name, size)] = dict(
                **check, frames=len(frames), prediction_sha256=result["stats"]["prediction_sha256"])
        yield size, name, frames
