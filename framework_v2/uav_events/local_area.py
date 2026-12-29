"""Local survey replay from four anchors and two independent check points.

Only the four anchors fit each homography. Check residuals can veto a frame,
never adjust the solution. Positions are in the user's site axes, not ENU/GPS.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import numpy as np

from .engine import Engine, Incomplete, prediction_line
from .sessions import DB, digest, png, vision_only
from .store import Store

INPUT = "local_area.json"
_FIELDS = {"version", "source_id", "width", "height", "anchors", "checks", "tolerance_m",
           "rectified", "lens", "auto_track", "anchor", "frames"}


def _finite(value):
    return type(value) in (int, float) and abs(value) <= 1e8


def _pairs(values, count, dimensions=None):
    if (not isinstance(values, list) or len(values) != count
            or not all(isinstance(p, list) and len(p) == 2
                       and all(_finite(v) for v in p) for p in values)):
        raise ValueError(f"Expected {count} finite coordinate pairs")
    a = np.asarray(values, dtype=float)
    if dimensions and (np.any(a < 0) or np.any(a >= dimensions)):
        raise ValueError("Mark all six points inside the source image")
    return a


def _distinct(points):
    if len(set(map(tuple, points))) != len(points):
        raise ValueError("Anchors and check markers must be distinct")


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _quad(a):
    delta = np.roll(a, -1, axis=0) - a
    turns = _cross(delta, np.roll(delta, -1, axis=0))
    eps = np.max(np.abs(delta)) ** 2 * 1e-6
    if not (np.all(turns > eps) or np.all(turns < -eps)):
        raise ValueError("Use four non-collinear corners in perimeter order")


def _inside(a, p):
    delta = np.roll(a, -1, axis=0) - a
    turns = _cross(delta, p - a)
    eps = np.max(np.abs(delta)) ** 2 * 1e-9
    return np.all(turns >= -eps) or np.all(turns <= eps)


def _normalize(points):
    centre = points.mean(axis=0)
    scale = 1.0 / np.max(np.abs(points - centre))
    T = np.array([[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1.]])
    return (points - centre) * scale, T


def _fit(image, ground):
    _quad(image)
    uv, A = _normalize(image)
    xy, B = _normalize(ground)
    rows = []
    for (u, v), (x, y) in zip(uv, xy):
        rows.extend(([u, v, 1., 0., 0., 0., -x*u, -x*v],
                     [0., 0., 0., u, v, 1., -y*u, -y*v]))
    if np.linalg.cond(rows) > 1e8:
        raise ValueError("Unstable geometry. Use widely spaced corners")
    h = np.append(np.linalg.solve(rows, xy.ravel()), 1.).reshape(3, 3)
    return np.linalg.solve(B, h @ A)


def _apply(matrix, xy):
    z = matrix @ np.array([*xy, 1.])
    if abs(z[2]) < 1e-10 or not np.isfinite(z).all():
        raise ValueError("Projection too close to the horizon")
    return z[:2] / z[2]


def _lens(spec, width, height):
    if spec.get("rectified") is True and spec.get("lens") is None:
        return None
    lens = spec.get("lens")
    if spec.get("rectified") is not False or not isinstance(lens, dict):
        raise ValueError("Confirm rectified video or supply calibrated lens parameters")
    K, distortion = lens.get("K"), lens.get("distortion")
    if (lens.get("width") != width or lens.get("height") != height
            or not isinstance(K, list) or len(K) != 3
            or not all(isinstance(row, list) and len(row) == 3 and all(map(_finite, row)) for row in K)
            or K[0][0] <= 0 or K[1][1] <= 0 or K[2] != [0, 0, 1] or K[0][1] or K[1][0]
            or not isinstance(distortion, list) or len(distortion) not in (4, 5, 8, 12, 14)
            or not all(map(_finite, distortion))):
        raise ValueError("Expected matching image dimensions, zero-skew pinhole K and OpenCV distortion")
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("OpenCV is required to correct lens distortion") from exc
    return np.asarray(K, dtype=float), np.asarray(distortion, dtype=float)


def _undistort(points, lens):
    if lens is None:
        return points
    import cv2
    k, d = lens
    uv = cv2.undistortPoints(points.reshape(-1, 1, 2), k, d, P=k).reshape(-1, 2)
    if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 1e8:
        raise ValueError("Invalid lens correction")
    return uv


class LocalArea:
    """Read-only validated projections for recorded frames. No interpolation or extrapolation."""

    def __init__(self, config, width, height, frame_count=None):
        if not isinstance(config, dict) or type(config.get("version")) is not int or config["version"] != 1:
            raise ValueError("Expected local area calibration version 1")
        if config.get("width", width) != width or config.get("height", height) != height:
            raise ValueError("Calibration image dimensions differ from the source")
        self.width, self.height = width, height
        self.lens = _lens(config, width, height)
        self.anchor = config.get("anchor", "center")
        if self.anchor not in ("center", "bottom_center"):
            raise ValueError("Use center or bottom_center as the target pixel")
        self.tolerance = config.get("tolerance_m")
        if not _finite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Choose a positive check tolerance in metres")
        self.anchors = _pairs(config.get("anchors"), 4)
        self.checks = _pairs(config.get("checks"), 2)
        _quad(self.anchors)
        _distinct(np.vstack((self.anchors, self.checks)))
        if not all(_inside(self.anchors, p) for p in self.checks):
            raise ValueError("Both control markers must be within the measured area")
        self.solutions = {}
        self.status = {}
        rows = config.get("frames")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Provide at least one marked frame")
        for row in rows:
            self.add_frame(row, frame_count)

    def add_frame(self, row, count):
        fid = row.get("frame_id") if isinstance(row, dict) else None
        if (type(fid) is not int or fid < 0 or (count is not None and fid >= count)
                or fid in self.status):
            raise ValueError("Expected unique frame numbers within this recording")
        if row.get("lost") is True:
            if row.get("no_template"):
                self.status[fid] = dict(status="unavailable", code="local_tracking_unavailable",
                                        reason="A marker has low contrast or is within seven pixels "
                                               "of the image edge. Use new marks or manual frames.")
            else:
                self.status[fid] = dict(status="unavailable", code="local_tracking_lost",
                                        reason="Marker tracking failed. Mark six points again.")
            return
        dims = self.width, self.height
        points = np.vstack((_pairs(row.get("anchors"), 4, dims), _pairs(row.get("checks"), 2, dims)))
        _distinct(points)
        points = _undistort(points, self.lens)
        image = points[:4]
        matrix = _fit(image, self.anchors)
        errors = [float(np.linalg.norm(_apply(matrix, p) - q))
                  for p, q in zip(points[4:], self.checks)]
        audit = dict(method="tracked" if row.get("tracked") else "manual",
                     check_errors_m=errors, max_error_m=max(errors), tolerance_m=self.tolerance)
        if not all(_inside(image, p) for p in points[4:]):
            self.status[fid] = dict(status="unavailable", code="local_check_failed", **audit,
                                    reason="A check marker lies outside the four image corners")
        elif max(errors) > self.tolerance:
            self.status[fid] = dict(status="unavailable", code="local_check_failed", **audit,
                                    reason=f"Check residual {max(errors):.3f} m exceeds {self.tolerance:g} m")
        else:
            self.status[fid] = dict(status="local", **audit)
            self.solutions[fid] = (image, matrix)

    def pose(self, fid, ts):
        if ts is None or not math.isfinite(ts) or ts < 0:
            return {}, dict(status="unavailable", code="invalid_video_timestamp",
                            reason="Missing valid frame time")
        # This is only a key for manual point lookup, not a physical drone pose.
        return dict(timestamp=ts, local_frame_id=fid), self.status.get(fid, dict(
            status="unavailable", code="local_unmarked", reason="No checked geometry on this frame"))

    def point(self, u, v, uav, timestamp):
        missing = dict(local_x_m=None, local_y_m=None)
        fid = uav.get("local_frame_id")
        if fid is None or timestamp is None or uav.get("timestamp") != timestamp:
            return dict(missing, geolocation_error="No matching local frame")
        if fid not in self.solutions:
            return dict(missing, geolocation_error=self.status.get(fid, {}).get(
                "reason", "No checked geometry on this frame"))
        if not (0 <= u < self.width and 0 <= v < self.height):
            return dict(missing, geolocation_error="Pixel outside the image")
        image, matrix = self.solutions[fid]
        try:
            p = _undistort(np.array([[u, v]], dtype=float), self.lens)[0]
            if not _inside(image, p):
                return dict(missing, geolocation_error="Outside the measured area")
            x, y = _apply(matrix, p)
            return dict(local_x_m=float(x), local_y_m=float(y))
        except ValueError as exc:
            return dict(missing, geolocation_error=str(exc))

    def project(self, fid, ts, uav, tracks):
        result = []
        for source in tracks:
            box = source["bbox"]
            u = (box["x1"] + box["x2"]) * .5
            v = box["y2"] if self.anchor == "bottom_center" else (box["y1"] + box["y2"]) * .5
            point = self.point(u, v, uav if uav.get("local_frame_id") == fid else {}, ts)
            result.append(dict(source, frame_id=fid, timestamp=ts,
                               geolocation_pixel=dict(u=u, v=v, anchor=self.anchor), **point))
        return result

    __call__ = project


# Fixed patches avoid compounding template drift. This deliberately conservative
# tracker is for slow camera motion in hover; it stops at the first lost marker.
_RADIUS = 7
_SEARCH = 12


def _templates(gray, points):
    templates = []
    h, w = gray.shape
    r = _RADIUS
    for u, v in points:
        x, y = round(u), round(v)
        if not (r <= x < w-r and r <= y < h-r):
            return None
        a = gray[y-r:y+r+1, x-r:x+r+1].astype(float)
        a -= a.mean()
        if a.std() < 6:
            return None
        templates.append(a / np.linalg.norm(a))
    return templates


def _follow(gray, points, templates):
    h, w = gray.shape
    r, window = _RADIUS, _SEARCH
    out = []
    for (u, v), template in zip(points, templates):
        x, y = round(u), round(v)
        x0, x1 = max(r, x-window), min(w-1-r, x+window)
        y0, y1 = max(r, y-window), min(h-1-r, y+window)
        crop = gray[y0-r:y1+r+1, x0-r:x1+r+1].astype(float)
        views = np.lib.stride_tricks.sliding_window_view(crop, template.shape)
        n = template.size
        energy = np.einsum("ijkl,ijkl->ij", views, views) - views.sum(axis=(2, 3)) ** 2 / n
        scores = np.einsum("ijkl,kl->ij", views, template) / np.sqrt(np.maximum(energy, 1.0))
        iy, ix = np.unravel_index(scores.argmax(), scores.shape)
        peak = scores[iy, ix]
        if peak < .86 or energy[iy, ix] < n*36:
            return None
        scores[max(iy-2, 0):iy+3, max(ix-2, 0):ix+3] = -1
        if scores.max() > peak - .06:
            return None
        out.append([float(u + ix + x0 - x), float(v + iy + y0 - y)])
    return out


def _prepare(spec, meta, parent, db, stop):
    area = _manual(spec, meta)
    spec = deepcopy(spec)
    count = meta["stats"]["frames"]
    spec.update(width=area.width, height=area.height, source_id=meta["source_id"])
    if not spec.get("auto_track"):
        return spec, area
    _track(spec, area, count, parent, db, stop)
    return spec, area


def _manual(spec, meta):
    if (not isinstance(spec, dict) or set(spec) - _FIELDS
            or type(spec.get("auto_track", False)) is not bool):
        raise ValueError("Invalid local area options")
    if spec.get("source_id", meta["source_id"]) != meta["source_id"]:
        raise ValueError("This calibration belongs to a different video")
    count = meta["stats"]["frames"]
    area = LocalArea(spec, meta["width"], meta["height"], count)
    if any(set(row) != {"frame_id", "anchors", "checks"} for row in spec["frames"]):
        raise ValueError("Use only frame_id, anchors and checks for manual clicks")
    return area


def check_local(spec, meta):
    """Preview the held-out residuals using only manually supplied points."""
    area = _manual(spec, meta)
    return dict(accepted=len(area.solutions), frames=[
        dict(frame_id=fid, **s) for fid, s in sorted(area.status.items())])


def _track(spec, area, count, parent, db, stop):
    from PIL import Image

    marked = {row["frame_id"]: row for row in spec["frames"]}
    patches = points = None
    for fid in range(min(marked), count):
        if stop and stop.is_set():
            raise Incomplete("Local marker tracking stopped")
        manual = marked.get(fid)
        if manual is None and patches is None:
            continue
        blob = png(parent, fid).read_bytes()
        if hashlib.sha256(blob).hexdigest() != db.frame(fid, include_evaluation=False).get("image_sha256"):
            raise Incomplete(f"Source image missing or changed at {fid}")
        with Image.open(io.BytesIO(blob)) as im:
            if im.size != (area.width, area.height):
                raise Incomplete("Source dimensions changed")
            gray = np.asarray(im.convert("L"))
        if manual is not None:
            points = manual["anchors"] + manual["checks"]
            patches = _templates(gray, points) if fid in area.solutions else None
            if (patches is None and fid in area.solutions
                    and fid+1 < count and fid+1 not in marked):
                failure = dict(frame_id=fid+1, tracked=True, lost=True, no_template=True)
                area.add_frame(failure, count)
                spec["frames"].append(failure)
            continue
        points = _follow(gray, points, patches)
        row = dict(frame_id=fid, tracked=True, lost=True)
        if points is not None:
            row = dict(frame_id=fid, anchors=points[:4], checks=points[4:], tracked=True)
        try:
            area.add_frame(row, count)
        except (ValueError, np.linalg.LinAlgError):
            row = dict(frame_id=fid, tracked=True, lost=True)
            area.add_frame(row, count)
        spec["frames"].append(row)
        if fid not in area.solutions:
            patches = None
    spec["frames"].sort(key=lambda r: r["frame_id"])


def local_projector(directory, meta):
    """Restore checked geometry for manual points using only the frozen child input."""
    path = Path(directory)/INPUT
    if digest(path) != meta["inputs"].get(INPUT):
        raise Incomplete("Changed local area calibration")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec["source_id"] != meta["source_id"]:
        raise Incomplete("Local area source changed")
    return LocalArea(spec, meta["width"], meta["height"], meta["stats"]["frames"])


def replay_local(parent, directory, spec, *, parallel=True, capacity=6, bus=None, stop=None,
                 title=None):
    """Project saved tracker boxes into a measured plane in a new, separately scored run."""
    parent, directory = Path(parent), Path(directory)
    with Store(parent/DB) as original:
        meta = original.meta()
        if meta["status"] != "finished":
            raise Incomplete("Local replay requires a completed source")
        prepared, projector = _prepare(spec, meta, parent, original, stop)
        count = meta["stats"]["frames"]
        directory.mkdir(parents=True, exist_ok=False)
        (directory/"frames").mkdir()
        (directory/INPUT).write_text(json.dumps(prepared, allow_nan=False), encoding="utf-8")
        summary = dict(checked_frames=len(projector.solutions),
                       rejected_frames=len(projector.status)-len(projector.solutions),
                       unmarked_frames=count-len(projector.status),
                       tolerance_m=projector.tolerance, anchor=projector.anchor)
        provenance = dict(kind="local_area", local_plane=True, calibration=summary,
                          parent=meta["run_id"], parent_sha256=meta["stats"]["prediction_sha256"])
        child = dict(run_id=uuid4().hex, source_id=meta["source_id"], schema=1, mode="local",
                     width=meta["width"], height=meta["height"], expected=count, fps=meta["fps"],
                     title=title or (meta["title"] + " · Local area"), parallel=parallel,
                     inputs={INPUT: digest(directory/INPUT)}, provenance=provenance,
                     parameters=dict(meta["parameters"], geolocation_anchor=projector.anchor,
                                     filter_geolocation=False, surface_height_m=0.0,
                                     horizontal_fov_deg=None, vertical_fov_deg=None))

        def records():
            checksum = hashlib.sha256()
            for row in original.frames(include_evaluation=False):
                checksum.update(prediction_line(row))
                fid = row["frame_id"]
                copyfile(png(parent, fid), png(directory, fid))
                if digest(png(directory, fid)) != row.get("image_sha256"):
                    raise Incomplete(f"Source image missing or changed at {fid}")
                yield fid, row["timestamp"], row
            if checksum.hexdigest() != provenance["parent_sha256"]:
                raise Incomplete("Parent predictions changed since processing")

        with Store.create(directory/DB, child) as store:
            engine = Engine(lambda fid, row: vision_only(row), projector.pose, projector,
                            parallel=parallel, capacity=capacity, bus=bus)
            return engine.run(records(), store, expected=count,
                              strict=meta["parameters"]["strict"], stop=stop,
                              media_hash=lambda fid: digest(png(directory, fid)))
