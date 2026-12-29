"""Project AGI-Coop image points and independently read its 3D annotations.

All coordinates are in the dataset's local LiDAR map in metres. The supplied
camera extrinsics were fitted in part to labelled vehicles, and the ground
plane to box bottoms. Agreement with these annotations is a calibrated replay,
not a test of absolute GPS accuracy. See AGI_Coop_Demo/README.md and
https://doi.org/10.4231/FDXD-GR37 for the data conventions.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import yaml

from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


# A proper change of basis. Treat y as local N and x as local E only inside
# the NED solver. The dataset map is tilted and has no assumed compass heading.
_MAP_TO_NED = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
_CORNERS = np.array(list(product((-1., 1.), repeat=3)))
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@lru_cache(maxsize=600)
def _read_labels(path: Path):
    """Read box data only when the scoring path requests it."""
    with path.open("rb") as stream:
        labels = yaml.load(stream, Loader=_YAML_LOADER)["vehicles"]
    if not labels:
        return (), np.empty((0, 8, 3))
    data = []
    corners = []
    for identifier, box in labels.items():
        roll, yaw, pitch = box["angle"]
        if roll or pitch or any(box["center"]):
            raise ValueError(f"Unexpected AGI box convention at {path}, vehicle {identifier}")
        x, y, z = box["location"]
        half = np.asarray(box["extent"], dtype=float)
        if (half.shape != (3,) or not np.all(half > 0) or
                not np.isfinite([x, y, z, yaw, *half]).all()):
            raise ValueError(f"Invalid box at {path}, vehicle {identifier}")
        # OpenCOOD stores half-length, half-width and half-height. Positive
        # yaw turns the length axis from local +x towards +y.
        s, c = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        corners.append((_CORNERS * half) @ rotation.T + [x, y, z])
        data.append(dict(id=str(identifier), cls=box["obj_type"], x=x, y=y, z=z))
    return data, np.asarray(corners)


class AGICamera:
    """Pinhole camera for one AGI-Coop stream. Use original six-digit frame IDs."""

    def __init__(self, camera_json: str | Path):
        path = Path(camera_json)
        self.root = path.parent
        meta = json.loads(path.read_text(encoding="utf-8"))
        self.agent = meta["agent"]
        self.frames = meta["frames"]
        self.width, self.height = meta["image_size"]
        self.k = np.asarray(meta["intrinsic"], dtype=float)
        self.distortion = np.asarray(meta["distortion"], dtype=float)
        if (self.k.shape != (3, 3) or self.k[0, 1] or self.k[1, 0] or
                not np.allclose(self.k[2], [0., 0., 1.])):
            raise ValueError("Expected a zero-skew pinhole camera")
        self.model = CameraModel(self.width, self.height, self.k[0, 0], self.k[1, 1],
                                 self.k[0, 2], self.k[1, 2], tuple(self.distortion))
        g = meta["ground_plane"]
        self.z0, self.gx, self.gy = g["z0"], g["gx"], g["gy"]
        area = json.loads((self.root / "annotation_area.json").read_text(encoding="utf-8"))
        if area["session"] != meta["session"]:
            raise ValueError("Camera and annotated area belong to different sessions")
        rect = area["rectangle"]
        self.bounds = tuple(rect[k] for k in ("x_min", "y_min", "x_max", "y_max"))

    def in_area(self, x: float, y: float) -> bool:
        """Standard map rectangle from the release, for estimates AND labels."""
        x0, y0, x1, y1 = self.bounds
        return bool(x0 <= x <= x1 and y0 <= y <= y1)

    @lru_cache(maxsize=1100)
    def _pose(self, key: str):
        frame = self.frames[key]
        extrinsic = np.asarray(frame["extrinsic"], dtype=float)
        if extrinsic.shape != (4, 4) or not np.allclose(extrinsic[3], [0., 0., 0., 1.]):
            raise ValueError(f"Invalid extrinsic for {key}")
        rotation = extrinsic[:3, :3]
        centre = -rotation.T @ extrinsic[:3, 3]
        if not np.allclose(centre, frame["position"], atol=0.0001, rtol=0):
            raise ValueError(f"Inconsistent pose for {key}")
        return extrinsic, centre

    def pose_xy(self, frame_id):
        """Camera x, y in map metres, not the intersection of its principal ray."""
        _, centre = self._pose(str(frame_id).zfill(6))
        return float(centre[0]), float(centre[1])

    @lru_cache(maxsize=2300)
    def _solver(self, key: str, height: float):
        extrinsic, centre = self._pose(key)
        x, y, z = centre
        agl = z - (self.z0 + self.gx * x + self.gy * y)
        solver = FlatGroundGeolocator(
            self.model, camera_to_body_frd=_MAP_TO_NED @ extrinsic[:3, :3].T,
            surface_height_m=height, ground_gradient_ne=(self.gy, self.gx))
        # The calibrated rotation above includes camera attitude. The solver's
        # geodetic anchor is unused. Only local horizontal offsets are returned.
        pose = TelemetrySample(int(key) / 10., 0., 0., float(agl), 0., 0., 0.)
        return solver, pose, float(x), float(y)

    def project(self, frame_id, u: float, v: float, height: float = 0.) -> tuple[float, float]:
        """Intersect one original image pixel with the road or a fixed offset plane.

        height is measured along map +z, in metres above the fitted road.
        No labels, matched box dimensions or vehicle trajectories are read here.
        """
        solver, pose, x, y = self._solver(str(frame_id).zfill(6), float(height))
        point = solver.locate(u, v, pose)
        return x + point.east_m, y + point.north_m

    def project_homography(self, frame_id, u: float, v: float) -> tuple[float, float]:
        """Numerical cross-check using the authors' road homography (height=0)."""
        frame = self.frames[str(frame_id).zfill(6)]
        pixel = np.array([[[u, v]]], dtype=float)
        a, b = cv2.undistortPoints(pixel, self.k, self.distortion, P=self.k)[0, 0]
        x, y, w = np.asarray(frame["homography_ground"]) @ [a, b, 1.]
        if abs(w) < 1e-10:
            raise ValueError("Invalid ground homography denominator")
        return float(x / w), float(y / w)

    def references(self, frame_id, full_only=True) -> list[dict]:
        """Axis-aligned pixel rectangles enclosing projections of 3D box corners.

        By default require the full box inside the image and its map centre
        in the annotated rectangle. Set full_only=False to also get truncated
        and out-of-area boxes for ignored matches. Field of view does not
        guarantee an unobstructed view. The original classes are Car and Truck.
        """
        key = str(frame_id).zfill(6)
        extrinsic, _ = self._pose(key)
        labels, corners = _read_labels(self.root / "0" / f"{key}.yaml")
        if not labels:
            return []
        cam = corners @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        forward = np.all(cam[..., 2] > 1e-6, axis=1)
        pixels = cv2.projectPoints(cam.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                   self.k, self.distortion)[0].reshape(-1, 8, 2)
        rects = np.concatenate((pixels.min(axis=1), pixels.max(axis=1)), axis=1)
        clipped = np.clip(rects, 0., [self.width, self.height, self.width, self.height])
        full = np.all(rects == clipped, axis=1)
        visible = forward & np.all(clipped[:, 2:] > clipped[:, :2], axis=1)
        result = []
        for i in np.flatnonzero(visible):
            point = labels[i]
            inside = self.in_area(point["x"], point["y"])
            if full_only and not (full[i] and inside):
                continue
            result.append(dict(point, bbox=clipped[i].tolist(), full=bool(full[i]),
                               in_area=inside))
        return result
