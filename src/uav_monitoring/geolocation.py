"""Target geolocation by intersecting a calibrated camera ray with a plane."""

from __future__ import annotations

import math
import json
from pathlib import Path
from dataclasses import asdict, dataclass

import numpy as np

from .telemetry import TelemetrySample


@dataclass(frozen=True, slots=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = ()

    def __post_init__(self):
        if self.width<=0 or self.height<=0 or not all(math.isfinite(v) for v in
                (self.fx,self.fy,self.cx,self.cy)) or self.fx<=0 or self.fy<=0:
            raise ValueError('Invalid pinhole camera calibration')
        if len(self.distortion) not in (0,4,5,8,12,14) or not all(math.isfinite(v) for v in self.distortion):
            raise ValueError('Invalid OpenCV distortion coefficients')

    @classmethod
    def from_json(cls,path,width,height):
        data=json.loads(Path(path).read_text())
        if data['width']!=width or data['height']!=height:
            raise ValueError('Calibration dimensions differ from decoded video')
        k=np.asarray(data['K'],dtype=float)
        if k.shape!=(3,3) or not np.all(np.isfinite(k)) or not np.allclose(k[2],[0,0,1]) or abs(k[0,1])+abs(k[1,0])>1e-10:
            raise ValueError('Calibration requires a finite zero-skew pinhole K')
        camera=cls(width,height,k[0,0],k[1,1],k[0,2],k[1,2],tuple(data.get('distortion',())))
        return camera,data

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        vertical_fov_deg: float,
    ) -> "CameraModel":
        if width <= 0 or height <= 0:
            raise ValueError("camera dimensions must be positive")
        if not 0.0 < horizontal_fov_deg < 180.0:
            raise ValueError("horizontal FOV must be in (0, 180) degrees")
        if not 0.0 < vertical_fov_deg < 180.0:
            raise ValueError("vertical FOV must be in (0, 180) degrees")
        fx = (width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
        fy = (height / 2.0) / math.tan(math.radians(vertical_fov_deg) / 2.0)
        return cls(width, height, fx, fy, width / 2.0, height / 2.0)

    def ray_camera(self, u: float, v: float) -> np.ndarray:
        """Return an unnormalised ray in camera optical coordinates."""

        if not math.isfinite(u) or not math.isfinite(v):
            raise ValueError("pixel coordinates must be finite")
        if self.distortion and any(self.distortion):
            import cv2
            k=np.array([[self.fx,0,self.cx],[0,self.fy,self.cy],[0,0,1.]])
            xy=cv2.undistortPoints(np.array([[[u,v]]],dtype=float),k,np.asarray(self.distortion))[0,0]
            return np.array([xy[0],xy[1],1.])
        return np.array(
            [(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0],
            dtype=float,
        )

    def pixel(self, ray_camera: np.ndarray) -> tuple[float, float]:
        """Project a camera-frame vector back onto the calibrated image."""
        x, y, depth = ray_camera
        if not np.all(np.isfinite(ray_camera)) or depth <= 1e-9:
            raise ValueError("Point is behind the camera")
        if self.distortion and any(self.distortion):
            import cv2

            matrix = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.]])
            pixels, _ = cv2.projectPoints(ray_camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                                         matrix, np.array(self.distortion))
            return tuple(map(float, pixels[0, 0]))
        return float(self.fx * x / depth + self.cx), float(self.fy * y / depth + self.cy)


@dataclass(frozen=True, slots=True)
class GeolocationResult:
    latitude: float
    longitude: float
    north_m: float
    east_m: float
    slant_range_m: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class FlatGroundGeolocator:
    """Intersect image rays with a local ground plane below the UAV.

    World coordinates are North-East-Down (NED), UAV body coordinates are
    Forward-Right-Down (FRD), and attitude uses aerospace yaw-pitch-roll in
    degrees. At zero attitude, the nadir camera's image top points forward.
    Terrain grades are rise over horizontal run in world north and east.
    The plane passes through the ground point directly below the UAV position.
    """

    def __init__(self, camera: CameraModel, *, camera_to_body_frd=None,
                 camera_translation_body_frd_m=None, surface_height_m=0.,
                 terrain_grade_north: float = 0.0, terrain_grade_east: float = 0.0) -> None:
        self.camera = camera
        self.camera_to_body=np.asarray(camera_to_body_frd if camera_to_body_frd is not None
                                      else [[0,-1,0],[1,0,0],[0,0,1]],dtype=float)
        if self.camera_to_body.shape!=(3,3) or not np.all(np.isfinite(self.camera_to_body)) or not np.allclose(self.camera_to_body.T@self.camera_to_body,np.eye(3),atol=1e-7) or not np.isclose(np.linalg.det(self.camera_to_body),1):
            raise ValueError('Camera mounting rotation must be a proper orthonormal matrix')
        self.translation=np.asarray(camera_translation_body_frd_m if camera_translation_body_frd_m is not None else [0,0,0],dtype=float)
        if self.translation.shape!=(3,) or not np.all(np.isfinite(self.translation)):
            raise ValueError('Invalid camera lever arm')
        if not math.isfinite(surface_height_m) or surface_height_m<0:
            raise ValueError('Surface height must be finite and nonnegative')
        self.surface_height_m=surface_height_m
        if not all(math.isfinite(grade) for grade in (terrain_grade_north, terrain_grade_east)):
            raise ValueError("Terrain grades must be finite")
        self._plane_normal = np.array([terrain_grade_north, terrain_grade_east, 1.0])

    def locate(
        self, u: float, v: float, telemetry: TelemetrySample
    ) -> GeolocationResult:
        if telemetry.altitude <= 0.0:
            raise ValueError("telemetry altitude must be positive AGL")

        ray_camera = self.camera.ray_camera(u, v)
        # Camera [right, image-down, optical-forward] to body FRD. A pixel
        # below image centre lies behind/south of a north-facing UAV.
        ray_body = self.camera_to_body @ ray_camera
        body_to_ned = self._body_to_ned(
            telemetry.roll, telemetry.pitch, telemetry.yaw
        )
        ray_ned = body_to_ned @ ray_body
        lever = body_to_ned @ self.translation

        # D + grade_north * N + grade_east * E = AGL - surface_height.
        plane_component = float(self._plane_normal @ ray_ned)
        if not math.isfinite(plane_component) or plane_component <= 1e-9:
            raise ValueError("camera ray does not intersect the ground plane")
        clearance = telemetry.altitude - self.surface_height_m - float(self._plane_normal @ lever)
        if not math.isfinite(clearance) or clearance <= 0:
            raise ValueError("Projection surface is at or above camera")
        scale = clearance / plane_component
        north_m = float(lever[0]+ray_ned[0] * scale)
        east_m = float(lever[1]+ray_ned[1] * scale)
        latitude, longitude = self._offset_wgs84(
            telemetry.latitude, telemetry.longitude, north_m, east_m
        )
        return GeolocationResult(
            latitude=latitude,
            longitude=longitude,
            north_m=north_m,
            east_m=east_m,
            slant_range_m=float(np.linalg.norm(ray_ned * scale)),
        )

    def pixel_at_ground_offset(self, north_m: float, east_m: float,
                               telemetry: TelemetrySample) -> tuple[float, float]:
        """Project a point on the same surface used by locate, relative to the UAV."""
        down = (telemetry.altitude - self.surface_height_m
                - self._plane_normal[0] * north_m - self._plane_normal[1] * east_m)
        body_to_ned = self._body_to_ned(telemetry.roll, telemetry.pitch, telemetry.yaw)
        relative_body = body_to_ned.T @ np.array([north_m, east_m, down]) - self.translation
        return self.camera.pixel(self.camera_to_body.T @ relative_body)

    @staticmethod
    def _body_to_ned(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
        roll, pitch, yaw = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        # 3-2-1 aerospace direction-cosine matrix: Rz(yaw) Ry(pitch) Rx(roll).
        return np.array(
            [
                [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                [-sp, sr * cp, cr * cp],
            ],
            dtype=float,
        )

    @staticmethod
    def _offset_wgs84(
        latitude_deg: float, longitude_deg: float, north_m: float, east_m: float
    ) -> tuple[float, float]:
        # Local tangent-plane approximation using WGS84 curvature radii.
        a = 6_378_137.0
        eccentricity_sq = 6.69437999014e-3
        latitude = math.radians(latitude_deg)
        sin_latitude = math.sin(latitude)
        denominator = math.sqrt(1.0 - eccentricity_sq * sin_latitude**2)
        prime_vertical_radius = a / denominator
        meridional_radius = (
            a * (1.0 - eccentricity_sq) / denominator**3
        )
        cosine = math.cos(latitude)
        if abs(cosine) < 1e-12 and abs(east_m) > 0.0:
            raise ValueError("east/west offset is undefined at a geographic pole")

        target_latitude = latitude + north_m / meridional_radius
        target_longitude = math.radians(longitude_deg)
        if abs(east_m) > 0.0:
            target_longitude += east_m / (prime_vertical_radius * cosine)
        longitude = (math.degrees(target_longitude) + 180.0) % 360.0 - 180.0
        return math.degrees(target_latitude), longitude
