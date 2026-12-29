"""First-order uncertainty for raw flat-ground coordinates in local N/E metres."""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

CHI2_95 = -2 * math.log(.05)  # two dimensions


@dataclass(frozen=True)
class Noise:
    pixel_u_px: float
    pixel_v_px: float
    altitude_m: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    north_m: float
    east_m: float
    time_s: float

    def __post_init__(self):
        if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
               for x in vars(self).values()):
            raise ValueError('Expected finite nonnegative standard deviations')

    @classmethod
    def load(cls, path):
        try:
            return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
        except TypeError as exc:
            raise ValueError('Invalid uncertainty parameters') from exc


def project(geo, u, v, pose, delta):
    du, dv, dh, dr, dp, dy = delta
    shifted = replace(pose, altitude=pose.altitude+dh, roll=pose.roll+dr,
                      pitch=pose.pitch+dp, yaw=pose.yaw+dy)
    loc = geo.locate(u+du, v+dv, shifted)
    return np.array([loc.north_m, loc.east_m])


def time_derivative(geo, u, v, pose, series, max_gap):
    """Local velocity of the projected point at fixed pixel, including attitude rate."""
    if series is None:
        raise ValueError('Timing uncertainty requires a pose series')
    t = pose.timestamp
    start, end = max(t-.01, series.first_timestamp), min(t+.01, series.last_timestamp)
    if end <= start:
        raise ValueError('Insufficient telemetry for timing uncertainty')
    a, b = [series.interpolate(x, max_gap_s=max_gap) for x in (start, end)]
    la, lb = geo.locate(u, v, a), geo.locate(u, v, b)
    lat = math.radians(pose.latitude)
    q = 1 - 6.69437999014e-3 * math.sin(lat)**2
    dn = math.radians(b.latitude-a.latitude)*6378137*(1-6.69437999014e-3)/q**1.5
    de = math.radians((b.longitude-a.longitude+180)%360-180)*6378137*math.cos(lat)/math.sqrt(q)
    return np.array([dn+lb.north_m-la.north_m, de+lb.east_m-la.east_m])/(end-start)


def estimate(geo, u, v, pose, noise, series=None, max_gap=.5, rate=None):
    """Independent zero-mean inputs. Reject marginal three-sigma horizon crossings."""
    sigmas = list(vars(noise).values())[:6]
    cov = np.diag([noise.north_m**2, noise.east_m**2]).astype(float)
    for i, sigma in enumerate(sigmas):
        if not sigma:
            continue
        unit = np.eye(6)[i]
        for sign in (-1, 1):
            project(geo, u, v, pose, unit*(sign*3*sigma))
        h = 1e-3 if i < 3 else 1e-5
        column = (project(geo, u, v, pose, unit*h) -
                  project(geo, u, v, pose, -unit*h)) / (2*h)
        cov += np.outer(column, column)*sigma**2
    if noise.time_s:
        if rate is None:
            rate = time_derivative(geo, u, v, pose, series, max_gap)
        cov += np.outer(rate, rate)*noise.time_s**2
    if not np.isfinite(cov).all():
        raise ValueError('Nonfinite covariance')
    values, vectors = np.linalg.eigh(cov)
    if values[0] <= 0:
        raise ValueError('Singular horizontal covariance')
    return dict(model='linear_independent_gaussian', covariance_ne_m2=cov.tolist(),
                rms_horizontal_m=math.sqrt(float(np.trace(cov))),
                ellipse95=dict(major_m=math.sqrt(CHI2_95*values[1]),
                               minor_m=math.sqrt(CHI2_95*values[0]),
                               azimuth_deg=math.degrees(math.atan2(*vectors[::-1, 1])) % 180))
